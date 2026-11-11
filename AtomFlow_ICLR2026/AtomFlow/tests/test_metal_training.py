"""Training contract tests; CLI smoke additionally checks optimizer and reload."""
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import unittest
import uuid

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'atomflow')]
from test_metal_extension import make_fixture
from prepare_metal_dataset import prepare
from train_metal_adapter import load_records, freeze_base
from run_metal_design import load_cfg
from metal_support import configure_metal_mode
from gm import FlowMatching
from gm.flow.metal_training import make_noisy_batch, training_loss
from model.denoise import Denoise
from model.metal_adapter import load_compatible_checkpoint
from openfold.utils.rigid_utils import Rigid


class TrainingContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.folder = Path(os.environ.get('ATOMFLOW_TEST_OUTPUT', ROOT/'test_outputs'))/('training_'+uuid.uuid4().hex[:8])
        make_fixture(cls.folder)
        prepare(cls.folder/'complex.pdb', cls.folder/'ligand.sdf', cls.folder/'map.json',
                cls.folder/'prepared', cls.folder/'annotations.json', source_kind='synthetic')
        cls.cfg = configure_metal_mode(load_cfg())
        cls.manifest = cls.folder/'manifest.json'
        cls.rows = [dict(id='one',path='prepared',split='train',group='one_family')]
        cls.manifest.write_text(json.dumps(dict(version=1,records=cls.rows)))
        cls.clean = load_records(cls.manifest,cls.cfg,smoke_test=True)[0]['clean']
        cls.sites = json.loads((cls.folder/'prepared/metadata.json').read_text())['geometry_sites']

    def test_synthetic_requires_explicit_smoke_mode(self):
        with self.assertRaisesRegex(ValueError, 'Nonexperimental'):
            load_records(self.manifest, self.cfg)

    def test_split_leakage_by_group_and_structure(self):
        other = self.folder/'copied'
        shutil.copytree(self.folder/'prepared', other)
        second = dict(id='two',path='copied',split='validation',group='one_family')
        manifest = self.folder/'overlap.json'
        manifest.write_text(json.dumps(dict(version=1,records=self.rows+[second])))
        with self.assertRaisesRegex(ValueError, 'leakage detected by group'):
            load_records(manifest,self.cfg,smoke_test=True)
        second['group'] = 'renamed_group'
        manifest.write_text(json.dumps(dict(version=1,records=self.rows+[second])))
        with self.assertRaisesRegex(ValueError, 'leakage detected by structure_sha256'):
            load_records(manifest,self.cfg,smoke_test=True)

    def test_joint_noising_excludes_target_fields(self):
        fm = FlowMatching(model=Denoise(self.cfg),cfg=self.cfg)
        batch = make_noisy_batch(fm,self.clean,.6)
        for key in ('pseudo_beta','all_atom_positions','rigidgroups_gt_frames','geometry_sites'):
            self.assertNotIn(key,batch)
        self.assertEqual(float(batch['fixed_mask'].sum()),0.)
        torch.testing.assert_close(batch['diffused_mask'],batch['seq_mask'])
        self.assertFalse(torch.equal(batch['input_pos'][0,2:],self.clean['pseudo_beta'][2:]))
        with self.assertRaises(ValueError):
            make_noisy_batch(fm,self.clean,0.)

    def test_real_network_loss_updates_only_adapter(self):
        torch.manual_seed(17)
        fm = FlowMatching(model=Denoise(self.cfg),cfg=self.cfg)
        state = torch.load(ROOT/'checkpoint/atomflow.pt',map_location='cpu',weights_only=False)
        load_compatible_checkpoint(fm,state)
        parameters = freeze_base(fm)
        before = {k:v.clone() for k,v in fm.state_dict().items()}
        batch = make_noisy_batch(fm,self.clean,.6)
        losses = training_loss(fm.model(batch),batch,self.clean,self.sites)
        losses['total'].backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in parameters))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in parameters),0.)
        optimizer = torch.optim.AdamW(parameters,lr=1e-4,weight_decay=0.)
        optimizer.step()
        changed = [k for k,v in fm.state_dict().items() if not torch.equal(v,before[k])]
        self.assertTrue(changed)
        self.assertTrue(all('.metal_adapter.' in k for k in changed))

    def test_loss_is_rigid_transform_invariant(self):
        fm = FlowMatching(model=Denoise(self.cfg),cfg=self.cfg).eval()
        batch = make_noisy_batch(fm,self.clean,.6)
        with torch.no_grad():
            output = fm.model(batch)
            first = training_loss(output,batch,self.clean,self.sites)
            transformed = copy.deepcopy(self.clean)
            # A proper 90-degree rotation plus translation, applied only to targets.
            rotation = torch.tensor([[0.,-1,0],[1.,0,0],[0,0,1.]])
            transformed['all_atom_positions'] = self.clean['all_atom_positions'] @ rotation.T + torch.tensor([3.,-2,1.])
            second = training_loss(output,batch,transformed,self.sites)
        for key in first:
            torch.testing.assert_close(first[key],second[key],rtol=2e-5,atol=2e-6)


if __name__ == '__main__':
    unittest.main()
