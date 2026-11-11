"""Run: python -m unittest discover -s tests -v (from AtomFlow)."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
import uuid
import numpy as np
import torch
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'atomflow')]
torch.set_num_threads(2)
from entity.metal_features import atom_features
from entity.coordination_features import coordination_features
from entity.molecule_processing import mol_make_fape_frame_idx, mol_pair_featurizer, mol_from_file
from gm.flow.metal_geometry_loss import metal_geometry_loss
from run_metal_design import load_cfg
from metal_support import configure_metal_mode


def make_fixture(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    mol = Chem.MolFromSmiles('N[Pt](N)(Cl)Cl')
    pos = np.array([[10,8,3], [8,8,3], [8,10,3], [5.7,8,3], [8,5.7,3]])
    conf = Chem.Conformer(5)
    for i, xyz in enumerate(pos):
        conf.SetAtomPosition(i, xyz)
    mol.AddConformer(conf)
    with Chem.SDWriter(str(folder/'ligand.sdf')) as writer:
        writer.write(mol)
    protein = [('N', (0,0,0)), ('CA',(1.45,0,0)), ('C',(2.1,1.35,0)),
               ('O',(1.6,2.4,0)), ('CB',(1.9,-.7,1.2)),
               ('N',(3.4,1.4,0)), ('CA',(4.2,2.6,0)), ('C',(5.7,2.3,0)),
               ('O',(6.1,1.2,0)), ('CB',(3.9,3.4,1.2))]
    lines = []
    def row(kind, serial, name, res, chain, resid, xyz, element):
        x,y,z = xyz
        return f'{kind:<6}{serial:5d} {name:^4} {res:>3} {chain}{resid:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{10:6.2f}          {element:>2}\n'
    for i, (name, xyz) in enumerate(protein):
        lines.append(row('ATOM',i+1,name,'ALA','A',i//5+1,xyz,name[0]))
    mapping = []
    for i, name in enumerate(['N1','PT','N2','CL1','CL2']):
        lines.append(row('HETATM',11+i,name,'CPT','B',7,pos[i],mol.GetAtomWithIdx(i).GetSymbol()))
        mapping.append(dict(ligand_index=i, chain='B', resname='CPT', resid=7, atom=name))
    (folder/'complex.pdb').write_text(''.join(lines)+'END\n')
    (folder/'map.json').write_text(json.dumps(mapping))
    donors = [0,2,3,4]
    ann = {'inputs': {'oxidation_states': {'1': 2}, 'coordination': [
        dict(metal=1, donor=d, reviewed=True, source='synthetic_test', role='input') for d in donors],
        'stereo_relations': []}, 'geometry_sites': [
        dict(metal=1, donors=donors, reviewed=True, source='synthetic_test', geometry='square_planar')]}
    for a, i in enumerate(donors):
        for j in donors[a+1:]:
            cos = np.dot(pos[i]-pos[1], pos[j]-pos[1]) / np.linalg.norm(pos[i]-pos[1]) / np.linalg.norm(pos[j]-pos[1])
            ann['inputs']['stereo_relations'].append(dict(metal=1, donors=[i,j], relation='trans' if cos < -.5 else 'cis',
                                                        reviewed=True, source='synthetic_test', role='input'))
    (folder/'annotations.json').write_text(json.dumps(ann, indent=2))
    return pos, ann


class MetalFeaturesTest(unittest.TestCase):
    def test_elements_do_not_collapse(self):
        features = [atom_features(Chem.MolFromSmiles(s)) for s in ['[Zn+2]','[Mg+2]','[Ca+2]']]
        for i in range(3):
            for j in range(i):
                self.assertFalse(np.array_equal(features[i],features[j]))

    def test_oxidation_is_not_formal_charge(self):
        mol = Chem.MolFromSmiles('N[Pt](N)(Cl)Cl')
        features = atom_features(mol, {'1': 2})
        self.assertEqual(features[1,120], 0)
        self.assertEqual(features[1,122], .25)
        self.assertEqual(atom_features(mol)[1,123], 0)

    def test_dative_and_isolated_ion(self):
        mol = Chem.MolFromSmiles('[NH3]->[Pt+2]<-[NH3]')
        feat = coordination_features(mol)
        self.assertEqual(feat[0,1,0], 1)
        self.assertEqual(feat[1,0,1], 1)
        self.assertEqual(mol_pair_featurizer(mol)[0].shape[-1], 5)
        ion = mol_from_file('[Zn+2].smiles')
        np.testing.assert_array_equal(mol_make_fape_frame_idx(ion), [[0,0,0]])
        self.assertTrue(np.isfinite(ion.GetConformer().GetPositions()).all())

    def test_square_planar_stereo_and_atom_permutation(self):
        cis = Chem.MolFromSmiles('Cl[Pt@SP1](Cl)(N)N')
        trans = Chem.MolFromSmiles('Cl[Pt@SP2](Cl)(N)N')
        f = coordination_features(cis)
        self.assertEqual(f[0,2,3],1)
        self.assertEqual(coordination_features(trans)[0,2,4],1)
        order = [4,2,0,3,1]
        reordered = Chem.RenumberAtoms(cis, order)
        np.testing.assert_array_equal(coordination_features(reordered), f[order][:,order])

    def test_unknown_annotation_is_rejected(self):
        from metal_support import annotate_molecule_features
        with self.assertRaises(ValueError):
            annotate_molecule_features(Chem.MolFromSmiles('[Zn+2]'), {}, {'reference_distances': [2.0]})

    def test_pdb_metal_export(self):
        from atomflow_utils import lig_to_pdb_block
        from entity.entity_constants import token_type_order
        for atomic_number, element in [(78, 'PT'), (30, 'ZN')]:
            text = lig_to_pdb_block(np.array([[1.,2.,3.]]),
                np.array([token_type_order[f'*{atomic_number}']]), np.zeros((1,1)), 'B', 0, 0)
            atoms = [line for line in text.splitlines() if line.startswith('HETATM')]
            self.assertEqual(len(atoms), 1)
            self.assertEqual(atoms[0][76:78].strip(), element)

    def test_geometry_loss_and_gradients(self):
        ref = torch.tensor([[0.,0,0],[2,0,0],[0,2,0],[-2,0,0],[0,-2,0]])
        sites = [dict(metal=0,donors=[1,2,3,4],reviewed=True,source='test',geometry='square_planar')]
        pred = ref.clone(); pred[1,2] = .7; pred.requires_grad_()
        loss = metal_geometry_loss(pred, ref, sites)['metal_geometry']
        self.assertGreater(loss.item(),0)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertGreater(pred.grad.abs().sum().item(),0)
        self.assertLess(metal_geometry_loss(ref, ref, sites)['metal_geometry'].item(),1e-8)


class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = Path(os.environ.get('ATOMFLOW_TEST_OUTPUT', str(ROOT/'test_outputs')))
        cls.folder = parent/uuid.uuid4().hex[:8]
        cls.pos, cls.ann = make_fixture(cls.folder)
        from prepare_metal_dataset import prepare
        cls.prepared = cls.folder/'prepared'
        cls.metadata = prepare(cls.folder/'complex.pdb', cls.folder/'ligand.sdf', cls.folder/'map.json',
                               cls.prepared, cls.folder/'annotations.json', source_kind='synthetic')
        from data.feature_pipeline import AllAtomFeaturePipeline
        cfg = configure_metal_mode(load_cfg())
        with np.load(cls.prepared/'features.npz',allow_pickle=False) as archive:
            raw = dict(archive)
        cls.batch = AllAtomFeaturePipeline(cfg.data).process_features(raw, 'predict')
        cls.cfg = cfg

    def test_preparation_preserves_frame_and_mapping(self):
        mol = Chem.SDMolSupplier(str(self.prepared/'ligand.sdf'),removeHs=False)[0]
        np.testing.assert_allclose(mol.GetConformer().GetPositions(), self.pos, atol=1e-4)
        self.assertEqual(self.metadata['ligand_token_offset'], 2)
        self.assertEqual(self.batch['metal_atom_feat'].shape, (7,127))
        self.assertEqual(self.batch['metal_pair_feat'].shape, (7,7,6))
        self.assertEqual(self.batch['metal_atom_feat'][:2].abs().sum(),0)

    def test_wrong_frame_rejected(self):
        from prepare_metal_dataset import prepare
        mol = Chem.SDMolSupplier(str(self.folder/'ligand.sdf'),removeHs=False)[0]
        conf = mol.GetConformer()
        for i in range(5):
            conf.SetAtomPosition(i,self.pos[i]+1)
        changed = self.folder/'wrong_frame.sdf'
        with Chem.SDWriter(str(changed)) as writer:
            writer.write(mol)
        with self.assertRaisesRegex(ValueError,'Coordinate-frame mismatch'):
            prepare(self.folder/'complex.pdb',changed,self.folder/'map.json',self.folder/'must_not_exist')

    def test_mmcif_reference(self):
        from Bio.PDB import PDBParser, MMCIFIO
        from prepare_metal_dataset import prepare
        structure = PDBParser(QUIET=True).get_structure('test', str(self.folder/'complex.pdb'))
        cif = self.folder/'complex.cif'
        writer = MMCIFIO(); writer.set_structure(structure); writer.save(str(cif))
        metadata = prepare(cif, self.folder/'ligand.sdf', self.folder/'map.json', self.folder/'prepared_cif',
                           self.folder/'annotations.json', source_kind='synthetic')
        self.assertEqual(metadata['ligand_token_offset'], 2)
        with np.load(self.prepared/'features.npz') as a, np.load(self.folder/'prepared_cif'/'features.npz') as b:
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])

    def test_checkpoint_parity_and_adapter_gradient(self):
        from gm import FlowMatching
        from model.denoise import Denoise
        from model.metal_adapter import load_compatible_checkpoint
        state = torch.load(ROOT/'checkpoint'/'atomflow.pt',map_location='cpu',weights_only=False)
        legacy_cfg = load_cfg()
        base = Denoise(legacy_cfg).eval()
        base_fm = FlowMatching(model=base,cfg=legacy_cfg)
        base_fm.load_state_dict(state,strict=True)
        extended = Denoise(self.cfg).eval()
        fm = FlowMatching(model=extended,cfg=self.cfg)
        self.assertTrue(load_compatible_checkpoint(fm,state))
        prepared = fm.data_postprocess(copy.deepcopy(self.batch),0,'predict',t=.5)
        prepared['fixed_mask'].zero_()
        batch = {k:v[None,...] for k,v in prepared.items()}
        with torch.no_grad():
            a,b = base(batch)['final_rigids'], extended(batch)['final_rigids']
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for p in extended.parameters():
            p.requires_grad_(False)
        for p in extended.metal_adapter.parameters():
            p.requires_grad_(True)
        out = extended(batch)['final_rigids'][...,4:]
        loss = metal_geometry_loss(out, batch['pseudo_beta'], self.metadata['geometry_sites'])['metal_geometry']
        loss.backward()
        gradients = [p.grad for p in extended.metal_adapter.parameters()]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients))
        self.assertGreater(sum(g.abs().sum().item() for g in gradients),0)
        broken = dict(state); broken.pop(next(iter(state)))
        with self.assertRaises(RuntimeError):
            load_compatible_checkpoint(fm,broken)

    def test_fixed_ligand_sampler(self):
        from gm import FlowMatching
        from model.denoise import Denoise
        from model.metal_adapter import load_compatible_checkpoint
        from entity.entity_constants import atom_order
        model = Denoise(self.cfg).eval()
        fm = FlowMatching(model=model,cfg=self.cfg)
        state = torch.load(ROOT/'checkpoint'/'atomflow.pt',map_location='cpu',weights_only=False)
        load_compatible_checkpoint(fm,state)
        b = fm.data_postprocess(copy.deepcopy(self.batch),0,'predict')
        b = {k:v[None,...] for k,v in b.items()}
        with torch.no_grad():
            result = fm.sample(b,steps=3,max_attempts=1,fixed_ligand=True)
        actual = result['prot_traj'][:,0,2:,atom_order['*MolAtom'],:]
        expected = self.pos-self.pos.sum(0)/(5+1e-5)
        np.testing.assert_allclose(actual, np.broadcast_to(expected,actual.shape),atol=1e-5)
        self.assertTrue(np.isfinite(result['prot_traj']).all())


if __name__ == '__main__':
    unittest.main()
