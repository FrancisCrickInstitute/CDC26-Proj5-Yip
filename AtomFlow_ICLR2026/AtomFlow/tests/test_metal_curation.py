"""Synthetic fixture tests of dataset curation; not experimental validation."""
import copy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import uuid

import numpy as np
from rdkit import Chem

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'atomflow')]
from test_metal_extension import make_fixture
from audit_metal_reference import audit, read_structure
from build_metal_manifest import plan, build
from fetch_metal_references import download, discover


def make_ccd(path):
    atoms=[('N1','N'),('PT','Pt'),('N2','N'),('CL1','Cl'),('CL2','Cl')]
    atoms += [(f'H{i}','H') for i in range(1,7)]
    text='data_CPT\n#\nloop_\n_chem_comp_atom.comp_id\n_chem_comp_atom.atom_id\n_chem_comp_atom.type_symbol\n_chem_comp_atom.charge\n'
    text+=''.join(f'CPT {name} {element} 0\n' for name,element in atoms)
    text+='#\nloop_\n_chem_comp_bond.comp_id\n_chem_comp_bond.atom_id_1\n_chem_comp_bond.atom_id_2\n_chem_comp_bond.value_order\n'
    text+=''.join(f'CPT PT {name} SING\n' for name in ('N1','N2','CL1','CL2'))
    text+=''.join(f'CPT {"N1" if i<=3 else "N2"} H{i} SING\n' for i in range(1,7))+'#\n'
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)


class CurationTest(unittest.TestCase):
    def setUp(self):
        parent=Path(os.environ.get('ATOMFLOW_TEST_OUTPUT',ROOT/'test_outputs'))
        self.folder=parent/('curation_'+uuid.uuid4().hex[:8])
        make_fixture(self.folder)
        self.ccd=self.folder/'ccd'
        make_ccd(self.ccd/'CPT.cif')

    def inspect(self,name='audit',structure=None):
        return audit(structure or self.folder/'complex.pdb',self.ccd,self.folder/name,source_kind='synthetic')

    def decisions(self,report,annotations='annotations.json'):
        site=report['sites'][0]
        document=dict(version=1,records=[dict(id='example',audit='audit/audit.json',site_id=site['site_id'],
            annotations=annotations,chains=['A','B'],group='synthetic_family',split='train',reviewed=True,
            review_source='synthetic unit test only',acknowledged_flags=site['flags'])])
        path=self.folder/'decisions.json';path.write_text(json.dumps(document));return path

    def test_complete_CCD_mapping_preserves_observed_coordinates(self):
        report=self.inspect();site=report['sites'][0]
        self.assertEqual(report['summary']['training_ready'],0)
        self.assertFalse(site['blockers'])
        self.assertEqual(site['classification'],'complete_CPT_candidate_not_chemically_validated')
        mol=Chem.SDMolSupplier(site['candidate_files']['ligand_sdf'],removeHs=False)[0]
        self.assertIsNotNone(mol)
        np.testing.assert_allclose(mol.GetConformer().GetPositions(),[[10,8,3],[8,8,3],[8,10,3],[5.7,8,3],[8,5.7,3]],atol=1e-5)
        self.assertEqual(mol.GetAtomWithIdx(0).GetTotalNumHs(),3)
        draft=json.loads(Path(site['candidate_files']['annotations_draft']).read_text())
        self.assertFalse(draft['geometry_sites'][0]['reviewed'])
        self.assertEqual(draft['inputs'],{})

    def test_missing_CPT_atoms_are_never_filled(self):
        path=self.folder/'complex.pdb'
        path.write_text(''.join(line+'\n' for line in path.read_text().splitlines() if line[12:16].strip()!='CL2'))
        site=self.inspect()['sites'][0]
        self.assertIn('CL2',site['missing_atom_names'])
        self.assertIn('observed_atoms_do_not_match_complete_CCD',site['blockers'])
        self.assertNotIn('candidate_files',site)

    def test_altloc_is_selected_without_mixing(self):
        path=self.folder/'complex.pdb';rows=[]
        for line in path.read_text().splitlines():
            if line.startswith('HETATM'):
                rows.append(line[:16]+'A'+line[17:])
                rows.append(line[:16]+'B'+line[17:30]+f'{99.:8.3f}'+line[38:])
            else:
                rows.append(line)
        path.write_text('\n'.join(rows)+'\n')
        site=self.inspect()['sites'][0]
        self.assertIn('alternate_conformers',site['flags'])
        self.assertTrue(all(a['xyz'][0]<20 for a in site['observed_atoms']))
        self.assertFalse(site['blockers'])

    def test_zero_occupancy_is_blocked(self):
        path=self.folder/'complex.pdb';rows=path.read_text().splitlines()
        rows=[line[:54]+'  0.00'+line[60:] if line.startswith('HETATM') else line for line in rows]
        path.write_text('\n'.join(rows)+'\n')
        self.assertIn('unknown_or_zero_occupancy',self.inspect()['sites'][0]['blockers'])

    def test_mmcif_struct_conn_external_donor_and_symmetry(self):
        from Bio.PDB import PDBParser,MMCIFIO
        writer=MMCIFIO();writer.set_structure(PDBParser(QUIET=True).get_structure('test',self.folder/'complex.pdb'))
        cif=self.folder/'complex.cif';writer.save(str(cif))
        atoms,_,_=read_structure(cif)
        metal=next(a for a in atoms if a['element']=='PT')
        donor=next(a for a in atoms if a['record']=='ATOM' and a['name']=='N')
        keys=['id','conn_type_id']
        vals=['metal1','metalc']
        for partner,atom in [(1,metal),(2,donor)]:
            for field,key in [('label_asym_id','label_asym'),('label_comp_id','label_comp'),('label_atom_id','label_atom'),
                              ('label_seq_id','label_seq'),('auth_seq_id','resid')]:
                keys.append(f'ptnr{partner}_{field}');vals.append(str(atom[key]) or '.')
            keys.append(f'ptnr{partner}_symmetry');vals.append('1_555' if partner==1 else '2_555')
        with cif.open('a') as stream:
            stream.write('loop_\n'+''.join('_struct_conn.'+k+'\n' for k in keys)+' '.join(vals)+'\n#\n')
        site=self.inspect(structure=cif)['sites'][0]
        self.assertEqual(site['classification'],'metal_adduct_or_external_link_declared')
        self.assertTrue(site['external_connections'][0]['symmetry_expansion_required'])
        self.assertIn('external_connectivity_not_represented_by_ligand_only_trainer',site['blockers'])

    def test_proximity_is_not_a_bond_label(self):
        path=self.folder/'complex.pdb';rows=path.read_text().splitlines()
        rows[0]=rows[0][:30]+f'{8.:8.3f}{8.:8.3f}{5.1:8.3f}'+rows[0][54:]
        path.write_text('\n'.join(rows)+'\n')
        site=self.inspect()['sites'][0]
        self.assertTrue(site['candidate_contacts'])
        self.assertEqual(site['candidate_contacts'][0]['status'],'candidate_only')
        self.assertFalse(site['external_connections'])
        draft=json.loads(Path(site['candidate_files']['annotations_draft']).read_text())
        self.assertEqual(draft['protein_coordination_labels'],[])

    def test_unreviewed_annotations_are_rejected(self):
        report=self.inspect();decisions=self.decisions(report,'audit/site_000/annotations.draft.json')
        with self.assertRaisesRegex(ValueError,'Draft or empty'):
            plan(decisions,smoke_test=True)
        with self.assertRaisesRegex(ValueError,'Nonexperimental'):
            plan(decisions,smoke_test=False)

    def test_reviewed_synthetic_record_builds_loadable_manifest(self):
        report=self.inspect();decisions=self.decisions(report)
        manifest=build(decisions,self.folder/'built',smoke_test=True)
        self.assertEqual(len(manifest['records']),1)
        from train_metal_adapter import load_records
        from run_metal_design import load_cfg
        from metal_support import configure_metal_mode
        records=load_records(self.folder/'built/manifest.json',configure_metal_mode(load_cfg()),smoke_test=True)
        self.assertEqual(len(records),1)
        self.assertTrue(records[0]['metadata']['protein_observed_sequence_hashes'])

    def test_audited_source_tampering_is_rejected(self):
        report=self.inspect();decisions=self.decisions(report)
        with (self.folder/'complex.pdb').open('a') as stream:
            stream.write('REMARK source changed\n')
        with self.assertRaisesRegex(ValueError,'changed after audit'):
            plan(decisions,smoke_test=True)

    def test_download_cache_and_query_contract(self):
        path=self.folder/'download.cif'
        with patch('fetch_metal_references.request',return_value=b'data_TEST\n#\n'):
            saved=download('https://files.rcsb.org/download/TEST.cif',path)
        self.assertEqual(download(saved['url'],path)['sha256'],saved['sha256'])
        path.write_text('data_MODIFIED\n#\n')
        with self.assertRaisesRegex(ValueError,'changed'):
            download(saved['url'],path)
        response=json.dumps(dict(result_set=[dict(identifier='5FCP')],total_count=1)).encode()
        with patch('fetch_metal_references.request',return_value=response) as request:
            ids,query,_=discover(['CPT'],10)
        self.assertEqual(ids,['5FCP'])
        self.assertEqual(query['query']['parameters']['attribute'],'rcsb_nonpolymer_instance_annotation.comp_id')
        self.assertEqual(query['request_options']['results_content_type'],['experimental'])


if __name__=='__main__':
    unittest.main()
