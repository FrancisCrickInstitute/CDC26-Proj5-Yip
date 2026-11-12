"""Compare two curation packages by atom identities, coordinates, chemistry and QC.

Byte differences, sample names and provenance paths are reported separately.
No alignment or geometry optimisation is used to conceal differences.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import gemmi
from rdkit import Chem
from handoff_qc import read_contract


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def rows(root):
    data = list(csv.DictReader((root/'data/processed/finetune/manifest.csv').open()))
    result = {}
    for row in data:
        key = (row['pdb_id'], row['comp_id'])
        if key in result:
            raise ValueError('Comparison requires one selected complex per PDB/component')
        result[key] = row
    return result


def protein(p):
    st = gemmi.read_structure(str(p))
    return [(c.name, r.name, r.seqid.num, r.seqid.icode.strip(), a.name,
             a.element.name, a.altloc, list(a.pos), float(a.occ), float(a.b_iso))
            for c in st[0] for r in c for a in r]


def ligand(p):
    mol = Chem.MolFromMolFile(str(p), sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() != 1:
        raise ValueError('Invalid SDF')
    mol.UpdatePropertyCache(strict=False)
    return dict(atoms=[(a.GetAtomicNum(), a.GetFormalCharge(), str(a.GetChiralTag()), a.GetIsotope(), a.GetNumExplicitHs(), a.GetNoImplicit()) for a in mol.GetAtoms()],
                radicals=[a.GetNumRadicalElectrons() for a in mol.GetAtoms()],
                hydrogen_counts=[a.GetTotalNumHs() for a in mol.GetAtoms()],
                bonds=[(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), str(b.GetBondType()), str(b.GetStereo())) for b in mol.GetBonds()],
                xyz=mol.GetConformer().GetPositions().tolist())


def max_difference(a, b):
    if len(a) != len(b):
        return None
    return max((abs(x-y) for p,q in zip(a,b) for x,y in zip(p,q)), default=0.0)


def compare(reference, candidate):
    old, new = rows(reference), rows(candidate)
    reports = []
    for key in sorted(set(old) & set(new)):
        a,b = old[key],new[key]
        fa = {k: reference/'data'/a[k] for k in ('protein_path','ligand_path','contract_path','metadata_path','source_path')}
        fb = {k: candidate/'data'/b[k] for k in fa}
        ca = read_contract(fa['contract_path'],fa['protein_path'],fa['ligand_path'])
        cb = read_contract(fb['contract_path'],fb['protein_path'],fb['ligand_path'])
        pa,pb = protein(fa['protein_path']),protein(fb['protein_path'])
        la,lb = ligand(fa['ligand_path']),ligand(fb['ligand_path'])
        ma,mb = [json.loads(f['metadata_path'].read_text()) for f in (fa,fb)]
        manifest_keys = ('resolution','n_res','n_lig_heavy','n_tokens','fits_512','lig_complete',
                         'requires_charge_mask','requires_donor_mask','split','tier')
        audit_keys = ('removed_zero_occupancy_atoms','removed_incomplete_backbone_residues')
        checks = dict(
            protein_atom_identity_order=[p[:7] for p in pa]==[p[:7] for p in pb],
            protein_coordinates=[p[7] for p in pa]==[p[7] for p in pb],
            protein_occupancy_bfactor=[p[8:] for p in pa]==[p[8:] for p in pb],
            ligand_atom_properties=la['atoms']==lb['atoms'],
            ligand_element_charge_chirality_isotope=[x[:4] for x in la['atoms']]==[x[:4] for x in lb['atoms']],
            ligand_hydrogen_counts=la['hydrogen_counts']==lb['hydrogen_counts'],
            ligand_radical_electrons=la['radicals']==lb['radicals'],
            ligand_bond_graph=la['bonds']==lb['bonds'], ligand_coordinates=la['xyz']==lb['xyz'],
            ligand_identity_and_charge_contract=ca['ligand_atoms']==cb['ligand_atoms'],
            protein_donor_contract=ca['protein_residues']==cb['protein_residues'],
            manifest_scientific_values=all(a[k]==b[k] for k in manifest_keys),
            audited_removals=all(ma['audit'][k]==mb['audit'][k] for k in audit_keys))
        connectivity_equal = [x[:3] for x in la['bonds']]==[x[:3] for x in lb['bonds']]
        undefined_stereo_only = connectivity_equal and all(x==y or {x[3],y[3]}=={'STEREONONE','STEREOANY'}
                                                        for x,y in zip(la['bonds'],lb['bonds']))
        core_equal = all(v for k,v in checks.items() if k not in ('ligand_atom_properties','ligand_bond_graph','ligand_radical_electrons')) and connectivity_equal
        reports.append(dict(reference_site_id=a['site_id'], candidate_site_id=b['site_id'],
            checks=checks, passed=all(checks.values()), protein_atoms=len(pb), ligand_atoms=len(lb['atoms']),
            core_structure_equal=core_equal,
            only_difference_is_undefined_stereo_representation=core_equal and checks['ligand_radical_electrons'] and undefined_stereo_only and not checks['ligand_bond_graph'],
            radical_changes=[dict(index=i,before=x,after=y) for i,(x,y) in enumerate(zip(la['radicals'],lb['radicals'])) if x!=y],
            atom_property_changes=[dict(index=i,before=x,after=y) for i,(x,y) in enumerate(zip(la['atoms'],lb['atoms'])) if x!=y],
            protein_max_coordinate_difference_A=max_difference([p[7] for p in pa],[p[7] for p in pb]),
            ligand_max_coordinate_difference_A=max_difference(la['xyz'],lb['xyz']),
            ligand_bonds_removed=[x for x in la['bonds'] if x not in lb['bonds']],
            ligand_bonds_added=[x for x in lb['bonds'] if x not in la['bonds']],
            ligand_bond_list_order_equal=la['bonds']==lb['bonds'],
            file_bytes_equal={k:sha(fa[k])==sha(fb[k]) for k in fa},
            qc_flags_removed=sorted(set(a['qc_flags'].split(';'))-set(b['qc_flags'].split(';'))),
            qc_flags_added=sorted(set(b['qc_flags'].split(';'))-set(a['qc_flags'].split(';')))))
    return dict(passed=set(old)==set(new) and all(r['passed'] for r in reports),
                core_structure_equal=set(old)==set(new) and all(r['core_structure_equal'] for r in reports),
                reference_only=[list(k) for k in set(old)-set(new)], candidate_only=[list(k) for k in set(new)-set(old)],
                samples=reports, comparison_policy='Exact atom order/identity, coordinates, charges, directed bonds, donor masks and removal records; byte equality reported separately')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference',required=True,type=Path)
    ap.add_argument('--candidate',required=True,type=Path)
    ap.add_argument('--report',required=True,type=Path)
    args=ap.parse_args()
    report=compare(args.reference,args.candidate)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=report['passed'],samples=len(report['samples']),report=str(args.report))))
    raise SystemExit(0 if report['passed'] else 1)


if __name__=='__main__':
    main()
