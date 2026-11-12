"""Validate raw curation inputs and preserve masks at m1. No feature construction."""
import hashlib
import json
from pathlib import Path


def resolve(data_root, path):
    if not path:
        raise ValueError('Missing curation path')
    root=Path(data_root).resolve()
    candidate=Path(path)
    candidate=(root/candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Curation input must remain within data root')
    if not candidate.is_file():raise FileNotFoundError(candidate)
    return candidate


def load_for_item(item, data_root):
    import gemmi
    from rdkit import Chem
    path=resolve(data_root,item.contract_path)
    doc=json.loads(path.read_text(encoding='utf-8'))
    if doc['schema']!='curation-contract/3':raise ValueError('Unsupported curation schema')
    protein=resolve(data_root,item.protein_path)
    ligand=resolve(data_root,item.ligand_path)
    for file,key in ((protein,'protein_sha256'),(ligand,'ligand_sha256')):
        if hashlib.sha256(file.read_bytes()).hexdigest()!=doc[key]:raise ValueError('Curation input hash mismatch')
    mol=Chem.MolFromMolFile(str(ligand),sanitize=False,removeHs=False)
    if mol is None or mol.GetNumConformers()!=1:raise ValueError('Invalid ligand conformer')
    atoms=doc['ligand_atoms']
    if len(atoms)!=mol.GetNumAtoms():raise ValueError('Curation atom count mismatch')
    positions=mol.GetConformer().GetPositions()
    for i,a in enumerate(atoms):
        if a['index']!=i or a['element'].upper()!=mol.GetAtomWithIdx(i).GetSymbol().upper():raise ValueError('Curation atom order mismatch')
        if max(abs(float(x)-float(y)) for x,y in zip(positions[i],a['xyz']))>5e-5:raise ValueError('Ligand coordinate mismatch')
        if a['formal_charge_known']:
            if type(a['formal_charge']) is not int or a['formal_charge']!=mol.GetAtomWithIdx(i).GetFormalCharge():raise ValueError('Known formal charge mismatch')
        elif a['formal_charge'] is not None:raise ValueError('Unknown charge must be null')
    st=gemmi.read_structure(str(protein))
    observed=[(c.name,r.name,r.seqid.num,r.seqid.icode.strip()) for c in st[0] for r in c]
    residues=doc['protein_residues']
    expected=[(r['chain'],r['resname'],r['resid'],r['icode']) for r in residues]
    if observed!=expected:raise ValueError('Curation residue order mismatch')
    if any(a.occ<=0 for c in st[0] for r in c for a in r):raise ValueError('Non-observed protein atom remains')
    if any(not {'N','CA','C'} <= {a.name for a in r} for c in st[0] for r in c):raise ValueError('Incomplete protein backbone remains')
    if item.n_res!=len(residues) or item.n_lig_heavy!=len(atoms) or item.n_tokens!=len(atoms)+len(residues):raise ValueError('Manifest counts differ from structures')
    metals=[a.GetSymbol().upper() for a in mol.GetAtoms() if gemmi.Element(a.GetSymbol()).is_metal]
    if item.n_metal_atoms!=len(metals) or set(item.metals)!=set(metals):raise ValueError('Manifest metal inventory mismatch')
    if item.requires_charge_mask!=any(not a['formal_charge_known'] for a in atoms):raise ValueError('Charge mask requirement mismatch')
    if item.requires_donor_mask!=any(not r['donor_complete'] for r in residues):raise ValueError('Donor mask requirement mismatch')
    if item.protein_pdb_path:
        pdb=resolve(data_root,item.protein_pdb_path)
        if hashlib.sha256(pdb.read_bytes()).hexdigest()!=doc['protein_pdb_sha256']:raise ValueError('PDB hash mismatch')
        ps=gemmi.read_structure(str(pdb))
        actual=[(c.name,r.name,r.seqid.num,r.seqid.icode.strip()) for c in ps[0] for r in c]
        mapped=[(doc['protein_chain_map'][r['chain']],r['resname'],r['resid'],r['icode']) for r in residues]
        if actual!=mapped:raise ValueError('PDB chain mapping mismatch')
    return doc
