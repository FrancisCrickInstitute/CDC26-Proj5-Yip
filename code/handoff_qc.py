"""Data curation and missing-data contracts. No feature or training dependencies."""
import hashlib
import json
from pathlib import Path

import gemmi
import numpy as np

# Standard amino-acid N/O/S/P heavy donors used by pg.load_protein. OXT is optional.
SIDECHAIN_DONORS = {
    'ALA': [], 'ARG': ['NE','NH1','NH2'], 'ASN': ['OD1','ND2'], 'ASP': ['OD1','OD2'],
    'CYS': ['SG'], 'GLN': ['OE1','NE2'], 'GLU': ['OE1','OE2'], 'GLY': [],
    'HIS': ['ND1','NE2'], 'ILE': [], 'LEU': [], 'LYS': ['NZ'], 'MET': ['SD'],
    'PHE': [], 'PRO': [], 'SER': ['OG'], 'THR': ['OG1'], 'TRP': ['NE1'],
    'TYR': ['OH'], 'VAL': [],
}


def atom_identity(chain, res, atom=None):
    out = dict(chain=chain.name, resname=res.name, resid=res.seqid.num, icode=res.seqid.icode.strip())
    if atom is not None:
        out.update(atom=atom.name, xyz=list(atom.pos), occupancy=float(atom.occ))
    return out


def clean_protein(st, altloc):
    removed_zero, removed_residues, residues = [], [], []
    for c in st[0]:
        for ri in range(len(c)-1, -1, -1):
            r = c[ri]
            if not gemmi.find_tabulated_residue(r.name).is_amino_acid():
                del c[ri]
                continue
            for ai in range(len(r)-1, -1, -1):
                a = r[ai]
                if a.element.is_hydrogen or a.altloc not in ('\0', ' ', '', altloc):
                    del r[ai]
                elif a.occ <= 0:
                    removed_zero.append(atom_identity(c,r,a))
                    del r[ai]
            missing = sorted({'N','CA','C'} - {a.name for a in r})
            if missing:
                removed_residues.append(dict(atom_identity(c,r), missing_backbone=missing,
                    remaining_atoms=[atom_identity(c,r,a) for a in r]))
                del c[ri]
    for c in st[0]:
        for r in c:
            names = {a.name for a in r}
            expected = {'N','O',*SIDECHAIN_DONORS.get(r.name, [])}
            known_residue = r.name in SIDECHAIN_DONORS
            missing = sorted(expected - names)
            residues.append(dict(atom_identity(c,r), pg_residue_index=len(residues),
                                 donor_complete=known_residue and not missing,
                                 missing_donor_atoms=missing,
                                 residue_template_known=known_residue))
    return dict(removed_zero_occupancy_atoms=removed_zero,
                removed_incomplete_backbone_residues=removed_residues,
                protein_residue_contract=residues)


def expand_deposited_assembly(entry, assembly_id, dest):
    """Explicit deposited operators, preserving first image of special-position ions.

    Collapse ONLY coincident monatomic ions (<=0.02 A), partial occupancy and
    summed occupancy <=1.05. Do not move coordinates or rewrite occupancy.
    """
    st = gemmi.read_structure(str(entry))
    assembly = next((x for x in st.assemblies if x.name == str(assembly_id)), None)
    if assembly is None:
        raise ValueError(f'deposited assembly {assembly_id} absent')
    original_chains = [c.name for c in st[0]]
    model = gemmi.make_assembly(assembly, st[0], gemmi.HowToNameCopiedChain.AddNumber)
    origin = {}
    for c in model:
        candidates = [n for n in original_chains if c.name.startswith(n) and c.name[len(n):].isdigit()]
        if len(candidates) != 1:
            raise ValueError(f'ambiguous generated chain provenance: {c.name}')
        origin[c.name] = candidates[0]
    kept, removed = [], []
    for c in model:
        for ri in range(len(c)-1, -1, -1):
            r = c[ri]
            if len(r) != 1 or not r[0].element.is_metal or not 0 < r[0].occ < 1:
                continue
            a = r[0]
            key = (origin[c.name], r.name, str(r.seqid), a.name, a.element.name)
            match = next((k for k in kept if k['key']==key and
                          np.linalg.norm(np.asarray(k['xyz'])-np.asarray(list(a.pos))) <= .02), None)
            if match and match['summed_occupancy'] + a.occ <= 1.05:
                removed.append(dict(atom_identity(c,r,a), retained_atom=match['identity'],
                                    evidence='same source ion transformed onto crystallographic special position'))
                match['summed_occupancy'] += float(a.occ)
                del c[ri]
            else:
                kept.append(dict(key=key, xyz=list(a.pos), identity=atom_identity(c,r,a),
                                 summed_occupancy=float(a.occ)))
    while len(st):
        del st[-1]
    st.add_model(model)
    st.connections.clear()  # Original connection evidence remains in archived entry.
    st.make_mmcif_document().write_file(str(dest))
    return dict(assembly_id=str(assembly_id), chain_origin=origin,
                assembly_details=assembly.author_determined,
                removed_duplicate_ions=removed, input_entry_sha256=hashlib.sha256(Path(entry).read_bytes()).hexdigest(),
                coordinate_policy='deposited operator transforms; retain first special-position image without averaging',
                expanded_structure=str(dest))


def verify_expanded_contacts(record, entry, source, assembly_audit):
    """Compare all deposited protein-metal contact records to actual expanded atoms."""
    origin=assembly_audit['chain_origin']
    metal=record['atoms'][record['metal_index']]
    source_chain=origin[metal['chain']]
    block=gemmi.cif.read(str(entry)).sole_block()
    table=block.get_mmcif_category('_struct_conn.')
    expected=[]
    for i, kind in enumerate(table.get('conn_type_id', [])):
        if kind!='metalc':continue
        for a,b in ((1,2),(2,1)):
            if (table[f'ptnr{a}_auth_asym_id'][i]==source_chain and
                table[f'ptnr{a}_auth_seq_id'][i]==str(metal['resid']) and
                table[f'ptnr{a}_label_atom_id'][i]==metal['atom'] and
                table[f'ptnr{a}_label_comp_id'][i]==metal['resname']):
                name=table[f'ptnr{b}_label_comp_id'][i]
                if not gemmi.find_tabulated_residue(name).is_amino_acid():continue
                expected.append(dict(id=table['id'][i], chain=table[f'ptnr{b}_auth_asym_id'][i],
                    resname=name, resid=table[f'ptnr{b}_auth_seq_id'][i],
                    atom=table[f'ptnr{b}_label_atom_id'][i], distance=float(table['pdbx_dist_value'][i])))
    observed=[]
    st=gemmi.read_structure(str(source))
    m=gemmi.Position(*metal['xyz'])
    for c in st[0]:
        for r in c:
            for a in r:
                if a.occ>0 and a.pos.dist(m)<3 and gemmi.find_tabulated_residue(r.name).is_amino_acid() and a.element.name in ('N','O','S','P'):
                    observed.append(dict(chain=origin[c.name], expanded_chain=c.name, resname=r.name,
                                         resid=str(r.seqid.num), atom=a.name, distance=a.pos.dist(m)))
    remaining=list(observed)
    for e in expected:
        match=next((o for o in remaining if all(o[k]==e[k] for k in ('chain','resname','resid','atom')) and abs(o['distance']-e['distance'])<.02),None)
        if match:remaining.remove(match)
        else:return dict(verified=False, expected=expected, observed=observed)
    return dict(verified=bool(expected) and len(expected)==len(observed), expected=expected, observed=observed,
                scope='deposited protein-metal contacts; not a universal coordination-number assumption')


def write_contract(dest, record, protein, ligand, audit):
    contract=dict(schema='pg-curation-contract/2',
        protein_sha256=hashlib.sha256(protein.read_bytes()).hexdigest(),
        ligand_sha256=hashlib.sha256(ligand.read_bytes()).hexdigest(),
        ligand_atoms=[dict(index=i, element=a['element'], atom=a['atom'], chain=a['chain'],
            resid=a['resid'], resname=a['resname'], icode=a['icode'], xyz=a['xyz'],
            formal_charge=a['formal_charge'] if a.get('formal_charge_reliable') else None,
            formal_charge_known=bool(a.get('formal_charge_reliable')),
            formal_charge_source=a.get('formal_charge_source'), oxidation_state=a.get('oxidation_state'))
            for i,a in enumerate(record['atoms'])],
        protein_residues=audit['protein_residue_contract'],
        index_policy='ligand index matches heavy-atom SDF order; protein index matches pg complete-backbone residue order',
        unknown_charge_policy='null in JSON; zero in SDF is placeholder only; downstream must consume known mask',
        coordination_policy='exclude donor_complete=false residues from donor-distance/contact supervision')
    dest.write_text(json.dumps(contract,indent=2)+'\n')


def read_contract(path, protein, ligand):
    """Strict raw-data adapter, usable by team loader; returns metadata, no tensors."""
    from rdkit import Chem
    value=json.loads(Path(path).read_text())
    if value['schema']!='pg-curation-contract/2':raise ValueError('unsupported contract schema')
    for key,file in [('protein_sha256',protein),('ligand_sha256',ligand)]:
        if value[key]!=hashlib.sha256(Path(file).read_bytes()).hexdigest():raise ValueError('contract/file hash mismatch')
    mol=Chem.MolFromMolFile(str(ligand),sanitize=False,removeHs=False)
    atoms=value['ligand_atoms']
    if mol is None or mol.GetNumAtoms()!=len(atoms):raise ValueError('contract atom count mismatch')
    for i,a in enumerate(atoms):
        if a['index']!=i or mol.GetAtomWithIdx(i).GetSymbol().upper()!=a['element'].upper():raise ValueError('atom order mismatch')
        if not np.allclose(mol.GetConformer().GetPositions()[i],a['xyz'],atol=5e-5,rtol=0):raise ValueError('atom coordinates mismatch')
        if a['formal_charge_known']:
            if type(a['formal_charge']) is not int or mol.GetAtomWithIdx(i).GetFormalCharge()!=a['formal_charge']:raise ValueError('known charge mismatch')
        elif a['formal_charge'] is not None:raise ValueError('unknown charge must be null')
    st=gemmi.read_structure(str(protein))
    keys=[(c.name,r.name,r.seqid.num,r.seqid.icode.strip()) for c in st[0] for r in c
          if gemmi.find_tabulated_residue(r.name).is_amino_acid() and {'N','CA','C'} <= {a.name for a in r}]
    expected=[(r['chain'],r['resname'],r['resid'],r['icode']) for r in value['protein_residues']]
    if keys!=expected:raise ValueError('protein residue order mismatch')
    return value
