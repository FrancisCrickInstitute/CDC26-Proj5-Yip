"""Audit observed metal sites using deposited coordinates and CCD atom names.

This writes review candidates, never automatically approved training labels.
Supports PDB and mmCIF; mmCIF retains struct_conn and label/auth identifiers.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from rdkit import Chem

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'atomflow'))
from entity.metal_features import is_metal
from entity.residue_constants import restype_3to1


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def blank(value):
    return '' if value in (None,'.','?','') else str(value)


def category(cif,name):
    fields={k.split('.',1)[1]:v if isinstance(v,list) else [v] for k,v in cif.items() if k.startswith(name+'.')}
    if not fields:
        return []
    if len({len(v) for v in fields.values()}) != 1:
        raise ValueError(f'Inconsistent category columns: {name}')
    return [dict(zip(fields,values)) for values in zip(*fields.values())]


def number(value):
    text=blank(value)
    if not text:
        return None
    value=float(text)
    if not np.isfinite(value):
        raise ValueError('Nonfinite number in structure.')
    return value


def read_structure(path):
    path=Path(path)
    atoms=[]
    if path.suffix.lower() in ('.cif','.mmcif'):
        cif=MMCIF2Dict(str(path))
        for row in category(cif,'_atom_site'):
            coord=[number(row[k]) for k in ('Cartn_x','Cartn_y','Cartn_z')]
            if any(v is None for v in coord):
                raise ValueError('Missing atom coordinates.')
            atoms.append(dict(serial=row['id'],model=blank(row.get('pdbx_PDB_model_num')) or '1',
                record=row['group_PDB'],name=blank(row.get('auth_atom_id')) or row['label_atom_id'],
                resname=blank(row.get('auth_comp_id')) or row['label_comp_id'],
                chain=blank(row.get('auth_asym_id')) or row['label_asym_id'],
                resid=int(row.get('auth_seq_id',row.get('label_seq_id'))),icode=blank(row.get('pdbx_PDB_ins_code')),
                altloc=blank(row.get('label_alt_id')),element=row['type_symbol'].upper(),xyz=coord,
                occupancy=number(row.get('occupancy')),bfactor=number(row.get('B_iso_or_equiv')),
                label_asym=row['label_asym_id'],label_seq=blank(row.get('label_seq_id')),
                label_atom=row['label_atom_id'],label_comp=row['label_comp_id']))
        resolution=next((number(r['ls_d_res_high']) for r in category(cif,'_refine') if blank(r.get('ls_d_res_high'))),None)
        return atoms,category(cif,'_struct_conn'),dict(format='mmcif',resolution_A=resolution,
            methods=[r['method'] for r in category(cif,'_exptl')],
            entry_id=blank(cif.get('_entry.id',[''])[0]),assembly_expanded=False)
    if path.suffix.lower() != '.pdb':
        raise ValueError('Use PDB or mmCIF.')
    model='1'; connections=[]
    for line in path.read_text().splitlines():
        if line.startswith('MODEL '):
            model=line[10:14].strip()
        if line.startswith(('ATOM  ','HETATM')):
            atoms.append(dict(serial=line[6:11].strip(),model=model,record=line[:6].strip(),name=line[12:16].strip(),
                resname=line[17:20].strip(),chain=line[21].strip(),resid=int(line[22:26]),icode=line[26].strip(),
                altloc=line[16].strip(),element=line[76:78].strip().upper(),
                xyz=[number(line[i:i+8].strip()) for i in (30,38,46)],
                occupancy=number(line[54:60].strip()),bfactor=number(line[60:66].strip())))
        if line.startswith('CONECT'):
            ids=[line[i:i+5].strip() for i in range(6,len(line),5) if line[i:i+5].strip()]
            connections.extend(dict(pdb_serials=[ids[0],j],conn_type_id='CONECT_unspecified') for j in ids[1:])
    return atoms,connections,dict(format='pdb',resolution_A=None,methods=[],entry_id=None,assembly_expanded=False)


def residue_key(atom):
    return atom['chain'],atom['resname'],atom['resid'],atom['icode']


def endpoint_matches(row,partner,atom):
    if 'pdb_serials' in row:
        return row['pdb_serials'][partner-1] == atom['serial']
    prefix=f'ptnr{partner}_'
    if blank(row.get(prefix+'label_asym_id')):
        checks={'label_asym_id':'label_asym','label_comp_id':'label_comp','label_atom_id':'label_atom'}
        if any(blank(row.get(prefix+k)) != atom.get(v,'') for k,v in checks.items()):
            return False
        seq=blank(row.get(prefix+'label_seq_id'))
        if seq and seq != atom.get('label_seq'):
            return False
        auth_seq=blank(row.get(prefix+'auth_seq_id'))
        if auth_seq and auth_seq != str(atom['resid']):
            return False
    else:
        checks={'auth_asym_id':'chain','auth_comp_id':'resname','auth_atom_id':'name','auth_seq_id':'resid'}
        if any(blank(row.get(prefix+k)) != str(atom[v]) for k,v in checks.items()):
            return False
    ins=blank(row.get(f'pdbx_ptnr{partner}_PDB_ins_code'))
    alt=blank(row.get(f'pdbx_ptnr{partner}_label_alt_id'))
    return ins == atom['icode'] and (not alt or alt == atom['altloc'])


def ccd_template(path,component):
    cif=MMCIF2Dict(str(path))
    atoms=[a for a in category(cif,'_chem_comp_atom') if a.get('comp_id')==component]
    bonds=[b for b in category(cif,'_chem_comp_bond') if b.get('comp_id')==component]
    if not atoms or len({a['atom_id'] for a in atoms}) != len(atoms):
        raise ValueError('CCD atom list missing or duplicated.')
    return atoms,bonds


def graph_from_ccd(ccd_atoms,ccd_bonds,observed):
    heavy=[a for a in ccd_atoms if a['type_symbol'].upper() not in ('H','D')]
    names={a['atom_id']:i for i,a in enumerate(heavy)}
    all_atoms={a['atom_id']:a for a in ccd_atoms}
    hydrogens=Counter()
    for bond in ccd_bonds:
        a,b=bond['atom_id_1'],bond['atom_id_2']
        if a not in all_atoms or b not in all_atoms:
            raise ValueError('CCD bond refers to absent atom.')
        if a in names and all_atoms[b]['type_symbol'].upper() in ('H','D'):
            hydrogens[a]+=1
        if b in names and all_atoms[a]['type_symbol'].upper() in ('H','D'):
            hydrogens[b]+=1
    mol=Chem.RWMol()
    for a in heavy:
        atom=Chem.Atom(a['type_symbol'].capitalize())
        if not blank(a.get('charge')):
            raise ValueError('CCD formal charge unknown; do not substitute oxidation state.')
        atom.SetFormalCharge(int(a['charge'])); atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(hydrogens[a['atom_id']])
        atom.SetProp('_CCDAtomName',a['atom_id']); mol.AddAtom(atom)
    types={'SING':Chem.BondType.SINGLE,'DOUB':Chem.BondType.DOUBLE,'TRIP':Chem.BondType.TRIPLE,'AROM':Chem.BondType.AROMATIC}
    for b in ccd_bonds:
        a,c=b['atom_id_1'],b['atom_id_2']
        if a in names and c in names:
            order=b['value_order'].upper()
            if order not in types:
                raise ValueError(f'Unsupported CCD bond type {order}; explicit chemistry review required.')
            mol.AddBond(names[a],names[c],types[order])
    mol=mol.GetMol()
    Chem.SanitizeMol(mol)
    conf=Chem.Conformer(len(heavy)); conf.Set3D(True)
    for i,a in enumerate(heavy):
        conf.SetAtomPosition(i,observed[a['atom_id']]['xyz'])
    mol.AddConformer(conf)
    return mol,heavy


def audit(structure,ccd_dir,out,element='Pt',model_index=0,altloc='A',source_kind='experimental'):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError('Refusing to overwrite audit directory.')
    atoms,connections,info=read_structure(structure)
    models=list(dict.fromkeys(a['model'] for a in atoms))
    if not 0 <= model_index < len(models):
        raise ValueError('model_index is outside available MODELs.')
    element=element.upper()
    if not is_metal(Chem.GetPeriodicTable().GetAtomicNumber(element.capitalize())):
        raise ValueError('--element must identify a supported metal.')
    model_atoms=[a for a in atoms if a['model']==models[model_index]]
    selected=[a for a in model_atoms if not a['altloc'] or a['altloc']==altloc]
    groups=defaultdict(list)
    for atom in selected:
        groups[residue_key(atom)].append(atom)
    keys=list(dict.fromkeys(residue_key(a) for a in model_atoms if a['element']==element))
    protein=[a for a in selected if a['record']=='ATOM' and a['resname'] in restype_3to1]
    sequence={}
    for a in protein:
        sequence.setdefault(a['chain'],{})[(a['resid'],a['icode'])]=restype_3to1[a['resname']]
    sequence_hashes={chain:hashlib.sha256(''.join(residues.values()).encode()).hexdigest() for chain,residues in sequence.items()}
    report=dict(version=1,source_kind=source_kind,structure=str(Path(structure).resolve()),structure_sha256=sha(structure),
                model_index=model_index,model_id=models[model_index],altloc=altloc,element=element,
                protein_observed_sequence_hashes=sequence_hashes,source_info=info,sites=[],
                notes=['Observed-sequence hashes detect exact duplicates, not protein-family homology.',
                       'Contacts are candidates, not inferred bonds. Absence of struct_conn is not absence of coordination.',
                       'No missing atoms, symmetry mates, protonation states or oxidation states are invented.'])
    out.mkdir(parents=True)
    for index,key in enumerate(keys):
        chain,component,resid,icode=key
        rows=groups[key]; metals=[a for a in rows if a['element']==element]
        site=dict(site_id=f'site_{index:03d}',selector=dict(chain=chain,resname=component,resid=resid,icode=icode),
                  status='needs_review',flags=[],blockers=[],observed_atoms=rows,external_connections=[],candidate_contacts=[])
        folder=out/site['site_id']; folder.mkdir()
        if not metals:
            site['blockers'].append('metal_absent_in_selected_altloc')
        if len(metals)>1:
            site['blockers'].append('multiple_selected_metal_atoms')
        if sum(is_metal(Chem.GetPeriodicTable().GetAtomicNumber(a['element'].capitalize())) for a in rows)>1:
            site['blockers'].append('multiple_metal_centers_require_separate_representation_review')
        if len(chain)>1:
            site['blockers'].append('multi_character_auth_chain_not_supported_by_current_PDB_bridge')
        if not protein:
            site['blockers'].append('no_supported_protein')
        if any(a['icode'] for a in protein):
            site['blockers'].append('protein_insertion_codes_require_explicit_reindexing')
        observed={a['name']:a for a in rows if a['element'] not in ('H','D')}
        if len(observed)!=sum(a['element'] not in ('H','D') for a in rows):
            site['blockers'].append('duplicate_atom_names_in_selected_altloc')
        if any(a['occupancy'] is None or a['occupancy']<=0 for a in rows):
            site['blockers'].append('unknown_or_zero_occupancy')
        if any(a['occupancy'] is not None and a['occupancy']<.9 for a in rows):
            site['flags'].append('partial_occupancy')
        if any(a['altloc'] for a in model_atoms if residue_key(a)==key):
            site['flags'].append('alternate_conformers')
        if any(a['bfactor'] is None or a['bfactor']>60 for a in rows):
            site['flags'].append('unknown_or_high_B_factor')
        if info['resolution_A'] is None or info['resolution_A']>2.5:
            site['flags'].append('unknown_or_low_resolution')
        for connection in connections:
            for partner in (1,2):
                if any(endpoint_matches(connection,partner,a) for a in rows):
                    others=[a for a in selected if endpoint_matches(connection,3-partner,a)]
                    symmetry=[blank(connection.get(f'ptnr{i}_symmetry')) for i in (1,2)]
                    nonidentity=any(s and s not in ('1_555','1') for s in symmetry)
                    if nonidentity or not others or any(residue_key(a)!=key for a in others):
                        site['external_connections'].append(dict(record=connection,matched_partner_atoms=others,
                                                                 symmetry_expansion_required=nonidentity))
                    break
        if site['external_connections']:
            site['blockers'].append('external_connectivity_not_represented_by_ligand_only_trainer')
        for metal in metals:
            for atom in selected:
                if residue_key(atom)==key or atom['element'] not in ('N','O','S','SE','CL'):
                    continue
                distance=float(np.linalg.norm(np.array(atom['xyz'])-metal['xyz']))
                if distance<=3.5:
                    site['candidate_contacts'].append(dict(metal_atom=metal['name'],atom=atom,distance_A=distance,status='candidate_only'))
        if site['candidate_contacts']:
            site['flags'].append('external_coordination_candidates_need_review')
        ccd=Path(ccd_dir)/(component+'.cif')
        if not ccd.exists():
            site['blockers'].append('CCD_template_missing')
        else:
            site['ccd_path']=str(ccd.resolve()); site['ccd_sha256']=sha(ccd)
            try:
                ccd_atoms,ccd_bonds=ccd_template(ccd,component)
                expected={a['atom_id']:a for a in ccd_atoms if a['type_symbol'].upper() not in ('H','D')}
                site['missing_atom_names']=sorted(set(expected)-set(observed))
                site['unexpected_atom_names']=sorted(set(observed)-set(expected))
                if site['missing_atom_names'] or site['unexpected_atom_names']:
                    site['blockers'].append('observed_atoms_do_not_match_complete_CCD')
                elif any(expected[name]['type_symbol'].upper()!=atom['element'] for name,atom in observed.items()):
                    site['blockers'].append('CCD_element_mismatch')
                elif 'duplicate_atom_names_in_selected_altloc' not in site['blockers']:
                    mol,heavy=graph_from_ccd(ccd_atoms,ccd_bonds,observed)
                    with Chem.SDWriter(str(folder/'ligand.sdf')) as writer:
                        writer.SetForceV3000(True); writer.write(mol)
                    mapping=[dict(ligand_index=i,chain=chain,resname=component,resid=resid,icode=icode,atom=a['atom_id']) for i,a in enumerate(heavy)]
                    write_json(folder/'atom_map.json',mapping)
                    draft=[]; measurements=[]
                    for atom in mol.GetAtoms():
                        if atom.GetSymbol().upper()!=element:
                            continue
                        m=atom.GetIdx(); donors=[a.GetIdx() for a in atom.GetNeighbors()]
                        draft.append(dict(metal=m,donors=donors,geometry='unassigned',reviewed=False,
                                          source=f'CCD:{component}; observed:{report["structure_sha256"]}'))
                        xyz=mol.GetConformer().GetPositions(); vectors=xyz[donors]-xyz[m]
                        distances=np.linalg.norm(vectors,axis=-1)
                        angles=[]
                        if len(distances) and np.any(distances<1e-4):
                            site['blockers'].append('degenerate_metal_donor_distance')
                        else:
                            for i,j in itertools.combinations(range(len(donors)),2):
                                degrees=float(np.degrees(np.arccos(np.clip(np.dot(vectors[i],vectors[j])/(distances[i]*distances[j]),-1,1))))
                                angles.append(dict(donors=[donors[i],donors[j]],degrees=degrees))
                        plane=None
                        if len(donors)==4:
                            points=xyz[[m]+donors]; plane=float(np.linalg.svd(points-points.mean(0),compute_uv=False)[-1]/np.sqrt(5))
                        measurements.append(dict(metal=m,donors=donors,distances_A=distances.tolist(),angles=angles,plane_rms_A=plane))
                    write_json(folder/'annotations.draft.json',dict(inputs={},geometry_sites=draft,protein_coordination_labels=[]))
                    site['measurements']=measurements
                    site['candidate_files']=dict(ligand_sdf=str(folder/'ligand.sdf'),atom_map=str(folder/'atom_map.json'),
                                                 annotations_draft=str(folder/'annotations.draft.json'))
                    site['candidate_hashes']={k:sha(v) for k,v in site['candidate_files'].items()}
                    site['flags'].append('CCD_graph_charge_stereo_and_metal_bond_semantics_need_review')
            except Exception as error:
                site['blockers'].append('CCD_graph_export_failed')
                site['graph_error']=f'{type(error).__name__}: {error}'
        if site['external_connections']:
            site['classification']='metal_adduct_or_external_link_declared'
        elif len(observed)==1:
            site['classification']='isolated_metal_record_not_proof_of_free_ion'
        elif component=='CPT' and not site.get('missing_atom_names') and site.get('candidate_files'):
            site['classification']='complete_CPT_candidate_not_chemically_validated'
        elif component=='CPT':
            site['classification']='incomplete_CPT_or_adduct_candidate'
        else:
            site['classification']='other_metal_containing_component'
        site['blockers']=sorted(set(site['blockers']));site['flags']=sorted(set(site['flags']))
        if site['blockers']:
            site['status']='blocked_for_current_trainer'
        write_json(folder/'site.json',site)
        report['sites'].append(site)
    report['summary']=dict(metal_sites=len(keys),training_ready=0,
                            blocked=sum(bool(s['blockers']) for s in report['sites']),
                            needs_review=sum(not s['blockers'] for s in report['sites']))
    write_json(out/'audit.json',report)
    reviews=[]
    for site in report['sites']:
        if site['blockers'] or not site.get('candidate_files'):
            continue
        # Keep the hashed draft immutable. Only the separate review copy is edited.
        review_file=out/site['site_id']/'annotations.review.json'
        review_file.write_bytes(Path(site['candidate_files']['annotations_draft']).read_bytes())
        reviews.append(dict(id=site['site_id'],audit='audit.json',site_id=site['site_id'],
            annotations=review_file.relative_to(out).as_posix(),
            chains=sorted(set(sequence_hashes)|{site['selector']['chain']}),group='',split='train',
            reviewed=False,review_source='',acknowledged_flags=[]))
    write_json(out/'review_template.json',dict(version=1,records=reviews))
    lines=['# Metal reference audit','',f'Source kind: {source_kind}. Training-ready records: 0.',
           '', '| Site | Classification | Status | Blockers | Review flags |', '|---|---|---|---|---|']
    for site in report['sites']:
        lines.append('| '+' | '.join([site['site_id'],site['classification'],site['status'],
                     ', '.join(site['blockers']) or 'None',', '.join(site['flags']) or 'None'])+' |')
    lines+=['','Measurements, atom selectors, connectivity evidence and provenance are in `audit.json`.',
            'Edit the separate annotations.review.json and review_template.json only after chemical/structure review.',
            'A standalone metal record does not prove a free ion; a complete CPT atom list does not prove valid cisplatin geometry.']
    (out/'audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(report['summary']))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--structure',required=True);p.add_argument('--ccd-dir',required=True);p.add_argument('--out',required=True)
    p.add_argument('--element',default='Pt');p.add_argument('--model-index',type=int,default=0);p.add_argument('--altloc',default='A')
    p.add_argument('--source-kind',choices=['experimental','synthetic','generated'],required=True)
    audit(**vars(p.parse_args()))


if __name__=='__main__':
    main()
