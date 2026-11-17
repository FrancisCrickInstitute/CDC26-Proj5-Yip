"""Export one source-preserving biological assembly per PDB with auditable bonds.

Reference-derived contact candidates remain in SiteRecord JSON, never silently
become deposited bonds. Whole polymer chains and all cofactors/waters are retained.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import gemmi

from metalprep.curate import _fetch, RCSB_ENTRY, _ccd_bonds


def category(block, prefix):
    table = block.find_mmcif_category(prefix)
    tags = list(table.tags)
    return tags, [dict(zip(tags, list(row))) for row in table]


def value(row, key, default=''):
    v = row.get(key, default)
    return '' if v in ('.', '?', '') else gemmi.cif.as_string(v)


def atom_key(row):
    p='_atom_site.'
    return (value(row,p+'auth_asym_id'), value(row,p+'auth_comp_id') or value(row,p+'label_comp_id'),
            value(row,p+'auth_seq_id'), value(row,p+'pdbx_PDB_ins_code'),
            value(row,p+'auth_atom_id') or value(row,p+'label_atom_id'))


def record_key(a):
    return a['chain'],a['resname'],str(a['resid']),a.get('icode',''),a['atom']


def xyz(row):
    return np.array([float(row['_atom_site.Cartn_'+a]) for a in 'xyz'])


def export(records, out, cache):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    cache=Path(cache)
    pid=records[0]['pdb_id']
    source=Path(records[0]['provenance']['structure']['path'])
    if len({r['provenance']['structure']['sha256'] for r in records}) != 1:
        raise ValueError('Assembly source differs across records')
    doc=gemmi.cif.read(str(source));block=doc.sole_block()
    tags,rows=category(block,'_atom_site.')
    model=value(rows[0],'_atom_site.pdbx_PDB_model_num','1') or '1'
    kept=[];removed=[]
    for r in rows:
        if value(r,'_atom_site.pdbx_PDB_model_num','1') not in ('',model):
            removed.append({'id':r['_atom_site.id'],'reason':'other_model'});continue
        if value(r,'_atom_site.label_alt_id') not in ('','A'):
            removed.append({'id':r['_atom_site.id'],'reason':'unselected_altloc'});continue
        if not np.isfinite(xyz(r)).all():
            raise ValueError('Nonfinite source coordinates')
        kept.append(r)
    index={}
    for r in kept:
        k=atom_key(r)
        if k in index:
            raise ValueError('Ambiguous selected atom identity: '+str(k))
        index[k]=r
    loop=block.init_loop('_atom_site.',[t[len('_atom_site.'):] for t in tags])
    for row in kept:loop.add_row([row[t] for t in tags])
    # Filter anisotropic rows by the retained original atom IDs.
    atags,arows=category(block,'_atom_site_anisotrop.')
    if atags:
        ids={r['_atom_site.id'] for r in kept}
        loop=block.init_loop('_atom_site_anisotrop.',[t[len('_atom_site_anisotrop.'):] for t in atags])
        for row in arows:
            if row['_atom_site_anisotrop.id'] in ids:loop.add_row([row[t] for t in atags])
    entry_prov=_fetch(RCSB_ENTRY.format(pid=pid),cache/(pid+'.cif'))
    entry=gemmi.cif.read(entry_prov['path']).sole_block()
    _,entry_atoms=category(entry,'_atom_site.')
    original={atom_key(r):r for r in entry_atoms
              if value(r,'_atom_site.label_alt_id') in ('','A')
              and value(r,'_atom_site.pdbx_PDB_model_num','1') in ('','1')}
    _,connections=category(entry,'_struct_conn.')
    conn=[];seen=set();unmapped=[]

    def add(a,b,kind,evidence):
        key=(tuple(sorted((a,b))),kind)
        if key in seen:return
        if a not in index or b not in index:
            raise ValueError('Connection does not resolve in exported assembly')
        seen.add(key)
        conn.append(dict(a=a,b=b,kind=kind,evidence=evidence,
                         distance=float(np.linalg.norm(xyz(index[a])-xyz(index[b])))))

    for row in connections:
        ends=[]
        for n in (1,2):
            p=f'_struct_conn.ptnr{n}_'
            ends.append((value(row,p+'auth_asym_id'),value(row,p+'auth_comp_id') or value(row,p+'label_comp_id'),
                         value(row,p+'auth_seq_id'),value(row,f'_struct_conn.pdbx_ptnr{n}_PDB_ins_code'),
                         value(row,p+'label_atom_id')))
        identity_symmetry=all(value(row,f'_struct_conn.ptnr{n}_symmetry') in ('','1_555') for n in (1,2))
        matched=identity_symmetry and all(k in index and k in original and np.linalg.norm(xyz(index[k])-xyz(original[k]))<0.002 for k in ends)
        if matched:
            add(*ends,value(row,'_struct_conn.conn_type_id'),
                'deposited_entry_struct_conn:'+value(row,'_struct_conn.id'))
        else:
            unmapped.append(value(row,'_struct_conn.id'))

    # Include source CCD internal metal links for every represented component.
    # The chemical bond dictionary is also included, retaining absorbed OXY O-O.
    components=sorted({k[1] for k in index})
    chem_rows=[];ccd_prov=[]
    residues={}
    for k in index:residues.setdefault(k[:4],{})[k[-1]]=k
    for comp in components:
        bonds,prov=_ccd_bonds(comp,cache)
        ccd_prov.append(prov)
        ct,cr=category(gemmi.cif.read(prov['path']).sole_block(),'_chem_comp_bond.')
        for r in cr:
            chem_rows.append([r.get('_chem_comp_bond.'+x,'?') for x in
                              ('comp_id','atom_id_1','atom_id_2','value_order','pdbx_aromatic_flag')])
        for rk,amap in residues.items():
            if rk[1]!=comp:continue
            for a,b,_ in bonds:
                if a not in amap or b not in amap:continue
                ka,kb=amap[a],amap[b]
                ea=gemmi.Element(value(index[ka],'_atom_site.type_symbol'))
                eb=gemmi.Element(value(index[kb],'_atom_site.type_symbol'))
                if ea.is_metal != eb.is_metal:
                    add(ka,kb,'metalc','deposited_CCD:'+comp)

    if chem_rows:
        loop=block.init_loop('_chem_comp_bond.',['comp_id','atom_id_1','atom_id_2','value_order','pdbx_aromatic_flag'])
        for row in chem_rows:loop.add_row(row)
    ctags=['id','conn_type_id']
    for n in (1,2):
        ctags += [f'ptnr{n}_label_asym_id',f'ptnr{n}_label_comp_id',f'ptnr{n}_label_seq_id',f'ptnr{n}_label_atom_id',
                  f'pdbx_ptnr{n}_label_alt_id',f'ptnr{n}_auth_asym_id',f'ptnr{n}_auth_seq_id',
                  f'pdbx_ptnr{n}_PDB_ins_code',f'ptnr{n}_symmetry']
    ctags += ['details','pdbx_dist_value']
    loop=block.init_loop('_struct_conn.',ctags)
    for i,c in enumerate(conn,1):
        row=[f'curated{i}',c['kind']]
        for k in (c['a'],c['b']):
            a=index[k]
            row += [a.get('_atom_site.'+x,'?') for x in
                    ('label_asym_id','label_comp_id','label_seq_id','label_atom_id','label_alt_id','auth_asym_id','auth_seq_id','pdbx_PDB_ins_code')]
            row += ['1_555']
        row += [gemmi.cif.quote(c['evidence']),f'{c["distance"]:.6f}']
        loop.add_row(row)
    path=out/(pid+'_curated.cif')
    doc.write_file(str(path))
    # Round-trip validation: identities, all original atom-site values, coordinates and graph.
    roundtrip=gemmi.cif.read(str(path)).sole_block()
    _,roundrows=category(roundtrip,'_atom_site.')
    assert len(roundrows)==len(kept)
    assert all(a==b for a,b in zip(kept,roundrows)), 'Atom-site value changed during export'
    structure=gemmi.make_structure_from_block(roundtrip)
    assert sum(1 for ch in structure[0] for res in ch for a in res)==len(kept)
    max_error=0.;site_audits=[];geometry_conflicts=[]
    for r in records:
        for a in r['atoms']:
            error=float(np.linalg.norm(xyz(index[record_key(a)])-a['xyz']))
            max_error=max(max_error,error)
            assert error<0.002
        mk=record_key(r['atoms'][r['metal_index']])
        supported=[c for c in conn if mk in (c['a'],c['b'])]
        inferred=[e for e in r['edges'] if e['type']=='coord_ligand' and e['provenance']=='inferred']
        measured=(r.get('geometry_full_shell') or {}).get('coordination_number')
        if measured is not None and len(supported)!=measured:
            geometry_conflicts.append(dict(record_id=r['record_id'],deposited_connection_count=len(supported),
                candidate_geometry_CN=measured,
                explanation='Source connections and distance-derived shell differ; neither silently replaces the other.'))
        site_audits.append({'record_id':r['record_id'],'source_supported_metal_connections':supported,
                            'inferred_edges_in_sidecar_only':inferred})
    missing_backbone=[]
    for ch in structure[0]:
        for res in ch:
            info=gemmi.find_tabulated_residue(res.name)
            if info and info.is_amino_acid():
                names={a.name for a in res}
                absent=sorted({'N','CA','C'}-names)
                if absent:missing_backbone.append(dict(chain=ch.name,residue=str(res.seqid),component=res.name,missing=absent))
    audit=dict(pdb_id=pid,path=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
               original_source=records[0]['provenance']['structure'],entry_source=entry_prov,ccd_sources=ccd_prov,
               input_atoms=len(rows),output_atoms=len(kept),removed_atoms=removed,
               selection='first deposited model; shared atoms + altloc A; whole biological assembly retained',
               all_retained_atom_site_values_unchanged=True,site_coordinate_max_error_A=max_error,
               missing_backbone_atoms=missing_backbone,
               zero_occupancy_atoms=sum(float(r.get('_atom_site.occupancy','1'))<=0 for r in kept),
               unresolved_entry_connection_ids=unmapped,source_supported_connection_count=len(conn),
               geometry_source_disagreements=geometry_conflicts,
               site_audits=site_audits,
               review_state='structure_roundtrip_verified; chemistry_candidates_require_review',
               optimizer_steps=0)
    (out/(pid+'_qc.json')).write_text(json.dumps(audit,indent=2),encoding='utf-8')
    return audit
