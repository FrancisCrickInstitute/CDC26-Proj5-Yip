"""Adapt a curated data package to infrastructure m1, without features or training."""
import argparse, csv, gzip, hashlib, json, shutil, string
from pathlib import Path
import gemmi
from rdkit import Chem


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write_csv(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)


def adapt(package, output, infrastructure_root=None):
    from types import SimpleNamespace
    a=SimpleNamespace(package=Path(package),out=Path(output),infrastructure_root=infrastructure_root)
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    shutil.copytree(a.package/'data',out/'data')
    if a.infrastructure_root:
        shutil.copytree(a.infrastructure_root,out/'infrastructure',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    dest=out/'data/processed/finetune'
    rows=list(csv.DictReader((dest/'manifest.csv').open()))
    fields=list(rows[0])
    for k in ('pdb','metals','n_metal_atoms','has_metal','protein_mmcif_path','protein_pdb_path',
              'curation_schema','cluster','cluster_size','sample_weight'):
        if k not in fields:fields.append(k)
    conversion={};reports=[]
    for row in rows:
        original=out/'data'/row['protein_path']
        if original not in conversion:
            compressed=original.with_suffix('.cif.gz')
            compressed.write_bytes(gzip.compress(original.read_bytes(),mtime=0))
            pdb=original.with_suffix('.pdb')
            st=gemmi.read_structure(str(original))
            old=[c.name for c in st[0]]
            used={n for n in old if len(n)==1 and n in string.ascii_letters+string.digits}
            available=iter(x for x in string.ascii_uppercase+string.ascii_lowercase+string.digits if x not in used)
            mapping={n:n if n in used else next(available) for n in old}
            before=[]
            for c in st[0]:
                c.name=mapping[c.name]
                for r in c:
                    for atom in r:
                        before.append((c.name,str(r.seqid),r.name,atom.name,tuple(atom.pos)))
            st.write_pdb(str(pdb))
            reread=gemmi.read_structure(str(pdb))
            after=[(c.name,str(r.seqid),r.name,atom.name,tuple(atom.pos)) for c in reread[0] for r in c for atom in r]
            if len(before)!=len(after):raise ValueError('PDB conversion atom count mismatch')
            maximum=0.
            for x,y in zip(before,after):
                if x[:4]!=y[:4]:raise ValueError('PDB conversion identity/order mismatch')
                maximum=max(maximum,max(abs(v-w) for v,w in zip(x[4],y[4])))
            if maximum>0.000501:raise ValueError('PDB coordinate conversion exceeds formatting tolerance')
            conversion[original]=(compressed,pdb,mapping,maximum)
        compressed,pdb,mapping,error=conversion[original]
        rel=lambda p:p.relative_to(out/'data').as_posix()
        row['protein_mmcif_path']=rel(original)
        row['protein_path']=rel(compressed)
        row['protein_pdb_path']=rel(pdb)
        row['pdb']=row['pdb_id']
        mol=Chem.MolFromMolFile(str(out/'data'/row['ligand_path']),sanitize=False,removeHs=False)
        metal=[atom.GetSymbol().upper() for atom in mol.GetAtoms() if gemmi.Element(atom.GetSymbol()).is_metal]
        row.update(metals=','.join(sorted(set(metal))),n_metal_atoms=len(metal),has_metal=bool(metal),
                   curation_schema='curation-contract/3',cluster='',cluster_size='',sample_weight='')
        assert row['split']==row['tier']==''
        contract_file=out/'data'/row['contract_path']
        doc=json.loads(contract_file.read_text())
        shutil.copyfile(contract_file,contract_file.with_name('handoff_contract.source_v2.json'))
        doc.update(schema='curation-contract/3',protein_sha256=sha(compressed),
                   protein_mmcif_sha256=sha(original),protein_pdb_sha256=sha(pdb),protein_chain_map=mapping,
                   protein_pdb_coordinate_max_error_A=error,
                   index_policy='SDF atom order and curated mmCIF residue order; downstream must map identities to its own token order')
        for res in doc['protein_residues']:
            res['residue_index']=res.pop('pg_residue_index',res.get('residue_index'))
        contract_file.write_text(json.dumps(doc,indent=2)+'\n')
        reports.append(dict(site_id=row['site_id'],n_metal_atoms=len(metal),metals=row['metals'],
                            protein_chain_map=mapping,pdb_max_coordinate_error_A=error,
                            ligand_file_unchanged=sha(out/'data'/row['ligand_path'])==sha(a.package/'data'/row['ligand_path'])))
    write_csv(dest/'manifest.csv',rows,fields)
    canonical={r['site_id']:r for r in rows}
    for name in ('all_records.csv','review_required.csv','no_missing_value_adapter_required.csv'):
        path=dest/name
        if not path.exists():continue
        old=list(csv.DictReader(path.open()))
        for r in old:
            if r['site_id'] in canonical:
                reason=r['reason'];status=r['handoff_status']
                r.update(canonical[r['site_id']]);r['reason']=reason;r['handoff_status']=status
        write_csv(path,old,fields)
    (out/'adaptation_report.json').write_text(json.dumps(dict(target='infrastructure',
        base_commit='2d07ed2a6309b915fe07d0ce326dd8b040b04359',items=reports,
        source_package=str(a.package.resolve()),featurization_performed=False,training_performed=False),indent=2)+'\n')
    config='''# Curation handoff validation only. Run with --modules m1.
paths:
  data: ../data
  runs: ../validation_runs
m1_preprocess:
  sources: [finetune]
  split_col: split
  splits: []
  tiers: []
  a_subtypes: []
  require_metal: true
  fits_512: true
  require_ligand_complete: true
  require_curation_contract: true
  max_resolution: 3.0
  format: sdf
  limit: 0
m3_train:
  backend: none
'''
    if a.infrastructure_root:
        (out/'infrastructure/configs/curation_handoff.yaml').write_text(config)
    print(json.dumps(dict(out=str(out),manifest_items=len(rows),target='infrastructure m1'),indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--infrastructure-root',type=Path)
    a=ap.parse_args()
    adapt(a.package,a.out,a.infrastructure_root)


if __name__=='__main__':main()
