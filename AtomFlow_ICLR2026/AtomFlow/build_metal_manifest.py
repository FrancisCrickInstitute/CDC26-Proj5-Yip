"""Materialize explicitly reviewed audit candidates into a training manifest.

This validates recorded scientific curation decisions; it never invents reviews,
repairs missing atoms, or promotes distance contacts to coordination labels.
"""
import argparse
import json
from pathlib import Path
import re

from audit_metal_reference import sha, write_json


def plan(decisions_path, smoke_test=False):
    decisions_path=Path(decisions_path).resolve()
    document=json.loads(decisions_path.read_text(encoding='utf-8-sig'))
    if document.get('version')!=1 or not document.get('records'):
        raise ValueError('Decisions require version=1 and nonempty records.')
    records=[]; seen=set(); seen_sites=set()
    for row in document['records']:
        required={'id','audit','site_id','annotations','chains','group','split','reviewed','review_source','acknowledged_flags'}
        if set(row)!=required:
            raise ValueError(f'Review record fields must be {sorted(required)}.')
        if not re.fullmatch(r'[A-Za-z0-9_-]+',row['id']) or row['id'] in seen:
            raise ValueError('Record IDs must be unique safe directory names.')
        if row['reviewed'] is not True or not isinstance(row['review_source'],str) or not row['review_source'].strip():
            raise ValueError('A named review_source and reviewed=true are required.')
        if row['split'] not in ('train','validation') or not isinstance(row['group'],str) or not row['group'].strip():
            raise ValueError('Provide a curated group and train/validation split.')
        if not isinstance(row['chains'],list) or not row['chains'] or any(not isinstance(c,str) for c in row['chains']):
            raise ValueError('Explicit author chains must include protein and ligand chains.')
        audit_path=(decisions_path.parent/row['audit']).resolve()
        report=json.loads(audit_path.read_text())
        if report.get('source_kind') not in ('experimental','synthetic','generated'):
            raise ValueError('Invalid audited source kind.')
        if report['source_kind']!='experimental' and not smoke_test:
            raise ValueError('Nonexperimental audit requires --smoke-test.')
        sites=[s for s in report['sites'] if s['site_id']==row['site_id']]
        if len(sites)!=1:
            raise ValueError('Review site_id must identify exactly one audited site.')
        site=sites[0]
        identity=(report['structure_sha256'],tuple(site['selector'].values()),report['model_index'],report['altloc'])
        if identity in seen_sites:
            raise ValueError('Duplicate site in decisions.')
        seen_sites.add(identity);seen.add(row['id'])
        if site['blockers']:
            raise ValueError(f'{row["id"]} blocked for current trainer: {site["blockers"]}')
        if not set(site['flags']).issubset(set(row['acknowledged_flags'])):
            raise ValueError('Every audit flag needs explicit acknowledgement in the recorded review.')
        if sha(report['structure'])!=report['structure_sha256'] or sha(site['ccd_path'])!=site['ccd_sha256']:
            raise ValueError('Source structure/CCD changed after audit; re-audit required.')
        for key,path in site['candidate_files'].items():
            if sha(path)!=site['candidate_hashes'][key]:
                raise ValueError('Candidate file changed after audit; re-audit required.')
        annotations=(decisions_path.parent/row['annotations']).resolve()
        ann=json.loads(annotations.read_text())
        if not ann.get('geometry_sites') or any(s.get('reviewed') is not True or not s.get('source') for s in ann['geometry_sites']):
            raise ValueError('Draft or empty geometry annotations cannot become training targets.')
        if ann.get('protein_coordination_labels'):
            raise ValueError('Protein side-chain coordination is not supported by the current trainer.')
        if site['selector']['chain'] not in row['chains']:
            raise ValueError('Selected chains must include the mapped ligand author chain.')
        hashes={c:h for c,h in report['protein_observed_sequence_hashes'].items() if c in row['chains']}
        if not hashes:
            raise ValueError('Selected chains contain no audited protein.')
        records.append(dict(review=row,audit=report,site=site,annotations=annotations,
                            sequence_hashes=hashes,audit_sha256=sha(audit_path)))
    train=[r for r in records if r['review']['split']=='train']
    val=[r for r in records if r['review']['split']=='validation']
    if not train or (not val and not smoke_test):
        raise ValueError('Experimental manifest needs both train and validation records.')
    for field,get in [('group',lambda r:{r['review']['group']}),
                      ('structure',lambda r:{r['audit']['structure_sha256']}),
                      ('observed protein sequence',lambda r:set(r['sequence_hashes'].values()))]:
        a=set().union(*(get(r) for r in train));b=set().union(*(get(r) for r in val))
        if a & b:
            raise ValueError(f'Train/validation leakage by {field}.')
    return records


def build(decisions,out,smoke_test=False,max_tokens=256):
    out=Path(out).resolve()
    if out.exists():
        raise FileExistsError('Refusing to overwrite manifest output directory.')
    records=plan(decisions,smoke_test)
    from prepare_metal_dataset import prepare
    import numpy as np
    from entity import entity_constants as ec
    out.mkdir(parents=True)
    manifest=dict(version=1,records=[])
    try:
        for record in records:
            row,report,site=record['review'],record['audit'],record['site']
            folder=out/'prepared'/row['id']
            metadata=prepare(report['structure'],site['candidate_files']['ligand_sdf'],site['candidate_files']['atom_map'],
                folder,annotations=record['annotations'],model_index=report['model_index'],altloc=report['altloc'],
                chains=row['chains'],source_kind=report['source_kind'])
            with np.load(folder/'features.npz',allow_pickle=False) as raw:
                offset=metadata['ligand_token_offset']
                if len(raw['target_feat'])>max_tokens:
                    raise ValueError('Prepared reference exceeds max_tokens; select a supported chain/domain explicitly.')
                if not raw['all_atom_mask'][:offset,[ec.atom_order[a] for a in ('N','CA','C')]].all():
                    raise ValueError('Prepared reference has missing protein backbone atoms.')
            metadata['protein_observed_sequence_hashes']=record['sequence_hashes']
            metadata['curation']=dict(review=row,decisions_sha256=sha(decisions),audit_sha256=record['audit_sha256'],
                CCD_sha256=site['ccd_sha256'],note='Recorded review, not automatic chemical validation.')
            write_json(folder/'metadata.json',metadata)
            manifest['records'].append(dict(id=row['id'],path=folder.relative_to(out).as_posix(),split=row['split'],group=row['group']))
        write_json(out/'manifest.json',manifest)
        write_json(out/'build_report.json',dict(completed=True,smoke_test=smoke_test,records=len(records),decisions_sha256=sha(decisions)))
    except Exception as error:
        write_json(out/'failure.json',dict(completed=False,error_type=type(error).__name__,error=str(error)))
        raise
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decisions',required=True);p.add_argument('--out',required=True)
    p.add_argument('--smoke-test',action='store_true');p.add_argument('--max-tokens',type=int,default=256)
    print(json.dumps(build(**vars(p.parse_args())),indent=2))


if __name__=='__main__':
    main()
