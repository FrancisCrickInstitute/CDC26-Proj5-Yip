"""Download auditable RCSB mmCIF/CCD candidates; never label them training-ready."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import urllib.error
import urllib.request


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def request(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={
        'User-Agent':'AtomFlow-local-reference-preparation/1', 'Content-Type':'application/json'})
    with urllib.request.urlopen(req, timeout=45) as response:
        return response.read()


def discover(components, limit=20):
    nodes = [dict(type='terminal', service='text', parameters=dict(
        attribute='rcsb_nonpolymer_instance_annotation.comp_id', operator='exact_match', value=c)) for c in components]
    query = dict(query=nodes[0] if len(nodes)==1 else dict(type='group',logical_operator='or',nodes=nodes),
                 return_type='entry', request_options=dict(paginate=dict(start=0,rows=limit),
                 results_content_type=['experimental']))
    raw = request('https://search.rcsb.org/rcsbsearch/v2/query', query)
    result = json.loads(raw) if raw.strip() else dict(result_set=[],total_count=0)
    return [r['identifier'] for r in result.get('result_set',[])], query, result


def download(url, path):
    path = Path(path)
    sidecar = path.with_suffix(path.suffix+'.source.json')
    if path.exists():
        if not sidecar.exists():
            raise FileExistsError(f'Existing download has no provenance: {path}')
        provenance = json.loads(sidecar.read_text())
        if provenance['url'] != url or provenance['sha256'] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError(f'Cached download changed: {path}')
        return provenance
    content = request(url)
    if not content.lstrip().lower().startswith(b'data_'):
        raise ValueError(f'Expected mmCIF data block from {url}')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:
        stream.write(content)
    provenance = dict(url=url, downloaded_utc=datetime.now(timezone.utc).isoformat(),
                      sha256=hashlib.sha256(content).hexdigest(), bytes=len(content),
                      status='downloaded_not_curated')
    write_json(sidecar,provenance)
    return provenance


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--components',nargs='+',default=['CPT','PT'])
    p.add_argument('--pdb-ids',nargs='+',help='Explicit IDs instead of Search API discovery')
    p.add_argument('--limit',type=int,default=20)
    p.add_argument('--out',required=True)
    args = p.parse_args()
    components = list(dict.fromkeys(c.upper() for c in args.components))
    if not 1 <= args.limit <= 100 or any(not re.fullmatch(r'[A-Z0-9]{1,8}',c) for c in components):
        p.error('Use component IDs and a limit between 1 and 100.')
    out = Path(args.out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    report = dict(status='running', candidates=[], downloads=[], errors=[],
                  components=components, notes=['Component search is not an exhaustive element search.',
                  'Downloads are deposited asymmetric units; biological assemblies are not expanded.'])
    try:
        if args.pdb_ids:
            ids = list(dict.fromkeys(i.upper() for i in args.pdb_ids))
        else:
            ids, query, response = discover(components,args.limit)
            write_json(out/'search.json',dict(query=query,response=response))
        if any(not re.fullmatch(r'[0-9][A-Z0-9]{3}',i) for i in ids):
            raise ValueError('This first downloader supports classic four-character PDB IDs only.')
        report['candidates'] = ids
        jobs = [(f'https://files.rcsb.org/ligands/download/{c}.cif',out/'ccd'/f'{c}.cif') for c in components]
        jobs += [(f'https://files.rcsb.org/download/{i}.cif',out/'structures'/f'{i}.cif') for i in ids]
        for url,path in jobs:
            try:
                report['downloads'].append(dict(path=str(path),**download(url,path)))
                print(f'Downloaded/verified {path.name}',flush=True)
            except Exception as error:
                report['errors'].append(dict(url=url,error_type=type(error).__name__,error=str(error)))
                if isinstance(error,PermissionError):
                    break  # Do not retry around an environment permission restriction.
        report['status'] = 'incomplete' if report['errors'] else 'downloaded_not_curated'
    except Exception as error:
        report['status']='failed'
        report['errors'].append(dict(error_type=type(error).__name__,error=str(error)))
    write_json(out/'download_report.json',report)
    print(json.dumps(dict(status=report['status'],downloaded=len(report['downloads']),errors=report['errors']),indent=2))
    if report['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
