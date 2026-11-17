"""Rebuild structures from PDB entries/assemblies and CCD; never read old curated data.

python code/curate_dataset.py --config configs/seven_samples.json --cache raw_sources --out rebuilt
Use --source-lock sources.lock.json --offline to replay pinned raw inputs.
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.metadata
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import export_curated_data as exporter
import metalprep.curate as core


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def validate_config(cfg):
    if cfg['schema'] != 'curation-batch/1':
        raise ValueError('Unsupported batch schema')
    policy = cfg['policy']
    if policy != dict(altloc=policy.get('altloc'), model=1, split='', tier=''):
        raise ValueError('Only first model and unassigned split/tier are supported')
    if len(policy['altloc']) != 1 or not policy['altloc'].isalnum():
        raise ValueError('altloc must be one alphanumeric character')
    seen = set()
    for sample in cfg['samples']:
        key = exporter.safe_id(sample['sample_id'])
        if key in seen:
            raise ValueError('Duplicate sample_id')
        seen.add(key)
        for name in ('pdb_id', 'comp_id'):
            exporter.safe_id(sample[name])
        if type(sample['instance']) is not int or sample['instance'] < 0:
            raise ValueError('Explicit nonnegative instance required')
        if type(sample['assembly']) is not int or sample['assembly'] < 1:
            raise ValueError('Explicit positive assembly required')
        if type(sample['expand_assembly']) is not bool:
            raise ValueError('Explicit expansion policy required')
    if not seen:
        raise ValueError('Empty batch')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--cache', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--source-lock', type=Path)
    ap.add_argument('--offline', action='store_true')
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    validate_config(cfg)
    lock = json.loads(args.source_lock.read_text()) if args.source_lock else None
    if args.offline and lock is None:
        raise ValueError('--offline requires --source-lock')
    if lock and lock['config_sha256'] != sha(args.config):
        raise ValueError('Configuration differs from source lock')
    args.cache = args.cache.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=False)
    args.cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, args.out / 'config.used.json')
    requests = {}
    original_fetch = core._fetch

    def pinned_fetch(url, dest):
        dest = Path(dest)
        key = dest.relative_to(args.cache).as_posix()
        expected = lock['files'].get(key) if lock else None
        if lock and (not expected or expected['url'] != url):
            raise ValueError(f'Unpinned raw input: {key}')
        if args.offline and not dest.is_file():
            raise FileNotFoundError(f'Offline raw input missing: {key}')
        if expected and dest.exists() and sha(dest) != expected['sha256']:
            raise ValueError(f'Raw input hash mismatch: {key}')
        result = original_fetch(url, dest)
        if expected and result['sha256'] != expected['sha256']:
            raise ValueError(f'Download hash mismatch: {key}')
        requests[key] = dict(url=url, sha256=result['sha256'], bytes=result['bytes'])
        return result

    # An unavailable assembly must not silently change the batch input to the ASU.
    def strict_structure(pid, assembly, cache):
        return pinned_fetch(core.RCSB_ASSEMBLY.format(pid=pid, n=assembly),
                            Path(cache) / f'{pid}-assembly{assembly}.cif'), []

    core._fetch = pinned_fetch
    core._fetch_structure = strict_structure
    final = args.out / 'data/processed/finetune'
    final.mkdir(parents=True)
    tables = {name: [] for name in ('manifest.csv', 'all_records.csv', 'review_required.csv', 'not_directly_usable.csv')}
    sample_reports = []
    for sample in cfg['samples']:
        sid = sample['sample_id']
        run_out = args.out / 'sample_runs' / sid
        run_args = SimpleNamespace(curated_package=None, input=None, pdb_id=sample['pdb_id'],
            comp_id=sample['comp_id'], assembly=sample['assembly'], instance=sample['instance'],
            expand_assembly=sample['expand_assembly'], assembly_overrides=None,
            altloc=cfg['policy']['altloc'], cache=args.cache, out=run_out)
        print(f'Curating {sid} from raw input', flush=True)
        with (args.out / f'{sid}.log').open('w', encoding='utf-8') as log, contextlib.redirect_stdout(log):
            status = exporter.run(run_args)
        if status:
            raise ValueError(f'Curation failed for {sid}; see sample log and excluded table')
        source_dir = run_out / 'data/processed/finetune'
        main_rows = list(csv.DictReader((source_dir / 'manifest.csv').open()))
        if len(main_rows) != 1:
            raise ValueError(f'Expected exactly one unique complex for {sid}, found {len(main_rows)}')
        # Copy generated files unchanged; only combine CSVs. No old output is used.
        for src in (run_out / 'data').rglob('*'):
            if not src.is_file() or src.name in tables:
                continue
            dst = args.out / 'data' / src.relative_to(run_out / 'data')
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists() and sha(dst) != sha(src):
                raise ValueError(f'Conflicting generated data: {dst}')
            if not dst.exists():
                shutil.copyfile(src, dst)
        for name in tables:
            tables[name].extend(csv.DictReader((source_dir / name).open()))
        sample_reports.append(dict(sample_id=sid, generated_site_id=main_rows[0]['site_id'],
                                   selection=sample, source=json.loads((run_out/'export_summary.json').read_text())['source']))
    for name, rows in tables.items():
        exporter.write_csv(final / name, rows)
    exporter.write_csv(final / 'no_missing_value_adapter_required.csv',
        [r for r in tables['manifest.csv'] if r['requires_charge_mask']=='False' and r['requires_donor_mask']=='False'])
    dump(args.out / 'sources.lock.json', dict(schema='curation-source-lock/1', config_sha256=sha(args.config), files=requests))
    from adapt_to_infrastructure import adapt
    adapt(args.out, args.out / 'm1_input')
    dump(args.out / 'run_report.json', dict(samples=sample_reports, unique_complexes=len(tables['manifest.csv']),
        config_sha256=sha(args.config), versions={p: importlib.metadata.version(p) for p in ('numpy','gemmi','rdkit')},
        code_sha256={p.relative_to(Path(__file__).parent).as_posix():sha(p) for p in Path(__file__).parent.rglob('*.py')},
        offline=args.offline, raw_source_files=len(requests), featurization_performed=False, training_performed=False))
    print(f'Completed {len(sample_reports)} complexes; handoff: {args.out / "m1_input"}')


if __name__ == '__main__':
    main()
