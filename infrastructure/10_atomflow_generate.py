#!/usr/bin/env python
"""Headless AtomFlow inference driver.

Mirrors the code path of the shipped Gradio app (app.py) exactly, but runs from the
command line so it can be driven by sbatch and produce reviewable artefacts.

The model config is EXTRACTED from app.py with `ast` rather than copied, so it is
guaranteed identical to the authors' shipped configuration.

Must be run with cwd = the AtomFlow/ directory (checkpoint path and the
sys.path.insert('./atomflow/') trick in the upstream code are both cwd-relative).
"""
import argparse, ast, json, os, platform, subprocess, sys, time

sys.path.insert(0, './atomflow/')   # vendored subpackages: gm, model, data, utils, openfold
sys.path.insert(0, os.getcwd())     # AtomFlow/ root: atomflow_utils.py lives here.
# (running `python /abs/path/script.py` puts the SCRIPT dir on sys.path[0], not cwd,
#  which is why upstream `python app.py` works and this needs the explicit insert.)


def load_shipped_cfg(app_path='app.py'):
    """Pull the `cfg = DictConfig({...})` literal straight out of app.py."""
    from omegaconf import DictConfig
    tree = ast.parse(open(app_path).read())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == 'cfg':
                    return DictConfig(ast.literal_eval(node.value.args[0]))
    raise RuntimeError(f'no `cfg = DictConfig(...)` assignment found in {app_path}')


def build_batch(ligand_spec, length, cfg, fm):
    """Identical to app.py:load_data."""
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    data_pipeline = AllAtomDataPipeline()
    feature_pipeline = AllAtomFeaturePipeline(config=cfg.get('data'))
    entity_feat_list = data_pipeline.process_data(
        name='EXP',
        current_data={
            'entities': [
                {'is_target': True, 'length': length, 'type': 'protein'},
                {'path': [ligand_spec], 'type': 'molecule'},
            ],
            'is_distillation': False,
            'resolution': 1.0,
        },
        data_dir='',
        mode='predict',
    )
    if entity_feat_list is None:
        raise RuntimeError('data_pipeline.process_data returned None '
                           '(upstream swallows the real exception at data_pipeline.py:291)')
    data = make_complex_feature(entity_feat_list=entity_feat_list)
    feats = feature_pipeline.process_features(data, 'predict')
    return fm.data_postprocess(feats, 0, 'predict')


def git_rev(path):
    try:
        return subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--smiles', help='ligand as SMILES (organics only)')
    g.add_argument('--ligand-file', help='ligand as .sdf/.mol2/.pdb -- required for metals, since SMILES cannot express dative or haptic metal-ligand bonds')
    ap.add_argument('--name', required=True, help='short label used in output filenames')
    ap.add_argument('--length', type=int, required=True, help='residue count of the designed binder')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--checkpoint', default='checkpoint/atomflow.pt')
    args = ap.parse_args()

    import torch
    os.makedirs(args.outdir, exist_ok=True)
    stem = f'{args.name}_L{args.length}_s{args.seed}'
    rec = {
        'name': args.name, 'smiles': args.smiles,
        'ligand_file': args.ligand_file, 'length': args.length,
        'seed': args.seed, 'device': args.device,
        'checkpoint': os.path.abspath(args.checkpoint),
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
        'host': platform.node(), 'torch': torch.__version__,
        'git_rev': git_rev(os.getcwd()),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'stages': {},
    }

    torch.manual_seed(args.seed)
    torch.set_printoptions(sci_mode=False)

    def stage(key, fn):
        t0 = time.time()
        try:
            out = fn()
            rec['stages'][key] = {'ok': True, 'seconds': round(time.time() - t0, 2)}
            return out
        except Exception as e:
            rec['stages'][key] = {'ok': False, 'seconds': round(time.time() - t0, 2),
                                  'error_type': type(e).__name__, 'error': str(e)[:2000]}
            rec['failed_stage'] = key
            with open(os.path.join(args.outdir, f'{stem}_manifest.json'), 'w') as fh:
                json.dump(rec, fh, indent=2)
            print(f'FAILED at stage {key}: {type(e).__name__}: {e}', file=sys.stderr)
            raise

    cfg = stage('load_cfg', load_shipped_cfg)

    def _model():
        from gm import FlowMatching
        from model.denoise import Denoise
        m = Denoise(cfg)
        fm = FlowMatching(model=m, cfg=cfg)
        sd = torch.load(args.checkpoint, map_location='cpu')
        fm.load_state_dict(sd, strict=True)
        rec['n_checkpoint_tensors'] = len(sd)
        rec['n_parameters'] = sum(p.numel() for p in m.parameters())
        return m, fm
    model, fm = stage('load_model', _model)

    ligand_spec = args.ligand_file or (args.smiles + '.smiles')
    rec['ligand_spec'] = ligand_spec
    batch = stage('featurize', lambda: build_batch(ligand_spec, args.length, cfg, fm))
    rec['n_tokens'] = int(batch['token_type'].shape[0])

    def _sample():
        b = {k: v[None, ...].to(args.device) for k, v in batch.items()}
        model.to(args.device).eval()
        with torch.no_grad():
            return b, fm.sample(b)
    b_dev, result = stage('sample', _sample)

    def _write():
        from atomflow_utils import get_generation_pdb
        pdb = get_generation_pdb(b_dev, result)
        path = os.path.join(args.outdir, f'{stem}.pdb')
        with open(path, 'w') as fh:
            fh.write(pdb)
        return path
    pdb_path = stage('write_pdb', _write)

    rec['pdb'] = os.path.abspath(pdb_path)
    rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    with open(os.path.join(args.outdir, f'{stem}_manifest.json'), 'w') as fh:
        json.dump(rec, fh, indent=2)
    print(f'OK {pdb_path}  tokens={rec["n_tokens"]}  params={rec.get("n_parameters")}')


if __name__ == '__main__':
    main()
