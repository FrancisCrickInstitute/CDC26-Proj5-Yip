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
    ap.add_argument('--metal-features', action='store_true',
                    help='attach the 18-dim metal descriptor block to every token and widen '
                         'seq_dim from 147 to 165; needs a checkpoint widened by '
                         'pipeline/metal_surgery.py, otherwise load_state_dict fails on shape')
    ap.add_argument('--ligand-mode', default='diffuse', choices=['diffuse', 'fixed'],
                    help="'diffuse' co-generates the ligand conformer (the released "
                         "behaviour); 'fixed' holds the supplied conformer rigid and "
                         "generates only the protein around it, which is the right "
                         "framing for a rigid cofactor whose internal geometry is "
                         "physically invariant. Requires 08_patch_ligand_mode.py.")
    ap.add_argument('--infra-dir', default=None,
                    help='directory holding pipeline/ (defaults to this script\'s directory)')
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

    # The metal block is appended at the END of seq_feat, so the only config change needed
    # is the input width of the three matrices that consume it. Column ORDER here must match
    # pipeline/metal_surgery.py, which appends its zero columns at the end as well.
    metal_meta = None
    if args.metal_features:
        sys.path.insert(0, args.infra_dir or os.path.dirname(os.path.abspath(__file__)))
        from pipeline.metal_features import (METAL_FEAT_DIM, METAL_TABLE,
                                             attach_to_batch, describe,
                                             mol_metal_features)
        base_seq_dim = int(cfg.model.feature_embedder.seq_dim)
        cfg.model.feature_embedder.seq_dim = base_seq_dim + METAL_FEAT_DIM
        # Pair branch: a NEW zero-init tensor, not a resize, so no checkpoint surgery is
        # needed -- load_state_dict(strict=False) leaves the module's own zeros in place.
        from pipeline.metal_pair_features import METAL_PAIR_DIM
        cfg.model.feature_embedder.metal_pair_dim = METAL_PAIR_DIM
        rec['metal_features'] = {'enabled': True, 'block_dim': METAL_FEAT_DIM,
                                 'seq_dim': f'{base_seq_dim} -> {base_seq_dim + METAL_FEAT_DIM}'}
    else:
        rec['metal_features'] = {'enabled': False}

    def _model():
        from gm import FlowMatching
        from model.denoise import Denoise
        m = Denoise(cfg)
        fm = FlowMatching(model=m, cfg=cfg)
        sd = torch.load(args.checkpoint, map_location='cpu')
        # strict=False only once the metal pair branch exists: its weights are new and
        # absent from the released checkpoint. Any OTHER missing key is a real error, so
        # the missing set is checked explicitly rather than ignored.
        res = fm.load_state_dict(sd, strict=not args.metal_features)
        if args.metal_features:
            allowed = {'model.feature_embedder.linear_metal_pair_z.weight',
                       'model.feature_embedder.linear_metal_pair_z.bias'}
            unexpected = set(res.missing_keys) - allowed
            if unexpected or res.unexpected_keys:
                raise SystemExit(f'unexpected checkpoint mismatch: missing={sorted(unexpected)} '
                                 f'unexpected={sorted(res.unexpected_keys)}')
            rec['new_untrained_tensors'] = sorted(set(res.missing_keys) & allowed)
        rec['n_checkpoint_tensors'] = len(sd)
        rec['n_parameters'] = sum(p.numel() for p in m.parameters())
        return m, fm
    model, fm = stage('load_model', _model)
    # Read by the patched sampler. Setting it when the patch is absent is inert rather
    # than wrong, so guard explicitly instead of failing silently into co-generation.
    fm.ligand_mode = args.ligand_mode
    rec['ligand_mode'] = args.ligand_mode
    if args.ligand_mode != 'diffuse':
        import inspect
        if 'ligand_mode' not in inspect.getsource(type(fm).sample):
            raise SystemExit('--ligand-mode fixed needs 08_patch_ligand_mode.py applied; '
                             'without it the sampler ignores the flag and co-generates')

    ligand_spec = args.ligand_file or (args.smiles + '.smiles')
    rec['ligand_spec'] = ligand_spec
    batch = stage('featurize', lambda: build_batch(ligand_spec, args.length, cfg, fm))
    rec['n_tokens'] = int(batch['token_type'].shape[0])

    if args.metal_features:
        def _attach():
            # Same loader the molecule entity used, so RDKit atom order -- and therefore the
            # row order of the metal block -- matches the ligand token order. attach_to_batch
            # raises rather than broadcasting if the two counts ever disagree.
            from entity import molecule_processing
            mol = molecule_processing.mol_from_file(ligand_spec)
            feats, meta = attach_to_batch(batch, mol)
            # Pair features: metal side is certain (from the ligand graph); the protein side is
            # a CANDIDATE donor, because with enable_sequence False a designed residue is UNK
            # until inverse folding runs, so its coordinating element is not yet known.
            import numpy as _np
            from pipeline.metal_pair_features import build_metal_pair_features, METAL_PAIR_DIM
            import entity.entity_constants as _ec
            _et = feats['entity_type'].numpy() if hasattr(feats['entity_type'], 'numpy') \
                else _np.asarray(feats['entity_type'])
            _ismol = _et[..., _ec.entity_type_order['molecule']] > 0.5
            _els, _ismetal, _ent = [], [], []
            _li = 0
            _atoms = list(mol.GetAtoms())
            for _k in range(len(_ismol)):
                if _ismol[_k]:
                    _a = _atoms[_li]; _li += 1
                    _s = _a.GetSymbol().strip().upper()
                    _els.append(_s); _ismetal.append(_s in METAL_TABLE); _ent.append(1)
                else:
                    _els.append(None); _ismetal.append(False); _ent.append(0)
            _mp = build_metal_pair_features(_els, _ismetal, _ent)
            feats['metal_pair'] = torch.from_numpy(_mp)
            meta['metal_pair_dim'] = METAL_PAIR_DIM
            meta['metal_pair_nonzero'] = int((_mp != 0).sum())
            # Readout is indexed in LIGAND-atom space, not token space: row i of `lig`
            # describes ligand atom i, whereas in feats['metal_feat'] that same atom sits
            # at whatever token row the molecule entity occupies.
            lig = mol_metal_features(mol)
            meta['per_metal_atom'] = [
                {'element': a.GetSymbol(), 'ligand_atom_index': i,
                 'features': describe(lig[i])}
                for i, a in enumerate(mol.GetAtoms())
                if a.GetSymbol().strip().upper() in METAL_TABLE
            ]
            return feats, meta
        batch, metal_meta = stage('attach_metal_features', _attach)
        rec['metal_features'].update(metal_meta)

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

