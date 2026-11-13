#!/usr/bin/env python
"""Train AtomFlow. Default mode is an overfit smoke test on a handful of complexes.

The only question an overfit run answers -- and the only one worth asking first -- is
whether the loop learns at all. If the loss on one or two complexes does not fall, nothing
downstream is worth GPU time, and the failure is in the wiring rather than in the data.

  python 20_train_atomflow.py --items items.json --steps 200 --overfit 2 \
      --outdir runs/smoke --checkpoint <widened.pt> --metal-features

Writes per-step JSONL, a run manifest and a final checkpoint. Every loss weight and the
ligand mode are recorded in the manifest, so a curve can never be read without knowing
which terms produced it.
"""
import argparse, json, os, platform, sys, time
from importlib import import_module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True,
                    help='index from 22_build_items.py (new envelope or old bare list)')
    ap.add_argument('--sampling', choices=('auto', 'weighted', 'uniform'), default='auto',
                    help="how the next item is chosen each step. `weighted` draws in "
                         "proportion to sample_weight = 1/cluster_size, so a 522-member "
                         "haem family does not dominate; `uniform` cycles items in order, "
                         "which is what an overfit smoke test wants (revisiting the same "
                         "items is the point). `auto` = uniform under --overfit, else "
                         "weighted")
    ap.add_argument('--featurise', choices=('auto', 'eager', 'lazy'), default='auto',
                    help="`eager` featurises every item before the loop (the historical "
                         "behaviour; fine for a handful, hopeless for 7,000). `lazy` "
                         "featurises on first use and keeps --cache-items in memory. "
                         "`auto` = eager at or below 64 items, lazy above")
    ap.add_argument('--cache-items', type=int, default=256,
                    help='lazy mode: how many featurised items to hold (FIFO eviction)')
    ap.add_argument('--allow-nontrain-index', action='store_true',
                    help='train on an index whose provenance does not declare split=train')
    ap.add_argument('--outdir', required=True)
    ap.add_argument('--checkpoint', default=None, help='initial weights; omit to start cold')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--overfit', type=int, default=0,
                    help='train on only the first N items, revisiting them (0 = use all)')
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--accum', type=int, default=1, help='gradient accumulation steps')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--metal-features', action='store_true')
    ap.add_argument('--infra-dir', default=None)
    ap.add_argument('--ligand-mode', default='diffuse', choices=['diffuse', 'fixed'])
    ap.add_argument('--w-mse', type=float, default=1.0)
    ap.add_argument('--w-ligand', type=float, default=1.0)
    ap.add_argument('--w-violation', type=float, default=0.0,
                    help='clash term. The fixed-ligand haem run produced 13 protein-ligand '
                         'pairs closer than 2 A with this at 0.0, so hold-rigid runs need it.')
    ap.add_argument('--w-coord', type=float, default=0.0,
                    help='metal-donor coordination term: the only term that asks the protein '
                         'to grip the metal. Needs --metal-features.')
    ap.add_argument('--clip', type=float, default=1.0,
                    help='gradient-norm clip; the first smoke run used no clip and saw a median '
                         'grad norm of 924 with a maximum of 5942')
    ap.add_argument('--log-every', type=int, default=1)
    ap.add_argument('--save-every', type=int, default=0, help='0 = only at the end')
    args = ap.parse_args()

    sys.path.insert(0, args.infra_dir or os.path.dirname(os.path.abspath(__file__)))
    import torch
    from omegaconf import DictConfig
    from pipeline.training import (build_item_features, make_step_batch, step_loss,
                                  ligand_reference, coordination_reference)
    sys.path.insert(0, os.getcwd())
    from gm import FlowMatching
    from model.denoise import Denoise

    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)

    # Reuse the shipped config literal so the architecture matches the checkpoint exactly.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    gen = import_module('10_atomflow_generate') if os.path.exists(
        os.path.join(os.path.dirname(os.path.abspath(__file__)), '10_atomflow_generate.py')) else None
    if gen is None:
        raise SystemExit('10_atomflow_generate.py not found next to this script')
    cfg = gen.load_shipped_cfg('app.py')

    metal_dim = 0
    if args.metal_features:
        from pipeline.metal_features import METAL_FEAT_DIM
        metal_dim = METAL_FEAT_DIM
        cfg.model.feature_embedder.seq_dim = int(cfg.model.feature_embedder.seq_dim) + metal_dim

    # The degenerate-frame guard must be present before any metal is trained on: a bare ion
    # has fewer than two graph neighbours, and an unguarded collapsed frame yields a
    # rank-deficient zero rotation silently rather than raising.
    import inspect
    from gm.flow import utils as flow_utils
    if 'degenerate' not in inspect.getsource(flow_utils.make_mol_rigid):
        raise SystemExit('make_mol_rigid lacks the degenerate-triplet guard; run '
                         '04_patch_metal_unblock.py before training on metals')

    bi = import_module('22_build_items')
    items, index_prov = bi.load_index(args.items)
    if index_prov is None:
        print('WARNING: this index carries no provenance block (pre-provenance format). '
              'Its split is unknown to this run; rebuild it with 22_build_items.py.',
              flush=True)
    else:
        declared = index_prov.get('split')
        if declared != 'train' and not args.allow_nontrain_index:
            raise SystemExit(
                f"index {args.items} declares split={declared!r} (column "
                f"{index_prov.get('split_column')!r}); refusing to train on it. Pass "
                f"--allow-nontrain-index if that is deliberate.")
        if not index_prov.get('split_purity', True) and not args.allow_nontrain_index:
            raise SystemExit(
                f"index {args.items} is marked split_purity=false -- it mixes splits. "
                f"Refusing to train on it without --allow-nontrain-index.")
    if args.overfit:
        items = items[:args.overfit]
    if not items:
        raise SystemExit('no items to train on')

    # Redundancy bookkeeping. The item count on its own overstates how much independent
    # data a run saw: 7,176 tier C/D sites come from 692 sequence clusters, the largest
    # holding 522 of them.
    weights = [float(i.get('sample_weight') or 1.0) for i in items]
    clusters = {}
    for i in items:
        clusters[i.get('cluster')] = clusters.get(i.get('cluster'), 0) + 1
    wsum, wsq = sum(weights), sum(w * w for w in weights)
    kish = (wsum ** 2 / wsq) if wsq > 0 else 0.0
    sampling = args.sampling
    if sampling == 'auto':
        sampling = 'uniform' if args.overfit else 'weighted'
    if sampling == 'weighted' and not any(i.get('sample_weight') for i in items):
        raise SystemExit('--sampling weighted but no item carries sample_weight; rebuild '
                         'the index with 22_build_items.py')
    featurise = args.featurise
    if featurise == 'auto':
        featurise = 'eager' if len(items) <= 64 else 'lazy' 

    model = Denoise(cfg)
    fm = FlowMatching(model=model, cfg=cfg)
    if args.checkpoint:
        sd = torch.load(args.checkpoint, map_location='cpu')
        fm.load_state_dict(sd, strict=True)
    model.to(args.device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rec = {
        'n_items': len(items),
        'n_clusters': len(clusters),
        'largest_cluster': max(clusters.values()) if clusters else 0,
        'effective_sample_size_kish': round(kish, 1),
        'sample_weight_sum': round(wsum, 4),
        'redundancy_note': ('n_items counts training examples; n_clusters counts '
                            'independent MMseqs2 sequence families. Weighted sampling '
                            'draws proportional to sample_weight = 1/cluster_size, so the '
                            'Kish effective sample size is the honest denominator for any '
                            'claim about how much data this run saw.'),
        'sampling': sampling, 'sampling_requested': args.sampling,
        'featurise': featurise, 'cache_items': args.cache_items,
        'items_index': os.path.abspath(args.items),
        'index_provenance': index_prov,
        'split': (index_prov or {}).get('split'),
        'split_column': (index_prov or {}).get('split_column'),
        'items': ([i['name'] for i in items] if len(items) <= 2000 else
                  [i['name'] for i in items[:2000]] + ['... truncated, see items_index']),
        'steps': args.steps, 'lr': args.lr, 'accum': args.accum, 'seed': args.seed,
        'overfit': args.overfit, 'ligand_mode': args.ligand_mode,
        'metal_features': bool(args.metal_features), 'metal_block_dim': metal_dim,
        'weights': {'mse': args.w_mse, 'ligand': args.w_ligand,
                    'violation': args.w_violation, 'coord': args.w_coord}, 'clip': args.clip,
        'objective': ('endpoint flow-matching regression (L_CFM) + ligand internal-geometry '
                      'fidelity; NOT the paper\'s L_CFM-FAPE -- partitioned FAPE and the '
                      'distogram auxiliary are not enabled in this run'),
        'checkpoint_in': args.checkpoint, 'device': args.device,
        'slurm_job_id': os.environ.get('SLURM_JOB_ID'), 'host': platform.node(),
        'torch': torch.__version__, 'n_parameters': sum(p.numel() for p in model.parameters()),
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
    }

    # Batches are built once per item and reused; featurisation is deterministic and the
    # only per-step randomness that matters is the timestep, which is resampled below.
    from collections import OrderedDict
    cache, refs, coords = OrderedDict(), {}, {}
    rec['per_item'] = {}

    def get_features(it):
        """Featurised item, from cache or computed now. FIFO-evicted in lazy mode."""
        nm = it['name']
        if nm in cache:
            cache.move_to_end(nm)
            return cache[nm], refs[nm], coords[nm]
        feats, meta = build_item_features(it, cfg, metal_features=args.metal_features)
        ref = ligand_reference(it, feats) if args.w_ligand > 0 else None
        crd = None
        if args.w_coord > 0:
            from entity import molecule_processing as _mp
            crd = coordination_reference(it, feats, _mp.mol_from_file(it['ligand']))
            if crd is None:
                print(f'  {nm}: no metal or no protein donor -- coordination term '
                      f'inactive for this item', flush=True)
        cache[nm] = feats
        refs[nm] = ref
        coords[nm] = crd
        if nm not in rec['per_item']:
            rec['per_item'][nm] = {
                **meta,
                'sample_weight': it.get('sample_weight'), 'cluster': it.get('cluster'),
                'cluster_size': it.get('cluster_size'),
                'n_tokens_manifest': it.get('n_tokens'),
                'coordination': ({k: v for k, v in crd.items()
                                  if k not in ('metal_rows', 'donor_rows', 'target')}
                                 if crd else None),
                'ligand': ({k: v for k, v in ref.items()
                            if k not in ('token_rows', 'gt_pos', 'bond_idx', 'bond_len',
                                         'rings')} if ref else None),
            }
            print(f"featurised {nm}: {meta}", flush=True)
        if featurise == 'lazy' and args.cache_items and len(cache) > args.cache_items:
            old, _ = cache.popitem(last=False)
            refs.pop(old, None)
        return feats, refs[nm], coords[nm]

    if featurise == 'eager':
        for it in items:
            get_features(it)
    else:
        print(f'lazy featurisation: {len(items)} items, cache {args.cache_items}', flush=True)
    with open(os.path.join(args.outdir, 'manifest.json'), 'w') as fh:
        json.dump(rec, fh, indent=2)

    logf = open(os.path.join(args.outdir, 'train_log.jsonl'), 'w')
    g = torch.Generator().manual_seed(args.seed)
    from pipeline.training import logit_normal_t, make_step_batch
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    wt = torch.tensor(weights, dtype=torch.double) if sampling == 'weighted' else None
    for step in range(args.steps):
        if sampling == 'weighted':
            it = items[int(torch.multinomial(wt, 1, replacement=True, generator=g)[0])]
        else:
            it = items[step % len(items)]
        feats, item_ref, item_coord = get_features(it)
        tval = float(logit_normal_t(1, 'cpu', g)[0])
        nb = make_step_batch(feats, fm, tval, ligand_mode=args.ligand_mode)
        nb = {k: (v.to(args.device) if hasattr(v, 'to') else v) for k, v in nb.items()}
        out = model(nb)
        loss, parts = step_loss(nb, out, fidelity=item_ref, w_mse=args.w_mse,
                                w_ligand=args.w_ligand, w_violation=args.w_violation,
                                coord=item_coord, w_coord=args.w_coord, fm=fm)
        (loss / args.accum).backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
        if (step + 1) % args.accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == args.steps - 1:
            row = {'step': step, 'item': it['name'], 'cluster': it.get('cluster'),
                   't': round(tval, 4),
                   'grad_norm': gnorm, 'seconds': round(time.time() - t0, 1), **parts}
            logf.write(json.dumps(row) + '\n'); logf.flush()
            print(json.dumps(row), flush=True)
        if args.save_every and (step + 1) % args.save_every == 0:
            torch.save(fm.state_dict(), os.path.join(args.outdir, f'ckpt_{step+1:06d}.pt'))

    torch.save(fm.state_dict(), os.path.join(args.outdir, 'ckpt_final.pt'))
    rec['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    rec['wall_seconds'] = round(time.time() - t0, 1)
    with open(os.path.join(args.outdir, 'manifest.json'), 'w') as fh:
        json.dump(rec, fh, indent=2)
    logf.close()
    print('TRAIN_COMPLETE', args.outdir)


if __name__ == '__main__':
    main()



