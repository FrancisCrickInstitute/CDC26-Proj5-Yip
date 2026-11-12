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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--items', required=True, help='JSON list of {name, protein, ligand}')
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
    ap.add_argument('--w-violation', type=float, default=0.0)
    ap.add_argument('--clip', type=float, default=1.0,
                    help='gradient-norm clip; the first smoke run used no clip and saw a median '
                         'grad norm of 924 with a maximum of 5942')
    ap.add_argument('--log-every', type=int, default=1)
    ap.add_argument('--save-every', type=int, default=0, help='0 = only at the end')
    args = ap.parse_args()

    sys.path.insert(0, args.infra_dir or os.path.dirname(os.path.abspath(__file__)))
    import torch
    from omegaconf import DictConfig
    from pipeline.training import build_item_features, make_step_batch, step_loss, ligand_reference
    sys.path.insert(0, os.getcwd())
    from gm import FlowMatching
    from model.denoise import Denoise

    os.makedirs(args.outdir, exist_ok=True)
    torch.manual_seed(args.seed)

    # Reuse the shipped config literal so the architecture matches the checkpoint exactly.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from importlib import import_module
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

    items = json.load(open(args.items))
    if args.overfit:
        items = items[:args.overfit]
    if not items:
        raise SystemExit('no items to train on')

    model = Denoise(cfg)
    fm = FlowMatching(model=model, cfg=cfg)
    if args.checkpoint:
        sd = torch.load(args.checkpoint, map_location='cpu')
        fm.load_state_dict(sd, strict=True)
    model.to(args.device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rec = {
        'items': [i['name'] for i in items], 'n_items': len(items),
        'steps': args.steps, 'lr': args.lr, 'accum': args.accum, 'seed': args.seed,
        'overfit': args.overfit, 'ligand_mode': args.ligand_mode,
        'metal_features': bool(args.metal_features), 'metal_block_dim': metal_dim,
        'weights': {'mse': args.w_mse, 'ligand': args.w_ligand,
                    'violation': args.w_violation}, 'clip': args.clip,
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
    cache, refs = {}, {}
    for it in items:
        feats, meta = build_item_features(it, cfg, metal_features=args.metal_features)
        cache[it['name']] = feats
        refs[it['name']] = ligand_reference(it, feats) if args.w_ligand > 0 else None
        rec.setdefault('per_item', {})[it['name']] = {
            **meta,
            'ligand': ({k: v for k, v in refs[it['name']].items()
                        if k not in ('token_rows', 'gt_pos', 'bond_idx', 'bond_len', 'rings')}
                       if refs[it['name']] else None),
        }
        print(f"featurised {it['name']}: {meta}", flush=True)
    with open(os.path.join(args.outdir, 'manifest.json'), 'w') as fh:
        json.dump(rec, fh, indent=2)

    logf = open(os.path.join(args.outdir, 'train_log.jsonl'), 'w')
    g = torch.Generator().manual_seed(args.seed)
    from pipeline.training import logit_normal_t, make_step_batch
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    for step in range(args.steps):
        it = items[step % len(items)]
        feats = cache[it['name']]
        tval = float(logit_normal_t(1, 'cpu', g)[0])
        nb = make_step_batch(feats, fm, tval, ligand_mode=args.ligand_mode)
        nb = {k: (v.to(args.device) if hasattr(v, 'to') else v) for k, v in nb.items()}
        out = model(nb)
        loss, parts = step_loss(nb, out, fidelity=refs[it['name']], w_mse=args.w_mse,
                                w_ligand=args.w_ligand, w_violation=args.w_violation, fm=fm)
        (loss / args.accum).backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip))
        if (step + 1) % args.accum == 0:
            opt.step()
            opt.zero_grad(set_to_none=True)
        if step % args.log_every == 0 or step == args.steps - 1:
            row = {'step': step, 'item': it['name'], 't': round(tval, 4),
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


