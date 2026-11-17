#!/usr/bin/env python3
"""Stage 1: tmQM ligand-only warm-up of the NEW organometallic input columns only.

Goal: let the feature embedder learn organometallic 3D chemistry from 108k isolated
transition-metal complexes, WITHOUT touching any weight the protein pre-training produced.

Why this needs its own script rather than a flag on train_organometallic.py:

  1. `OrganometallicComplexDataset.__getitem__` hard-requires `rec["protein_pdb"]` and always
     builds a two-entity complex. tmQM has no protein at all. `TmqmLigandDataset` below builds
     the molecule entity alone -- verified to work end to end (extra_feat (N,100),
     pair_feat (N,N,9)) by pg/probe_tmqm_ligand_only.py.

  2. The surgery does NOT add modules, it WIDENS existing weight matrices
     (weight_surgery.upgrade_state_dict_for_organometallics):
        linear_seq_{s,z_i,z_j}.weight : extra_feat 80 -> 100, the 20 new columns SPLICED
                                        IN THE MIDDLE, immediately before the trailing
                                        [entity_type(2), fixed_mask(1)]
        linear_pair_z.weight          : pair_feat 5 -> 9, the 4 new columns APPENDED
     So "train only the new projections" cannot be expressed as requires_grad on a module:
     freezing the Linear freezes the new columns too, and leaving it unfrozen trains the 80
     protein-learned columns alongside the 20 new ones -- exactly the corruption Stage 1
     exists to prevent. `--freeze_pair_stack` in train_organometallic.py is module-level and
     does not do this either. The fix is COLUMN-SLICE GRADIENT MASKING: everything frozen,
     except a mask-multiplied gradient on those four weights.

Because the new columns are zero-initialised, a Stage 1 model is exactly upstream AtomFlow
plus a learned organometallic correction, and day-0 parity stays checkable at any time by
zeroing those columns again.

Usage:
    python train_tmqm_stage1.py \
        --atomflow-root .../AtomFlow \
        --train-index  .../tmqm_full/tmqm_train.json \
        --val-index    .../tmqm_full/tmqm_val.json \
        --data-dir     .../tmqm_full \
        --init-ckpt    .../checkpoint/atomflow.pt \
        --out-dir      .../runs/stage1_tmqm
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

# RDKit's C++ logger emits a DEPRECATION line per GetValence call, i.e. per atom per
# molecule. Measured on a short run: 65,006 of 65,081 log lines were that one warning,
# 5.4 MB of noise that buried Lightning's own progress output entirely.
from rdkit import RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")


# --------------------------------------------------------------- new-column geometry
def new_column_slice(key: str, old_in: int, new_in: int, tail_dim: int,
                     desc_dim: int, token_type_num: int) -> tuple[int, int]:
    """Which input columns of `key` did the surgery ADD?

    Mirrors upgrade_state_dict_for_organometallics exactly. Getting this wrong is silent:
    masking the wrong columns would either train nothing or train the protein weights.
    """
    delta = new_in - old_in
    if "linear_pair_z.weight" in key:
        return old_in, new_in                       # appended at the end
    if any(n in key for n in ("linear_seq_z_i.weight", "linear_seq_z_j.weight",
                              "linear_seq_s.weight")):
        if delta == desc_dim:                       # the standard 80 -> 100 case
            prefix_end = old_in - tail_dim
            return prefix_end, new_in - tail_dim
        if delta == token_type_num + desc_dim:      # enable_sequence also flipped on
            t_dim = 64
            base_start = t_dim + token_type_num
            return base_start + (old_in - 64 - tail_dim), new_in - tail_dim
        raise ValueError(f"unhandled seq delta={delta} for {key}")
    raise ValueError(f"unexpected expanded key {key}")


def apply_stage1_freeze(module, changes, ec, oc, verbose=True):
    """Freeze everything; re-enable ONLY the new input columns, via gradient masks."""
    tail_dim = ec.entity_type_num + 1
    for p in module.parameters():
        p.requires_grad = False

    named = dict(module.named_parameters())
    trainable = {}
    for key, (old_shape, new_shape) in changes.items():
        # `changes` keys index the flow-matching submodule's state_dict; find the parameter
        # whose name ends with that key so the hook lands on the real tensor.
        cands = [n for n in named if n == key or n.endswith("." + key)]
        if len(cands) != 1:
            raise RuntimeError(f"cannot resolve {key!r} to one parameter; got {cands}")
        name = cands[0]
        p = named[name]
        start, stop = new_column_slice(key, old_shape[1], new_shape[1], tail_dim,
                                       oc.ORGANOMETALLIC_DESC_DIM, ec.token_type_num)
        if p.shape[1] != new_shape[1]:
            raise RuntimeError(f"{name}: live shape {tuple(p.shape)} != surgery {new_shape}")

        mask = torch.zeros(p.shape[1])
        mask[start:stop] = 1.0
        p.requires_grad = True
        p.register_hook(lambda g, m=mask: g * m.to(g.device, g.dtype))
        trainable[name] = (start, stop)
        if verbose:
            print(f"  trainable columns {start:4d}:{stop:4d} of {p.shape[1]:4d}  {name}",
                  flush=True)

    n_tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in module.parameters())
    eff = sum((stop - start) * named[n].shape[0] for n, (start, stop) in trainable.items())
    if verbose:
        print(f"  tensors with requires_grad: {len(trainable)}; "
              f"params in them {n_tr:,} / {n_all:,}; "
              f"EFFECTIVE trainable (masked columns only) {eff:,} "
              f"({100*eff/n_all:.3f}% of the model)", flush=True)
    return trainable


def verify_only_new_columns_moved(module, before, trainable, atol=0.0):
    """After some steps: every frozen tensor bit-identical, and in the four expanded
    tensors every column OUTSIDE the new slice bit-identical. Catches a mask that silently
    did not apply -- the failure mode that would quietly corrupt the protein weights."""
    named = dict(module.named_parameters())
    bad = []
    for name, old in before.items():
        new = named[name].detach().cpu()
        if name not in trainable:
            if not torch.equal(new, old):
                d = (new - old).abs().max().item() if new.numel() else 0.0
                bad.append(f"FROZEN TENSOR CHANGED: {name} (max |d| {d:.3e})")
            continue
        start, stop = trainable[name]
        keep = torch.ones(new.shape[1], dtype=torch.bool)
        keep[start:stop] = False
        if not torch.equal(new[:, keep], old[:, keep]):
            d = (new[:, keep] - old[:, keep]).abs().max().item()
            bad.append(f"OLD COLUMNS CHANGED: {name} outside [{start}:{stop}], max |d| {d:.3e}")
        moved = (new[:, start:stop] - old[:, start:stop]).abs().max().item()
        print(f"  {name}: new columns moved by max {moved:.3e}", flush=True)
        if moved == 0.0:
            bad.append(f"NEW COLUMNS DID NOT MOVE: {name} -- no gradient reached them")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--train-index", required=True)
    ap.add_argument("--val-index", default=None)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-steps", type=int, default=20000)
    ap.add_argument("--val-every", type=int, default=250,
                    help="run validation every N OPTIMIZER steps. Training loss here is a "
                         "single-batch value at batch size 1, so it is dominated by which "
                         "molecule landed on that step; the fixed val subset is the only "
                         "signal that can show whether the new columns are learning.")
    ap.add_argument("--val-items", type=int, default=200,
                    help="val batches per check; a fixed subset keeps checks comparable")
    ap.add_argument("--ckpt-every", type=int, default=250,
                    help="save every N optimizer steps; see the note by the Trainer")
    ap.add_argument("--accum", type=int, default=8,
                    help="gradient accumulation. Batch size is pinned to 1 by the tile bug "
                         "noted above, so this is the only way to get an effective batch.")
    ap.add_argument("--limit-train", type=int, default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="a handful of steps, then verify the freeze held, then stop")
    args = ap.parse_args()

    root = Path(args.atomflow_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "atomflow"))

    import pytorch_lightning as pl
    from torch.utils.data import Dataset, DataLoader

    from train_organometallic import (build_base_config, collate_organometallic_batch,
                                      OrganometallicAtomFlowModule)
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    from entity import entity_constants as ec
    from entity import organometallic_constants as oc

    cfg = build_base_config()

    class TmqmLigandDataset(Dataset):
        """One tmQM complex -> features, with NO protein entity.

        `auto_perceive_prot_metal_coord` is pointless with no protein, so it is off: it would
        only scan for protein donors that cannot exist here.
        """

        def __init__(self, index_path: str, data_dir: str, mode: str, limit=None):
            self.records = json.loads(Path(index_path).read_text())
            if limit:
                self.records = self.records[:limit]
            self.data_dir = data_dir
            self.mode = mode
            self.dp = AllAtomDataPipeline()
            self.fp = AllAtomFeaturePipeline(config=cfg.get("data"))

        def __len__(self):
            return len(self.records)

        def __getitem__(self, i):
            rec = self.records[i]
            current = {
                "entities": [{"type": "molecule", "path": [rec["ligand_path"]]}],
                "is_distillation": False,
                "resolution": 1.5,
            }
            efl = self.dp.process_data(name=rec["name"], current_data=current,
                                       data_dir=self.data_dir, mode=self.mode)
            if efl is None:
                raise RuntimeError(f"failed to load {rec['name']}")
            cx = make_complex_feature(entity_feat_list=efl,
                                      auto_perceive_prot_metal_coord=False)
            return self.fp.process_features(cx, self.mode)

    train_ds = TmqmLigandDataset(args.train_index, args.data_dir, "train", args.limit_train)
    print(f"train complexes: {len(train_ds)}", flush=True)

    module = OrganometallicAtomFlowModule(cfg=cfg, lr=args.lr)
    module.load_pretrained_organic_checkpoint(args.init_ckpt)

    # Recover the surgery's change log so the new-column ranges come from the surgery itself
    # rather than from hard-coded indices that could drift from the code.
    from model.weight_surgery import upgrade_state_dict_for_organometallics
    raw = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    _, changes = upgrade_state_dict_for_organometallics(raw, module.fm)
    print(f"surgery expanded {len(changes)} tensors:", flush=True)

    trainable = apply_stage1_freeze(module, changes, ec, oc)
    before = {n: p.detach().cpu().clone() for n, p in module.named_parameters()}

    steps = 8 if args.smoke else args.max_steps
    # NOTE batch size: FeatureEmbedder.forward tiles the time embedding with
    #   torch.tile(t_emb, (1,) + seq_idx.shape[1:] + (1,))
    # a 3-element spec against a 2-D t_emb, which torch reads as (1, B, D) and expands to
    # (1, B*N, D). That matches extra_feat (B, N, D) only when B == 1; at B == 2 it raises
    # "Expected size 1 but got size 2". Until that is resolved, batch size 1 is the only
    # safe setting here and grad accumulation is the way to get an effective batch.
    bs = args.batch_size
    loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                        num_workers=0 if args.smoke else args.num_workers,
                        collate_fn=collate_organometallic_batch, drop_last=True)

    val_loader = None
    if args.val_index and not args.smoke:
        val_ds = TmqmLigandDataset(args.val_index, args.data_dir, "eval")
        print(f"val complexes: {len(val_ds)}", flush=True)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                num_workers=args.num_workers,
                                collate_fn=collate_organometallic_batch)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Step-based checkpointing. One epoch over 102k complexes at batch size 1 never ends
    # inside any realistic wall-clock budget, so epoch-end checkpointing would save
    # nothing: a run cut short by its time limit would lose everything.
    callbacks = []
    if not args.smoke:
        from pytorch_lightning.callbacks import ModelCheckpoint
        callbacks.append(ModelCheckpoint(
            dirpath=str(out), filename="stage1-{step:06d}",
            every_n_train_steps=args.ckpt_every, save_top_k=-1, save_last=True))

    trainer = pl.Trainer(
        callbacks=callbacks,
        default_root_dir=str(out),
        max_steps=steps,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="32-true",
        log_every_n_steps=1 if args.smoke else 50,
        accumulate_grad_batches=1 if args.smoke else args.accum,
        gradient_clip_val=1.0,
        enable_checkpointing=not args.smoke,
        # Validation MUST be step-based here. Lightning validates at epoch end by default,
        # and one epoch over 102,557 complexes at batch size 1 never completes in any
        # realistic budget -- so an epoch-end schedule means a 12 h run finishes having
        # produced no validation signal at all, and nothing to say whether Stage 1 worked.
        # An int val_check_interval counts TRAINING BATCHES, not optimizer steps.
        val_check_interval=None if args.smoke else args.val_every * args.accum,
        limit_val_batches=0 if args.smoke else args.val_items,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, loader, val_loader)

    print("\n=== freeze verification ===", flush=True)
    bad = verify_only_new_columns_moved(module, before, trainable)
    if bad:
        print("FAILED:", flush=True)
        for b in bad:
            print("  " + b, flush=True)
        return 1
    print("PASS: only the new organometallic columns changed; every protein-learned "
          "weight is bit-identical.", flush=True)

    if not args.smoke:
        ckpt = out / "atomflow_stage1_tmqm.pt"
        torch.save(module.fm.state_dict(), ckpt)
        print(f"wrote {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
