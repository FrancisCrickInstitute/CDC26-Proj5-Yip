#!/usr/bin/env python3
"""Stage 2: full pocket + ligand co-diffusion, optionally co-mixed with tmQM.

Stage 2 fine-tunes EVERYTHING (no frozen stacks) on protein-organometallic complexes --
except that this package has none outside Tier A, which is the test set. So the honest
pool is tiers B/C/D: coordination complexes, Fe-S clusters and metal carbonyls/cyanides,
with ZERO organyl metal-carbon bonds (measured on the CCD bond graph: Tier A 944 organyl
M-C, Tier B 0 with its 1,643 M-C all CO/CN/carbide, C and D 0). Tier A is therefore a
zero-shot transfer result over 19-25 clusters, never a fine-tuned one.

WHY THE CO-MIX EXISTS. Stage 1 taught the 20 new extra_feat columns and 4 new pair_feat
channels organometallic chemistry from tmQM. Stage 2's data contains none of that
chemistry, and Stage 2 unfreezes those columns. Training them on data where the signal is
absent lets them drift back toward the zero they were initialised at -- silently undoing
Stage 1 while every loss curve looks healthy. Mixing a fraction of ligand-only tmQM back
in keeps a gradient on that chemistry. `--tmqm-frac 0` disables it and trains on B/C/D
alone, which is the thing to compare against.

The mix is a deterministic schedule, not a per-draw coin flip: every Stage 2 record appears
exactly once per epoch and tmQM records are added to hit the requested fraction, so the
proportion is exact and reproducible across workers and restarts.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import RDLogger

# RDKit 2026.09 emits a GetValence deprecation warning through its C++ logger on every call
# from the upstream featurisation, which PYTHONWARNINGS does not reach; it filled the
# stage2_fix log to 100+ MB. Only the warning channel is muted: RDKit errors still print.
# Module level so forked DataLoader workers inherit it.
RDLogger.DisableLog("rdApp.warning")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--stage2-dir", required=True,
                    help="output of stage2_build_index.py (holds stage2_{train,val}.json)")
    ap.add_argument("--tmqm-dir", default=None,
                    help="output of tmqm_export.py; required unless --tmqm-frac 0")
    ap.add_argument("--tmqm-frac", type=float, default=0.2,
                    help="fraction of TRAIN samples drawn from tmQM (0 disables the mix)")
    ap.add_argument("--init-ckpt", required=True,
                    help="Stage 1 export (atomflow_stage1_tmqm.pt) or the raw atomflow.pt; "
                         "which one it is, is detected from the tensor shapes")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--num-workers", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=8000)
    ap.add_argument("--ckpt-every", type=int, default=250)
    ap.add_argument("--freeze-pair-stack", action="store_true")
    ap.add_argument("--violation-weight", type=float, default=None,
                    help="override cfg.gm.loss.violation.weight (shipped 0.05). The measured "
                         "flip weight -- where the summed loss stops preferring the collapsed "
                         "model -- is w* ~ 0.52, about 10x the shipped value.")
    ap.add_argument("--coord-weight", type=float, default=None,
                    help="override cfg.gm.loss.coord_weight (shipped 1.5)")
    ap.add_argument("--hint-dropout", type=float, default=0.0,
                    help="probability of zeroing pair_feat's PROT_METAL_HINT channel per TRAIN "
                         "sample. During training that channel is filled from ground-truth "
                         "coordinates and is also the mask coord_restraint is computed over; at "
                         "generation nothing fills it unless hints are passed. 92.3%% of Stage 2 "
                         "train sites have contacts, so the model almost always sees it and "
                         "almost never will at inference. Zeroing it for a fraction of samples "
                         "makes the model work in both regimes.")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume-ckpt", default=None,
                    help="Lightning checkpoint to resume from (restores weights, optimizer, "
                         "global step and epoch). --init-ckpt is still loaded first but is "
                         "overwritten by the resumed state.")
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

    cfg = build_base_config()
    if args.violation_weight is not None or args.coord_weight is not None:
        from omegaconf import open_dict
        with open_dict(cfg):
            if args.violation_weight is not None:
                cfg.gm.loss.violation.weight = args.violation_weight
            if args.coord_weight is not None:
                cfg.gm.loss.coord_weight = args.coord_weight
    print(f"loss weights: fape {cfg.gm.loss.fape.weight}, distogram "
          f"{cfg.gm.loss.distogram.weight}, smoothlddt {cfg.gm.loss.smoothlddt.weight}, "
          f"violation {cfg.gm.loss.violation.weight}, coord {cfg.gm.loss.coord_weight}; "
          f"hint_dropout {args.hint_dropout}", flush=True)

    class MixedDataset(Dataset):
        """Stage 2 protein+ligand records, optionally interleaved with ligand-only tmQM.

        A record with `protein_pdb` builds a two-entity complex; one without builds the
        molecule alone. `auto_perceive_prot_metal_coord` is on only when a protein exists,
        since with no protein there are no donors to perceive.

        BAD RECORDS ARE SKIPPED, NOT FATAL. A few records parse at build time but produce a
        zero-length entity at load time, which surfaces deep inside the pipeline as
        `IndexError: index 0 is out of bounds` in process_data. The shipped
        OrganometallicComplexDataset raises RuntimeError in that situation, which is exactly
        how an overnight run dies at hour three on one unreadable file. Here a failure logs
        the record and substitutes the next usable one, so the batch stays full and the run
        survives. Every skip is appended to `skipped_records.tsv` in the output directory --
        worker processes each hold their own counters, so the file is the only honest
        aggregate, and it is summarised at the end of the run.
        """

        def __init__(self, plan, mode: str, skip_log: Path, max_retries: int = 25,
                     hint_dropout: float = 0.0):
            self.plan = plan            # list of (data_dir, record)
            self.mode = mode
            self.skip_log = skip_log
            self.max_retries = max_retries
            # only ever applied in train mode: validation must stay comparable to earlier runs
            self.hint_dropout = hint_dropout if mode == "train" else 0.0
            self.dp = AllAtomDataPipeline()
            self.fp = AllAtomFeaturePipeline(config=cfg.get("data"))

        def __len__(self):
            return len(self.plan)

        def _load(self, i):
            data_dir, rec = self.plan[i]
            has_prot = bool(rec.get("protein_pdb"))
            entities = []
            if has_prot:
                entities.append({"type": "protein", "path": [rec["protein_pdb"]],
                                 "chain_id": rec.get("chain_id")})
            entities.append({"type": "molecule", "path": [rec["ligand_path"]]})
            current = {"entities": entities, "is_distillation": False,
                       "resolution": float(rec.get("resolution", 1.5))}
            efl = self.dp.process_data(name=rec["name"], current_data=current,
                                       data_dir=data_dir, mode=self.mode)
            if efl is None:
                raise RuntimeError("process_data returned None")
            cx = make_complex_feature(entity_feat_list=efl,
                                      auto_perceive_prot_metal_coord=has_prot)
            feats = self.fp.process_features(cx, self.mode)
            if self.hint_dropout > 0 and np.random.random() < self.hint_dropout:
                # Zero the ground-truth coordination hint. This blanks BOTH the input channel
                # and the mask coord_restraint is computed over, so the sample trains exactly
                # as inference runs: no oracle, and no coordination supervision.
                from entity import organometallic_constants as _oc
                pf = feats.get("pair_feat")
                if pf is not None and pf.shape[-1] > _oc.BOND_CH_PROT_METAL_HINT:
                    pf[..., _oc.BOND_CH_PROT_METAL_HINT] = 0
            return feats

        def _note_skip(self, rec, kind, detail):
            try:
                with self.skip_log.open("a") as fh:   # append is atomic enough for short lines
                    fh.write(f"{self.mode}\t{rec['name']}\t{kind}\t{detail}\n")
            except Exception:                         # never let logging break training
                pass

        def __getitem__(self, i):
            for attempt in range(self.max_retries):
                j = (i + attempt) % len(self.plan)
                try:
                    return self._load(j)
                except Exception as e:                # noqa: BLE001
                    self._note_skip(self.plan[j][1], type(e).__name__,
                                    str(e).replace("\t", " ")[:160])
            raise RuntimeError(
                f"{self.max_retries} consecutive records failed to load starting at {i}; "
                "that is not a few bad files, something is wrong with the dataset")

    def build_plan(s2_path, s2_dir, tmqm_path, tmqm_dir, frac, seed=2026):
        s2 = json.loads(Path(s2_path).read_text())
        plan = [(s2_dir, r) for r in s2]
        n_tm = 0
        if frac > 0:
            if not tmqm_path:
                raise SystemExit("--tmqm-frac > 0 requires --tmqm-dir")
            tm = json.loads(Path(tmqm_path).read_text())
            # n_tm / (n_s2 + n_tm) == frac
            n_tm = int(round(len(s2) * frac / (1.0 - frac)))
            rng = np.random.default_rng(seed)
            pick = rng.choice(len(tm), min(n_tm, len(tm)), replace=False)
            plan += [(tmqm_dir, tm[int(i)]) for i in pick]
            n_tm = len(pick)
        rng = np.random.default_rng(seed + 1)
        order = rng.permutation(len(plan))
        plan = [plan[int(i)] for i in order]
        actual = n_tm / len(plan) if plan else 0.0
        print(f"  plan: {len(plan)} samples = {len(s2)} stage2 + {n_tm} tmQM "
              f"(tmQM fraction {actual:.3f}, requested {frac})", flush=True)
        return plan

    s2d, tmd = args.stage2_dir, args.tmqm_dir
    print("train set:", flush=True)
    train_plan = build_plan(Path(s2d) / "stage2_train.json", s2d,
                            Path(tmd) / "tmqm_train.json" if tmd else None, tmd,
                            args.tmqm_frac)
    if args.smoke:
        train_plan = train_plan[:16]

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    skip_log = out / "skipped_records.tsv"
    if skip_log.exists():
        skip_log.unlink()                 # counts must describe THIS run, not accumulate
    train_ds = MixedDataset(train_plan, "train", skip_log, hint_dropout=args.hint_dropout)

    # Validation stays PURE stage 2: the question Stage 2 must answer is how well it does
    # on protein-ligand complexes, and mixing ligand-only items into val would blur that.
    print("val set (pure stage 2):", flush=True)
    val_plan = build_plan(Path(s2d) / "stage2_val.json", s2d, None, None, 0.0)
    val_ds = MixedDataset(val_plan, "eval", skip_log)

    module = OrganometallicAtomFlowModule(cfg=cfg, lr=args.lr,
                                          freeze_pair_stack=args.freeze_pair_stack)

    # The Stage 1 export is already organometallic-shaped, so it loads directly; the raw
    # upstream checkpoint still needs the widening surgery. Decide from the shapes rather
    # than from the filename.
    sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    tgt = module.fm.state_dict()
    key = next(k for k in tgt if k.endswith("linear_pair_z.weight"))
    if key in sd and sd[key].shape == tgt[key].shape:
        module.fm.load_state_dict(sd, strict=True)
        print(f"loaded ALREADY-UPGRADED checkpoint {args.init_ckpt}", flush=True)
    else:
        module.load_pretrained_organic_checkpoint(args.init_ckpt)

    n_tr = sum(p.numel() for p in module.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in module.parameters())
    print(f"trainable {n_tr:,} / {n_all:,} params "
          f"(freeze_pair_stack={args.freeze_pair_stack})", flush=True)

    callbacks = []
    if not args.smoke:
        from pytorch_lightning.callbacks import ModelCheckpoint
        callbacks.append(ModelCheckpoint(
            dirpath=str(out), filename="stage2-{step:06d}",
            every_n_train_steps=args.ckpt_every, save_top_k=-1, save_last=True))

    # batch size is pinned to 1: FeatureEmbedder tiles the time embedding in a way that
    # only broadcasts at B=1 (see train_tmqm_stage1.py). Effective batch comes from --accum.
    loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                        num_workers=0 if args.smoke else args.num_workers,
                        collate_fn=collate_organometallic_batch, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=0 if args.smoke else args.num_workers,
                            collate_fn=collate_organometallic_batch)

    trainer = pl.Trainer(
        callbacks=callbacks,
        default_root_dir=str(out),
        max_steps=8 if args.smoke else args.max_steps,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        precision="32-true",
        log_every_n_steps=1 if args.smoke else 50,
        accumulate_grad_batches=1 if args.smoke else args.accum,
        gradient_clip_val=1.0,
        enable_checkpointing=not args.smoke,
        limit_val_batches=0 if args.smoke else 0.25,
        val_check_interval=1.0 if args.smoke else 0.25,
        num_sanity_val_steps=0,
    )
    trainer.fit(module, loader, val_loader, ckpt_path=args.resume_ckpt)

    # Skipped-record report. Worker processes keep their own counters, so the on-disk log
    # is the only aggregate that is actually true.
    print("\n=== skipped records ===", flush=True)
    if not skip_log.exists():
        print("  none: every record loaded", flush=True)
    else:
        from collections import Counter
        rows = [l.rstrip("\n").split("\t") for l in skip_log.read_text().splitlines() if l]
        names = {r[1] for r in rows if len(r) > 1}
        kinds = Counter(r[2] for r in rows if len(r) > 2)
        print(f"  {len(rows)} skip events over {len(names)} distinct records", flush=True)
        print(f"  by error: {dict(kinds)}", flush=True)
        print(f"  first 10: {sorted(names)[:10]}", flush=True)
        print(f"  full list: {skip_log}", flush=True)
        total = len(train_plan) + len(val_plan)
        print(f"  distinct bad records are {100.0 * len(names) / max(total, 1):.2f}% "
              f"of the {total} planned samples", flush=True)

    if not args.smoke:
        ckpt = out / "atomflow_stage2.pt"
        torch.save(module.fm.state_dict(), ckpt)
        print(f"wrote {ckpt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
