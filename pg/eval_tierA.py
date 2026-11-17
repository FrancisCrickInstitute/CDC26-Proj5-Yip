#!/usr/bin/env python3
"""Tier A zero-shot evaluation: paired denoising-loss comparison across checkpoints.

What it measures
----------------
For every Tier A site and every checkpoint, it computes the same organometallic-aware
flow-matching losses that training logs as val/* (fape, coord_fape, coord_restraint,
distogram, smoothlddt, violation, loss), using the same config (`build_base_config`), the
same data path and the same `calculate_training_loss`.

Unlike the in-training validation it is designed for comparison between models:
  * FIXED NOISE LEVELS. t on a grid (default 0.1 0.3 0.5 0.7 0.9) instead of t ~ U(0.02, 1),
    so a model is never favoured by drawing easier t values.
  * FIXED NOISE. The RNG is reseeded per (site, t, draw), so every checkpoint denoises
    exactly the same noisy input. Differences between models are therefore paired.
  * NO SELF-CONDITIONING. Training applies it on a coin flip; here it is off for all models.
  * ALL SITES. In-training validation used limit_val_batches=0.25.
  * model.eval(), no grad.

This is a denoising-loss (teacher-forced) evaluation, NOT a generative one: it does not sample
complete trajectories or score designed structures. It answers "does fine-tuning make the
model a better denoiser on unseen organometallic chemistry?" A sampling-based eval (ligand
RMSD and coordination geometry of generated complexes) is a separate, later step.

Checkpoint formats accepted (detected by content, not filename):
  * raw upstream AtomFlow state dict  -> organometallic weight surgery (new columns = 0)
  * an exported `module.fm.state_dict()` (.pt), e.g. the Stage 1 selected checkpoint
  * a Lightning .ckpt                  -> `fm.*` keys of its state_dict
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

METRICS = ["loss", "fape", "coord_fape", "coord_restraint", "distogram", "smoothlddt",
           "violation"]


def parse_model(spec: str) -> tuple[str, Path]:
    label, _, path = spec.partition("=")
    if not path:
        raise SystemExit(f"--model must be LABEL=PATH, got {spec!r}")
    return label, Path(path)


def to_device(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: to_device(v, dev) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_device(v, dev) for v in x)
    return x


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_weights(module, path: Path) -> str:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tgt = module.fm.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj:          # Lightning checkpoint
        sd = {k[len("fm."):]: v for k, v in obj["state_dict"].items() if k.startswith("fm.")}
        module.fm.load_state_dict(sd, strict=True)
        return f"lightning ckpt (global_step={obj.get('global_step')})"
    key = next(k for k in tgt if k.endswith("linear_pair_z.weight"))
    if key in obj and obj[key].shape == tgt[key].shape:
        module.fm.load_state_dict(obj, strict=True)
        return "organometallic-shaped state dict"
    module.load_pretrained_organic_checkpoint(str(path))
    return "raw upstream checkpoint via weight surgery (new columns zero)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--tierA-dir", required=True)
    ap.add_argument("--splits", default="test,val")
    ap.add_argument("--model", action="append", required=True, help="LABEL=PATH, repeatable; "
                    "the FIRST is the baseline every other model is compared against")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t-grid", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--draws", type=int, default=2, help="noise draws per (site, t)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--limit", type=int, default=None, help="first N sites per split (smoke)")
    args = ap.parse_args()

    root = Path(args.atomflow_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "atomflow"))
    from train_organometallic import (build_base_config, collate_organometallic_batch,
                                      OrganometallicAtomFlowModule)
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline

    cfg = build_base_config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_grid = [float(x) for x in args.t_grid.split(",")]
    models = [parse_model(m) for m in args.model]
    for label, p in models:
        if not p.exists():
            raise SystemExit(f"checkpoint for {label} not found: {p}")

    tdir = Path(args.tierA_dir)
    records = []
    for split in [s.strip() for s in args.splits.split(",") if s.strip()]:
        recs = json.loads((tdir / f"tierA_{split}.json").read_text())
        if args.limit:
            recs = recs[:args.limit]
        records += recs
    print(f"device {dev}; {len(records)} sites; t grid {t_grid}; {args.draws} draws; "
          f"{len(models)} models: {[m[0] for m in models]}", flush=True)

    # constructed exactly as train_stage2.MixedDataset / OrganometallicComplexDataset do
    dp = AllAtomDataPipeline()
    fp = AllAtomFeaturePipeline(config=cfg.get("data"))

    def load_site(rec):
        entities = [{"type": "protein", "path": [rec["protein_pdb"]],
                     "chain_id": rec.get("chain_id")},
                    {"type": "molecule", "path": [rec["ligand_path"]]}]
        current = {"entities": entities, "is_distillation": False,
                   "resolution": float(rec.get("resolution", 1.5))}
        efl = dp.process_data(name=rec["name"], current_data=current,
                              data_dir=str(tdir), mode="eval")
        if efl is None:
            raise RuntimeError("process_data returned None")
        cx = make_complex_feature(entity_feat_list=efl, auto_perceive_prot_metal_coord=True)
        return collate_organometallic_batch([fp.process_features(cx, "eval")])

    rows_path = out / "per_site.csv"
    fields = ["model", "split", "site", "cluster", "a_subtype", "metals", "comp_id",
              "metal_protein_contacts", "n_tokens", "t", "draw"] + METRICS
    fh = rows_path.open("w", newline="")
    wr = csv.DictWriter(fh, fieldnames=fields)
    wr.writeheader()
    failures: dict[str, dict[str, str]] = {}
    provenance = {}

    for label, path in models:
        t0 = time.time()
        module = OrganometallicAtomFlowModule(cfg=cfg)
        how = load_weights(module, path)
        provenance[label] = {"path": str(path), "loaded_as": how}
        print(f"\n[{label}] {path} -> {how}", flush=True)
        module.to(dev).eval()
        fm = module.fm
        n_ok = 0
        for si, rec in enumerate(records):
            try:
                seed_all(args.seed + 100003 * si)          # identical features for every model
                batch = to_device(load_site(rec), dev)
                for ti, t in enumerate(t_grid):
                    for k in range(args.draws):
                        seed_all(args.seed + 100003 * si + 101 * ti + k + 1)
                        b = fm.data_postprocess(dict(batch), 0, "train",
                                                t=torch.full((1,), t, device=dev))
                        with torch.no_grad():
                            losses = fm.calculate_training_loss(b, module.model(b))
                        row = {m: (float(losses[m]) if m in losses else "") for m in METRICS}
                        row.update(model=label, split=rec["split"], site=rec["name"],
                                   cluster=rec["cluster"], a_subtype=rec.get("a_subtype"),
                                   metals=rec.get("metals"), comp_id=rec.get("comp_id"),
                                   metal_protein_contacts=rec.get("metal_protein_contacts"),
                                   n_tokens=rec.get("n_tokens"), t=t, draw=k)
                        wr.writerow(row)
                n_ok += 1
            except Exception as e:                          # noqa: BLE001
                failures.setdefault(label, {})[rec["name"]] = f"{type(e).__name__}: {e}"[:300]
                if len(failures[label]) <= 3:
                    traceback.print_exc()
            if (si + 1) % 10 == 0:
                fh.flush()
                print(f"  [{label}] {si + 1}/{len(records)} sites "
                      f"({time.time() - t0:.0f}s)", flush=True)
        fh.flush()
        print(f"[{label}] done: {n_ok}/{len(records)} sites ok, "
              f"{len(failures.get(label, {}))} failed, {time.time() - t0:.0f}s", flush=True)
        del module, fm
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    fh.close()

    (out / "provenance.json").write_text(json.dumps(
        {"models": provenance, "baseline": models[0][0], "t_grid": t_grid,
         "draws": args.draws, "seed": args.seed, "n_sites": len(records),
         "failures": failures}, indent=1))
    # Fail loudly if any model lost sites: a paired comparison over different site sets is
    # not paired. The report drops sites that any model failed on, but say so here too.
    bad = {k: len(v) for k, v in failures.items()}
    print(f"\nfailures per model: {bad}", flush=True)

    from eval_tierA_report import write_report
    write_report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
