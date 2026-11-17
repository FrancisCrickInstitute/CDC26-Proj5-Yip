#!/usr/bin/env python3
"""Where does the fine-tune's denoising advantage live on the noise schedule?

Stage 2's validation loss improves 21 % over training while the structures it generates get
worse. Validation draws t ~ U(0.02, 1) and reports one average, so it cannot show whether the
model improved everywhere or only in part of the range. Generation is not uniform over t: it
starts at t = 1 and walks down a 100-step schedule, and an error made in the first few steps is
carried by every step after it. If the fine-tune helps at low and middle t but hurts near t = 1,
that fully reconciles the two measurements.

So: the same validation losses, the same sites, but resolved by t instead of averaged over it,
paired between checkpoints on identical noise.

  * FIXED t, dense near 1 -- that is the region generation depends on and validation averages away.
  * FIXED noise: the RNG is reseeded per (site, t, draw), so every checkpoint sees identical
    noisy inputs and the comparison is paired.
  * No self-conditioning, model.eval(), no grad.

Reference-based terms (fape, distogram, smoothlddt) are meaningful here because the target IS a
real structure -- unlike on a de novo design, where no ground truth exists.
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


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_weights(module, path: Path) -> str:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tgt = module.fm.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj:
        sd = {k[len("fm."):]: v for k, v in obj["state_dict"].items() if k.startswith("fm.")}
        module.fm.load_state_dict(sd, strict=True)
        return f"lightning ckpt (global_step={obj.get('global_step')})"
    key = next(k for k in tgt if k.endswith("linear_pair_z.weight"))
    if key in obj and obj[key].shape == tgt[key].shape:
        module.fm.load_state_dict(obj, strict=True)
        return "organometallic-shaped state dict"
    module.load_pretrained_organic_checkpoint(str(path))
    return "raw upstream checkpoint via weight surgery (new columns zero)"


def to_device(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: to_device(v, dev) for k, v in x.items()}
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--index", required=True, help="index json (e.g. stage2_val.json)")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--model", action="append", required=True, help="LABEL=PATH; first is baseline")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t-grid", default="0.1,0.3,0.5,0.7,0.85,0.95,0.99")
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--sites", type=int, default=24, help="random sample of sites")
    ap.add_argument("--seed", type=int, default=2026)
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
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    t_grid = [float(x) for x in args.t_grid.split(",")]
    ddir = Path(args.data_dir)

    recs = json.loads(Path(args.index).read_text())
    rng = np.random.default_rng(args.seed)
    if args.sites and args.sites < len(recs):
        pick = rng.choice(len(recs), args.sites, replace=False)
        recs = [recs[int(i)] for i in sorted(pick)]

    models = []
    for spec in args.model:
        label, _, path = spec.partition("=")
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"checkpoint for {label} not found: {p}")
        models.append((label, p))

    dp = AllAtomDataPipeline()
    fp = AllAtomFeaturePipeline(config=cfg.get("data"))
    print(f"device {dev}; {len(recs)} sites; t {t_grid}; {args.draws} draws; "
          f"models {[m[0] for m in models]}", flush=True)

    def load_site(rec):
        ents = []
        if rec.get("protein_pdb"):
            ents.append({"type": "protein", "path": [rec["protein_pdb"]],
                         "chain_id": rec.get("chain_id")})
        ents.append({"type": "molecule", "path": [rec["ligand_path"]]})
        efl = dp.process_data(name=rec["name"],
                              current_data={"entities": ents, "is_distillation": False,
                                            "resolution": float(rec.get("resolution", 1.5))},
                              data_dir=str(ddir), mode="eval")
        if efl is None:
            raise RuntimeError("process_data returned None")
        cx = make_complex_feature(entity_feat_list=efl,
                                  auto_perceive_prot_metal_coord=bool(rec.get("protein_pdb")))
        return collate_organometallic_batch([fp.process_features(cx, "eval")])

    fh = (out / "per_t.csv").open("w", newline="")
    wr = csv.DictWriter(fh, fieldnames=["model", "site", "t", "draw"] + METRICS)
    wr.writeheader()
    failures = {}

    for label, path in models:
        module = OrganometallicAtomFlowModule(cfg=cfg)
        how = load_weights(module, path)
        module.to(dev).eval()
        print(f"\n[{label}] {how}", flush=True)
        t0 = time.time()
        for si, rec in enumerate(recs):
            try:
                seed_all(args.seed + 100003 * si)
                batch = to_device(load_site(rec), dev)
                for ti, t in enumerate(t_grid):
                    for k in range(args.draws):
                        seed_all(args.seed + 100003 * si + 101 * ti + k + 1)
                        b = module.fm.data_postprocess(dict(batch), 0, "train",
                                                       t=torch.full((1,), t, device=dev))
                        with torch.no_grad():
                            losses = module.fm.calculate_training_loss(b, module.model(b))
                        row = {m: (float(losses[m]) if m in losses else "") for m in METRICS}
                        row.update(model=label, site=rec["name"], t=t, draw=k)
                        wr.writerow(row)
            except Exception as e:                                   # noqa: BLE001
                failures.setdefault(label, {})[rec["name"]] = f"{type(e).__name__}: {e}"[:200]
                if len(failures[label]) <= 2:
                    traceback.print_exc()
            if (si + 1) % 6 == 0:
                fh.flush(); print(f"  [{label}] {si+1}/{len(recs)} ({time.time()-t0:.0f}s)", flush=True)
        fh.flush()
        print(f"[{label}] done {time.time()-t0:.0f}s, {len(failures.get(label,{}))} failed", flush=True)
        del module
    fh.close()

    # paired per-t report
    import pandas as pd
    df = pd.read_csv(out / "per_t.csv")
    common = set.intersection(*[set(g.site) for _, g in df.groupby("model")])
    df = df[df.site.isin(common)]
    base = models[0][0]
    lines = ["# Loss by noise level t", "",
             f"baseline **{base}**; {len(common)} sites; {args.draws} draws; identical noise per "
             f"(site, t, draw). All metrics are losses, lower is better.", ""]
    for met in METRICS:
        if met not in df.columns or df[met].isna().all():
            continue
        piv = df.groupby(["model", "t"])[met].mean().unstack(0)
        if base not in piv.columns:
            continue
        lines += [f"## {met}", "",
                  "| t | " + " | ".join(piv.columns) + " | delta vs baseline |",
                  "|---|" + "---|" * (len(piv.columns) + 1)]
        for t, r in piv.iterrows():
            other = [c for c in piv.columns if c != base]
            d = " / ".join(f"{r[c]-r[base]:+.3f}" for c in other) if other else ""
            lines.append(f"| {t} | " + " | ".join(f"{r[c]:.3f}" for c in piv.columns) + f" | {d} |")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines))
    json.dump({"failures": failures, "sites": sorted(common), "t_grid": t_grid},
              (out / "provenance.json").open("w"), indent=1)
    print(f"\nwrote {out/'report.md'}; failures {dict((k, len(v)) for k, v in failures.items())}",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
