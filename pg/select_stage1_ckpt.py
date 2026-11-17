#!/usr/bin/env python
"""Pick the Stage 1 checkpoint to initialise Stage 2 from, using the validation curve.

Why not just use last.ckpt: on the Stage 1 val subset, val/loss falls (mostly through the
distogram term) while val/smoothlddt drifts UP. smoothlddt is a loss (lower = better local
geometry), so the final weights may trade structure quality for distogram fit.

Rule, fixed before seeing the final curve (2026-11-12):
  1. Smooth every val metric with a centred 3-point rolling mean (val loss here is a
     stochastic diffusion loss, so single evaluations are noisy).
  2. smoothlddt baseline = mean of the first 3 raw evaluations.
     Noise sigma = SD(first differences of raw smoothlddt) / sqrt(2).
     Tolerance = 2 * SE of (3-pt mean - 3-pt mean) = 2 * sigma * sqrt(2/3).
  3. Admissible = smoothed smoothlddt <= baseline + tolerance.
  4. Choose the admissible evaluation with the lowest smoothed val/loss.
     Fallback if none admissible: lowest smoothed smoothlddt.

Caveat recorded in the report: the val subset is the first 200 records of
tmqm_val.json in file order, which are 14 early transition metals only (groups 3-7:
W, Mo, Zr, V, Ti, Re, Cr, ...). Late metals (Ni, Pd, Ru, Pt, Fe, ...) are not in it.

Outputs (in --out-dir): selection_report.txt, selection.json, atomflow_stage1_selected.pt
(a plain fm.state_dict(), the format train_stage2.py --init-ckpt loads directly).
"""
import argparse
import csv
import json
import math
import sys
from pathlib import Path

METRICS = ["val/loss", "val/smoothlddt", "val/distogram", "val/fape", "val/coord_fape"]


def rolling(xs, k=3):
    h = k // 2
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - h): i + h + 1]
        out.append(sum(w) / len(w))
    return out


def sd(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def trend(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    b = sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
    a0 = my - b * mx
    rss = sum((c - a0 - b * a) ** 2 for a, c in zip(x, y))
    se = math.sqrt(rss / (n - 2) / sxx)
    return b, se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, help="Stage 1 out-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--atomflow-root", default=None, help="added to sys.path for unpickling")
    ap.add_argument("--min-evals", type=int, default=8)
    ap.add_argument("--no-convert", action="store_true", help="analysis only")
    args = ap.parse_args()
    if args.atomflow_root:
        sys.path.insert(0, args.atomflow_root)

    run = Path(args.run_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mpath = run / "lightning_logs" / "version_0" / "metrics.csv"

    rows = []
    with open(mpath) as f:
        for r in csv.DictReader(f):
            if r.get("val/loss"):
                rows.append({"step": int(r["step"]), **{m: float(r[m]) for m in METRICS}})
    rows.sort(key=lambda r: r["step"])
    if len(rows) < args.min_evals:
        raise SystemExit(f"only {len(rows)} val evaluations in {mpath}; refusing to select")

    steps = [r["step"] for r in rows]
    sm = {m: rolling([r[m] for r in rows]) for m in METRICS}
    raw_sl = [r["val/smoothlddt"] for r in rows]
    base = sum(raw_sl[:3]) / 3
    diffs = [b - a for a, b in zip(raw_sl, raw_sl[1:])]
    sigma = sd(diffs) / math.sqrt(2)
    tol = 2 * sigma * math.sqrt(2 / 3)
    thresh = base + tol

    adm = [i for i in range(len(rows)) if sm["val/smoothlddt"][i] <= thresh]
    if adm:
        pick = min(adm, key=lambda i: sm["val/loss"][i])
        how = "lowest smoothed val/loss among smoothlddt-admissible evaluations"
    else:
        pick = min(range(len(rows)), key=lambda i: sm["val/smoothlddt"][i])
        how = "FALLBACK: no evaluation admissible; lowest smoothed smoothlddt"
    unc = min(range(len(rows)), key=lambda i: sm["val/loss"][i])

    # metrics.csv logs the 0-based batch step (249, 499, ...); ModelCheckpoint names the
    # file after global_step at save time (250, 500, ...).
    ck_step = None
    for cand in (steps[pick] + 1, steps[pick], steps[pick] + 2):
        if (run / f"stage1-step={cand:06d}.ckpt").exists():
            ck_step = cand
            break
    if ck_step is None:
        raise SystemExit(f"no checkpoint file found for val step {steps[pick]}")
    ckpt = run / f"stage1-step={ck_step:06d}.ckpt"

    lines = []
    P = lines.append
    P(f"Stage 1 checkpoint selection  ({len(rows)} val evaluations, steps "
      f"{steps[0]}..{steps[-1]})")
    P(f"metrics: {mpath}")
    P("")
    P("Linear trends per 1k optimizer steps (raw values):")
    x = [s / 1000 for s in steps]
    for m in METRICS:
        b, se = trend(x, [r[m] for r in rows])
        P(f"  {m:16s} {b:+.4f} +/- {se:.4f}   t = {b / se:+.1f}")
    P("")
    P(f"smoothlddt baseline (mean first 3) = {base:.4f}; noise sigma = {sigma:.4f}; "
      f"tolerance = {tol:.4f}; threshold = {thresh:.4f}")
    P(f"admissible evaluations: {len(adm)}/{len(rows)}")
    P("")
    P(f"{'step':>6} {'loss':>7} {'loss~':>7} {'sLDDT':>7} {'sLDDT~':>7} "
      f"{'disto~':>7} {'fape~':>7}  flags")
    for i, r in enumerate(rows):
        fl = []
        if i in adm:
            fl.append("ok")
        if i == pick:
            fl.append("<== SELECTED")
        if i == unc and i != pick:
            fl.append("(min loss, unconstrained)")
        P(f"{r['step']:>6} {r['val/loss']:7.4f} {sm['val/loss'][i]:7.4f} "
          f"{r['val/smoothlddt']:7.4f} {sm['val/smoothlddt'][i]:7.4f} "
          f"{sm['val/distogram'][i]:7.4f} {sm['val/fape'][i]:7.4f}  {' '.join(fl)}")
    P("")
    P(f"SELECTED: val step {steps[pick]} -> {ckpt.name}  ({how})")
    P(f"  smoothed val/loss {sm['val/loss'][pick]:.4f} vs unconstrained best "
      f"{sm['val/loss'][unc]:.4f} at step {steps[unc]} "
      f"(cost {sm['val/loss'][pick] - sm['val/loss'][unc]:+.4f})")
    P(f"  smoothed smoothlddt {sm['val/smoothlddt'][pick]:.4f} vs "
      f"{sm['val/smoothlddt'][unc]:.4f} at the unconstrained best; baseline {base:.4f}")
    P("CAVEAT: val subset = first 200 of tmqm_val.json = early transition metals only "
      "(groups 3-7); late metals (Ni, Pd, Ru, Pt, Fe, ...) are not represented.")

    sel = {"val_step": steps[pick], "ckpt_step": ck_step, "ckpt": str(ckpt), "rule": how,
           "smoothlddt_baseline": base, "sigma": sigma, "tolerance": tol,
           "smoothed": {m: sm[m][pick] for m in METRICS},
           "unconstrained_best_val_step": steps[unc]}

    if not args.no_convert:
        import torch
        lk = torch.load(ckpt, map_location="cpu", weights_only=False)
        fm = {k[len("fm."):]: v for k, v in lk["state_dict"].items() if k.startswith("fm.")}
        final = run / "atomflow_stage1_tmqm.pt"
        if not final.exists():
            raise SystemExit(f"{final} missing: Stage 1 did not finish its freeze check")
        ref = torch.load(final, map_location="cpu", weights_only=False)
        if set(fm) != set(ref):
            raise SystemExit(f"key mismatch vs final export: "
                             f"{sorted(set(fm) ^ set(ref))[:10]}")
        differ = []
        for k in ref:
            if fm[k].shape != ref[k].shape:
                raise SystemExit(f"shape mismatch on {k}: {fm[k].shape} vs {ref[k].shape}")
            if not torch.equal(fm[k], ref[k]):
                differ.append(k)
        P("")
        P(f"Sanity vs final export: {len(differ)} tensors differ (expect <= 4: the "
          f"widened layers): {differ}")
        if len(differ) > 4:
            raise SystemExit("more tensors differ than Stage 1 could have trained; aborting")
        dst = out / "atomflow_stage1_selected.pt"
        torch.save(fm, dst)
        sel["exported"] = str(dst)
        sel["tensors_differing_from_final"] = differ
        P(f"wrote {dst}")

    (out / "selection_report.txt").write_text("\n".join(lines) + "\n")
    (out / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
