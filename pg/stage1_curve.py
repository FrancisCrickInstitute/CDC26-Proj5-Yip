#!/usr/bin/env python3
"""Stage 1 loss / learning curve, with the statistics needed to read it honestly.

The logged training loss is a SINGLE-BATCH value at batch size 1, over complexes spanning
19-160 atoms, so point-to-point movement is dominated by which molecule landed on that
step. Eyeballing it is how you convince yourself of a trend that is not there. This prints
the raw series, a rolling mean, and a least-squares slope with its standard error, so
"is it learning" is answered by whether the slope is distinguishable from zero.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

run = Path(sys.argv[1] if len(sys.argv) > 1
           else "/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm_quick")
csvs = sorted(run.glob("lightning_logs/version_*/metrics.csv"))
if not csvs:
    sys.exit(f"no metrics.csv under {run}")
df = pd.concat([pd.read_csv(c) for c in csvs], ignore_index=True)

TERMS = ["train/loss", "train/fape", "train/coord_fape", "train/distogram",
         "train/smoothlddt"]
have = [t for t in TERMS if t in df.columns]
tr = df.dropna(subset=["train/loss"]).sort_values("step") if "train/loss" in df else None
print(f"source: {[str(c) for c in csvs]}")
print(f"training points: {0 if tr is None else len(tr)}"
      f"   step range: {int(tr.step.min())}-{int(tr.step.max())}" if tr is not None else "")

val_cols = [c for c in df.columns if c.startswith("val/")]
va = df.dropna(subset=[val_cols[0]]).sort_values("step") if val_cols else None
print(f"validation points: {0 if va is None else len(va)}"
      + ("   (validation never ran: epoch-end schedule, epoch never completes)"
         if not val_cols else ""))

if tr is None or len(tr) < 4:
    sys.exit(0)


def spark(y, width=56, height=9):
    y = np.asarray(y, dtype=float)
    lo, hi = float(np.nanmin(y)), float(np.nanmax(y))
    if hi - lo < 1e-12:
        hi = lo + 1.0
    idx = np.linspace(0, len(y) - 1, min(width, len(y))).astype(int)
    ys = y[idx]
    rows = []
    for r in range(height):
        top = hi - (hi - lo) * r / height
        bot = hi - (hi - lo) * (r + 1) / height
        rows.append("".join("#" if bot <= v <= top or (r == 0 and v >= top) else " "
                            for v in ys))
    return rows, lo, hi


print()
for term in have:
    s = tr.dropna(subset=[term])
    if len(s) < 4:
        continue
    x = s["step"].to_numpy(dtype=float)
    y = s[term].to_numpy(dtype=float)
    n = len(x)
    # least squares slope and its standard error
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    sx = ((x - x.mean()) ** 2).sum()
    se = float(np.sqrt((resid ** 2).sum() / max(n - 2, 1) / max(sx, 1e-12)))
    per1k = b * 1000.0
    se1k = se * 1000.0
    half = n // 2
    verdict = ("DOWN" if b + 2 * se < 0 else
               "UP" if b - 2 * se > 0 else "no detectable trend")
    print(f"=== {term}")
    rows, lo, hi = spark(y)
    for k, r in enumerate(rows):
        label = f"{hi:7.3f}" if k == 0 else (f"{lo:7.3f}" if k == len(rows) - 1 else " " * 7)
        print(f"  {label} |{r}|")
    print(f"          step {int(x.min()):<6d}{' ' * 40}{int(x.max()):>6d}")
    print(f"    first half mean {y[:half].mean():7.4f}   second half mean "
          f"{y[half:].mean():7.4f}   delta {y[half:].mean() - y[:half].mean():+7.4f}")
    print(f"    slope {per1k:+.4f} +/- {se1k:.4f} per 1000 steps (1 s.e.)  ->  {verdict}")
    print()
