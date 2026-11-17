#!/usr/bin/env python
"""Analyse and plot the validation curves of the Stage 1 and Stage 2 runs.

For each run directory given, writes into <run>/analysis/:
  val_curves.png   one panel per val/* metric: raw evaluations, centred 3-pt rolling mean,
                   least-squares trend (slope +/- SE per 1k optimizer steps in the title),
                   and a marker at the selected / recommended checkpoint
  train_loss.png   train/loss (single-batch, very noisy) with a 20-log rolling mean
  summary.md       per-metric table: first/last/best, smoothed start vs end, % change,
                   trend with t; run outcome (exports, last checkpoint, skipped records)
  summary.json     the same numbers, machine-readable
  val_metrics.csv  the val rows only

Checkpoint recommendation uses the SAME rule as select_stage1_ckpt.py: lowest smoothed
val/loss among evaluations whose smoothed val/smoothlddt has not risen above the run's own
starting level by more than 2 SE of noise. For Stage 1 the actually selected checkpoint
(selection/selection.json) is marked too.

Stage 1 and Stage 2 validate on different data (tmQM ligand-only, early transition metals
only vs. B/C/D protein pockets), so their absolute values are NOT comparable; each run is
judged only against its own start.
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_stage1_ckpt import rolling, sd, trend  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def latest_metrics(run):
    vs = sorted((run / "lightning_logs").glob("version_*/metrics.csv"),
                key=lambda p: int(p.parent.name.split("_")[1]))
    return vs[-1] if vs else None


def load(mpath):
    with open(mpath) as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        rows = list(rd)
    vcols = [c for c in cols if c.startswith("val/")]
    val, tr = [], []
    for r in rows:
        if vcols and r.get(vcols[0]):
            val.append({"step": int(r["step"]),
                        **{c: float(r[c]) for c in vcols if r.get(c)}})
        if r.get("train/loss"):
            tr.append((int(r["step"]), float(r["train/loss"])))
    val.sort(key=lambda r: r["step"])
    # drop metrics that never vary (e.g. weight-0 terms logged as 0.0)
    vcols = [c for c in vcols
             if len({r.get(c) for r in val}) > 1 and all(c in r for r in val)]
    return val, tr, vcols


def recommend(val):
    if len(val) < 4 or "val/loss" not in val[0] or "val/smoothlddt" not in val[0]:
        return None, None
    sl = [r["val/smoothlddt"] for r in val]
    loss_s = rolling([r["val/loss"] for r in val])
    sl_s = rolling(sl)
    base = sum(sl[:3]) / 3
    sigma = sd([b - a for a, b in zip(sl, sl[1:])]) / math.sqrt(2)
    thresh = base + 2 * sigma * math.sqrt(2 / 3)
    adm = [i for i in range(len(val)) if sl_s[i] <= thresh]
    pool = adm or list(range(len(val)))
    key = (lambda i: loss_s[i]) if adm else (lambda i: sl_s[i])
    i = min(pool, key=key)
    return i, {"val_step": val[i]["step"], "smoothlddt_baseline": base,
               "smoothlddt_threshold": thresh, "admissible": len(adm),
               "smoothed_val_loss": loss_s[i], "smoothed_smoothlddt": sl_s[i],
               "fallback": not adm}


def outcome(run, log):
    o = {}
    for name in ("atomflow_stage1_tmqm.pt", "atomflow_stage2.pt"):
        if (run / name).exists():
            o["final_export"] = name
    cks = sorted(run.glob("stage*-step=*.ckpt"))
    if cks:
        o["last_step_ckpt"] = cks[-1].name
        o["n_step_ckpts"] = len(cks)
    if log and Path(log).exists():
        txt = Path(log).read_text(errors="replace").splitlines()
        keep = [l for l in txt if re.search(
            r"skip events|by error|distinct bad records|PASS|FAILED|wrote |Traceback|"
            r"Error|CANCELLED|TIME LIMIT|loaded ALREADY|trainable", l)]
        o["log_highlights"] = keep[-25:]
    return o


def analyse(run, label, log, out):
    out.mkdir(parents=True, exist_ok=True)
    mpath = latest_metrics(run)
    if mpath is None:
        (out / "summary.md").write_text(f"# {label}\n\nNo metrics.csv under {run}.\n")
        print(f"[{label}] no metrics.csv; skipped", flush=True)
        return None
    val, tr, vcols = load(mpath)
    res = {"run": str(run), "metrics": str(mpath), "n_val": len(val),
           "outcome": outcome(run, log), "per_metric": {}}

    sel_step = None
    sj = run / "selection" / "selection.json"
    if sj.exists():
        sel_step = json.loads(sj.read_text())["val_step"]
        res["selected_for_stage2"] = json.loads(sj.read_text())

    rec_i, rec = recommend(val)
    res["recommended"] = rec

    if val:
        steps = [r["step"] for r in val]
        x = [s / 1000 for s in steps]
        with open(out / "val_metrics.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step"] + vcols)
            for r in val:
                w.writerow([r["step"]] + [r[c] for c in vcols])

        n = len(vcols)
        nc = 3
        nr = math.ceil(n / nc)
        fig, axes = plt.subplots(nr, nc, figsize=(5.2 * nc, 3.6 * nr), squeeze=False)
        for k, c in enumerate(vcols):
            ax = axes[k // nc][k % nc]
            y = [r[c] for r in val]
            ys = rolling(y)
            m = {"first": y[0], "last": y[-1], "best": min(y),
                 "best_step": steps[y.index(min(y))],
                 "smoothed_start": sum(y[:3]) / len(y[:3]),
                 "smoothed_end": sum(y[-3:]) / len(y[-3:])}
            m["change_pct"] = 100 * (m["smoothed_end"] - m["smoothed_start"]) / abs(
                m["smoothed_start"]) if m["smoothed_start"] else float("nan")
            ax.plot(steps, y, "o", ms=3, color="#9aa5b1", label="eval")
            ax.plot(steps, ys, "-", lw=2, color="#1f5aa6", label="3-pt mean")
            if len(val) >= 3:
                b, se = trend(x, y)
                a0 = sum(y) / len(y) - b * sum(x) / len(x)
                ax.plot(steps, [a0 + b * xi for xi in x], "--", color="#c0392b",
                        lw=1, label="trend")
                m.update(slope_per_1k=b, slope_se=se, t=b / se if se else float("nan"))
                ax.set_title(f"{c}\n{b:+.4f} ± {se:.4f} /1k steps (t={b / se:+.1f})"
                             if se else c, fontsize=9)
            else:
                ax.set_title(c, fontsize=9)
            if sel_step is not None:
                ax.axvline(sel_step, color="#27ae60", lw=1.2, label="selected")
            if rec_i is not None:
                ax.axvline(val[rec_i]["step"], color="#8e44ad", lw=1, ls=":",
                           label="recommended")
            ax.set_xlabel("optimizer step")
            ax.grid(alpha=0.3)
            res["per_metric"][c] = m
        for k in range(n, nr * nc):
            axes[k // nc][k % nc].axis("off")
        axes[0][0].legend(fontsize=7)
        fig.suptitle(f"{label}: validation metrics (lower is better)", fontsize=11)
        fig.tight_layout()
        fig.savefig(out / "val_curves.png", dpi=130)
        plt.close(fig)

    if tr:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ts, tl = zip(*tr)
        ax.plot(ts, tl, ".", ms=2, color="#9aa5b1", label="train/loss (1 batch)")
        k = 20
        if len(tl) >= k:
            rm = [sum(tl[i - k + 1:i + 1]) / k for i in range(k - 1, len(tl))]
            ax.plot(ts[k - 1:], rm, "-", color="#1f5aa6", lw=2, label=f"{k}-log mean")
        ax.set_xlabel("optimizer step")
        ax.set_title(f"{label}: training loss (single-batch, noisy; not a learning signal)",
                     fontsize=10)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "train_loss.png", dpi=130)
        plt.close(fig)

    L = [f"# {label}: validation analysis", "",
         f"- metrics: `{mpath}`", f"- validation evaluations: {len(val)}"
         + (f" (steps {val[0]['step']}–{val[-1]['step']})" if val else "")]
    oc = res["outcome"]
    L.append(f"- final export: {oc.get('final_export', 'NONE (run did not finish)')}")
    if "last_step_ckpt" in oc:
        L.append(f"- step checkpoints: {oc['n_step_ckpts']}, last `{oc['last_step_ckpt']}`")
    if "selected_for_stage2" in res:
        L.append(f"- checkpoint used to initialise Stage 2: val step {sel_step} "
                 f"(`{Path(res['selected_for_stage2']['ckpt']).name}`)")
    if rec:
        L.append(f"- recommended checkpoint by the smoothlddt-constrained rule: val step "
                 f"{rec['val_step']} (smoothed val/loss {rec['smoothed_val_loss']:.4f}, "
                 f"smoothlddt {rec['smoothed_smoothlddt']:.4f} vs threshold "
                 f"{rec['smoothlddt_threshold']:.4f}; {rec['admissible']}/{len(val)} "
                 f"admissible{'; FALLBACK' if rec['fallback'] else ''})")
    L += ["", "| metric | first | last | best (step) | start~ | end~ | change | "
          "slope /1k ± SE | t |", "|---|---|---|---|---|---|---|---|---|"]
    for c, m in res["per_metric"].items():
        L.append(f"| {c} | {m['first']:.4f} | {m['last']:.4f} | {m['best']:.4f} "
                 f"({m['best_step']}) | {m['smoothed_start']:.4f} | "
                 f"{m['smoothed_end']:.4f} | {m['change_pct']:+.1f}% | "
                 f"{m.get('slope_per_1k', float('nan')):+.4f} ± "
                 f"{m.get('slope_se', float('nan')):.4f} | {m.get('t', float('nan')):+.1f} |")
    L += ["", "start~/end~ = mean of the first/last 3 evaluations. All metrics are losses "
          "(lower is better). |t| > ~2.5 is a trend beyond evaluation noise.", "",
          "![validation curves](val_curves.png)", "", "![training loss](train_loss.png)"]
    if oc.get("log_highlights"):
        L += ["", "## Log highlights", "", "```"] + oc["log_highlights"] + ["```"]
    (out / "summary.md").write_text("\n".join(L) + "\n")
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=str) + "\n")
    print("\n".join(L[:12 + len(res["per_metric"])]), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True,
                    help="label=run_dir[=log_file]; repeatable")
    args = ap.parse_args()
    for spec in args.run:
        parts = spec.split("=", 2)
        label, run = parts[0], Path(parts[1])
        log = parts[2] if len(parts) > 2 else None
        analyse(run, label, log, run / "analysis")
        print(f"[{label}] wrote {run / 'analysis'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
