#!/usr/bin/env python3
"""Summarise eval_tierA.py output: paired, cluster-level comparison against the baseline.

Statistics
----------
Tier A has few independent units: about 25 MMseqs2 clusters in test. Sites inside a cluster
are near-duplicates, so they are NOT independent and site-level standard errors would
overstate certainty. Every comparison is therefore done at the CLUSTER level:

  site value    = mean over (t, draw)
  cluster value = mean over its sites
  delta         = model - baseline, per cluster (paired: identical inputs)
  95 % CI       = percentile bootstrap over clusters (5,000 resamples, fixed seed)

All metrics are losses: a negative delta means the model is better than the baseline.
Sites that ANY model failed on are dropped for EVERY model, so comparisons stay paired.

Pre-specified reading (written before any Tier A number existed, 2026-11-13):
  primary population : split=test, all usable sites
  primary metrics    : loss (overall) and coord_restraint (the term Stage 2 targets)
  "better"           : 95 % cluster-bootstrap CI of delta lies entirely below 0
  everything else (per-t, subtypes, contacts==0 vs >0, val split) is descriptive only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["loss", "fape", "coord_fape", "coord_restraint", "distogram", "smoothlddt",
           "violation"]
N_BOOT = 5000


def cluster_table(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    site = df.groupby(["model", "cluster", "site"], as_index=False)[metrics].mean()
    return site.groupby(["model", "cluster"], as_index=False)[metrics].mean()


def compare(df: pd.DataFrame, baseline: str, models: list[str], metrics: list[str],
            seed: int = 0) -> pd.DataFrame:
    ct = cluster_table(df, metrics)
    rng = np.random.default_rng(seed)
    out = []
    base = ct[ct.model == baseline].set_index("cluster")
    for m in models:
        cur = ct[ct.model == m].set_index("cluster")
        common = base.index.intersection(cur.index)
        n = len(common)
        for met in metrics:
            b = base.loc[common, met].to_numpy(float)
            c = cur.loc[common, met].to_numpy(float)
            ok = np.isfinite(b) & np.isfinite(c)
            b, c = b[ok], c[ok]
            d = c - b
            row = dict(model=m, metric=met, n_clusters=int(ok.sum()),
                       mean=float(np.mean(c)) if len(c) else np.nan,
                       baseline=float(np.mean(b)) if len(b) else np.nan)
            if m == baseline or len(d) < 2:
                row.update(delta=0.0 if m == baseline else np.nan, lo=np.nan, hi=np.nan,
                           rel=np.nan, verdict="baseline" if m == baseline else "n/a")
            else:
                idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
                boots = d[idx].mean(axis=1)
                lo, hi = np.percentile(boots, [2.5, 97.5])
                row.update(delta=float(d.mean()), lo=float(lo), hi=float(hi),
                           rel=float(d.mean() / np.mean(b)) if np.mean(b) else np.nan,
                           verdict="better" if hi < 0 else ("worse" if lo > 0 else "no diff"))
            out.append(row)
        del n
    return pd.DataFrame(out)


def md_table(cmp: pd.DataFrame, metrics: list[str]) -> str:
    lines = ["| model | " + " | ".join(metrics) + " |",
             "|---|" + "---|" * len(metrics)]
    for m, g in cmp.groupby("model", sort=False):
        cells = []
        for met in metrics:
            r = g[g.metric == met].iloc[0]
            if r.verdict == "baseline":
                cells.append(f"{r['mean']:.3f}")
            elif r.verdict == "n/a":
                cells.append(f"{r['mean']:.3f} (n/a)")
            else:
                mark = {"better": " ✓", "worse": " ✗", "no diff": ""}[r.verdict]
                cells.append(f"{r['mean']:.3f}<br>Δ {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]{mark}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(out: Path) -> None:
    out = Path(out)
    prov = json.loads((out / "provenance.json").read_text())
    df = pd.read_csv(out / "per_site.csv")
    baseline = prov["baseline"]
    models = list(prov["models"].keys())
    metrics = [m for m in METRICS if m in df.columns and df[m].notna().any()]

    # keep only sites that every model evaluated (paired)
    per_model_sites = df.groupby("model").site.apply(set)
    common = set.intersection(*per_model_sites.tolist()) if len(per_model_sites) else set()
    dropped = sorted(set(df.site) - common)
    df = df[df.site.isin(common)].copy()
    df["contacts"] = np.where(df.metal_protein_contacts > 0, "contacts>0", "contacts==0")

    parts = [
        "# Tier A zero-shot evaluation (denoising losses)",
        "",
        f"- baseline: **{baseline}**; models: {', '.join(models)}",
        f"- t grid {prov['t_grid']}, {prov['draws']} noise draws per (site, t), seed {prov['seed']}; "
        "identical noisy inputs for every model, no self-conditioning",
        f"- sites evaluated by every model: {len(common)}; dropped (failed in ≥1 model): "
        f"{len(dropped)}" + (f" — {', '.join(dropped[:15])}" if dropped else ""),
        "",
        "All metrics are losses (lower = better). Cells: cluster-mean value; Δ = model − baseline "
        "with 95 % cluster-bootstrap CI. ✓ = CI entirely below 0 (better), ✗ = entirely above 0 "
        "(worse).",
        "",
        "**Pre-specified primary result:** split=test, metrics `loss` and `coord_restraint`.",
        "",
    ]
    for p, how in prov["models"].items():
        parts.append(f"- `{p}`: {how['path']} ({how['loaded_as']})")
    parts.append("")

    all_cmp = []
    for split in sorted(df.split.unique(), key=lambda s: (s != "test", s)):
        sd = df[df.split == split]
        ncl, nsite = sd.cluster.nunique(), sd.site.nunique()
        parts += [f"## split = {split} ({nsite} sites, {ncl} clusters)", ""]
        cmp = compare(sd, baseline, models, metrics)
        cmp.insert(0, "stratum", "all")
        cmp.insert(0, "split", split)
        all_cmp.append(cmp)
        parts += [md_table(cmp, metrics), ""]
        if split != "test":
            parts += ["_Too few clusters for inference; descriptive only._", ""]
            continue

        parts += ["### By noise level t (descriptive)", ""]
        for t in sorted(sd.t.unique()):
            c = compare(sd[sd.t == t], baseline, models, ["loss", "coord_restraint"]
                        if "coord_restraint" in metrics else ["loss"])
            c.insert(0, "stratum", f"t={t}")
            c.insert(0, "split", split)
            all_cmp.append(c)
            parts += [f"**t = {t}**", "", md_table(c, list(c.metric.unique())), ""]

        for col in ("a_subtype", "contacts"):
            parts += [f"### By {col} (descriptive)", ""]
            for val, g in sd.groupby(col, dropna=False):
                if g.cluster.nunique() < 3:
                    parts += [f"- {col}={val}: {g.site.nunique()} sites / "
                              f"{g.cluster.nunique()} clusters, too few to compare", ""]
                    continue
                c = compare(g, baseline, models, metrics)
                c.insert(0, "stratum", f"{col}={val}")
                c.insert(0, "split", split)
                all_cmp.append(c)
                parts += [f"**{col} = {val}** ({g.site.nunique()} sites, "
                          f"{g.cluster.nunique()} clusters)", "", md_table(c, metrics), ""]

    pd.concat(all_cmp).to_csv(out / "comparison.csv", index=False)
    (out / "report.md").write_text("\n".join(parts))
    print(f"wrote {out / 'report.md'} and {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    write_report(Path(sys.argv[1]))
