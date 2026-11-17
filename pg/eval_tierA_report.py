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

SECONDARY ANALYSES (added 2026-11-13 19:30, after the primary spec and declared as secondary)
---------------------------------------------------------------------------------------------
The t-sweep on B/C/D validation (job 63976115) found that the fine-tune's steric `violation`
INVERTS with noise level: better than baseline at t <= 0.5, then 2-3x worse by t = 0.99. Because
the summed loss weights coord_restraint at 1.5 and violation at only 0.05, a ~20x coordination
improvement hides a ~3x steric degradation -- the weighted contributions run about 10:1. Since
sampling starts at t = 1, that high-noise region is exactly where generation lives, and generated
binders do collapse (mean 131 clashing atoms at step 2,750 vs 0 for the baseline).

The pre-specified primary metrics cannot see that, by construction: `loss` is dominated by the
term that improved and `coord_restraint` IS that term. The primary analysis is left exactly as
registered; these sections are additional and labelled, and none of them feeds the primary verdict:

  S1 violation by noise level, with the crossover located
  S2 exact weighted decomposition of the loss delta, per term
  S3 counterfactual re-weighting: the violation weight at which the verdict would flip
  S4 contacts==0 vs >0 as a mechanistic test of the coordination-pull hypothesis
  S5 Stage 1 vs Stage 2: does the column warm-up alone already degrade sterics?
  S6 worst-case over clusters, not just the mean
  S7 degradation vs complex size

Every secondary section is wrapped so that a failure in it cannot prevent the primary report
from being written.
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["loss", "fape", "coord_fape", "coord_restraint", "distogram", "smoothlddt",
           "violation"]
N_BOOT = 5000

#: exactly as FlowMatching.calculate_training_loss sums them (flow.py:567-574);
#: note coord_fape enters as w_fape * 0.5, NOT via coord_weight.
WEIGHTS = {"fape": 1.0, "coord_fape": 0.5, "distogram": 0.3, "smoothlddt": 0.5,
           "violation": 0.05, "coord_restraint": 1.5}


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
    return pd.DataFrame(out)


def md_table(cmp: pd.DataFrame, metrics: list[str]) -> str:
    lines = ["| model | " + " | ".join(metrics) + " |",
             "|---|" + "---|" * len(metrics)]
    for m, g in cmp.groupby("model", sort=False):
        cells = []
        for met in metrics:
            sub = g[g.metric == met]
            if sub.empty:
                cells.append("—"); continue
            r = sub.iloc[0]
            if r.verdict == "baseline":
                cells.append(f"{r['mean']:.3f}")
            elif r.verdict == "n/a":
                cells.append(f"{r['mean']:.3f} (n/a)")
            else:
                mark = {"better": " ✓", "worse": " ✗", "no diff": ""}[r.verdict]
                cells.append(f"{r['mean']:.3f}<br>Δ {r.delta:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]{mark}")
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


# --------------------------------------------------------------------------- secondary


def _paired_by(df, baseline, models, metric, by):
    """Cluster-mean metric for each model within each level of `by`."""
    out = []
    for lvl, g in df.groupby(by):
        ct = cluster_table(g, [metric])
        b = ct[ct.model == baseline].set_index("cluster")[metric]
        for m in models:
            if m == baseline:
                continue
            c = ct[ct.model == m].set_index("cluster")[metric]
            common = b.index.intersection(c.index)
            if len(common) < 2:
                continue
            d = (c.loc[common] - b.loc[common]).to_numpy(float)
            d = d[np.isfinite(d)]
            out.append(dict(level=lvl, model=m, n=len(d),
                            baseline=float(b.loc[common].mean()),
                            value=float(c.loc[common].mean()),
                            delta=float(d.mean()) if len(d) else np.nan))
    return pd.DataFrame(out)


def s1_violation_by_t(df, baseline, models):
    if "violation" not in df.columns or df.violation.isna().all():
        return ["_`violation` not recorded; S1 skipped._", ""]
    tab = _paired_by(df, baseline, models, "violation", "t")
    lines = ["Steric violation is the one loss term computed from coordinates alone, so unlike",
             "fape/distogram/smoothlddt it measures the structure itself rather than distance from a",
             "reference. On B/C/D validation it inverted with noise level. Does it invert on held-out",
             "organometallic chemistry too?", "",
             "| t | " + " | ".join(sorted(tab.model.unique())) + " | baseline |",
             "|---|" + "---|" * (tab.model.nunique() + 1)]
    for t, g in tab.groupby("level"):
        cells = []
        for m in sorted(tab.model.unique()):
            r = g[g.model == m]
            cells.append(f"{r.iloc[0].value:.2f} (Δ {r.iloc[0].delta:+.2f})" if not r.empty else "—")
        lines.append(f"| {t} | " + " | ".join(cells) + f" | {g.iloc[0].baseline:.2f} |")
    lines.append("")
    for m in sorted(tab.model.unique()):
        g = tab[tab.model == m].sort_values("level")
        sign = np.sign(g.delta.to_numpy())
        flip = [f"{g.level.to_numpy()[i]}" for i in range(1, len(sign))
                if sign[i] > 0 and sign[i - 1] <= 0]
        if flip:
            lines.append(f"- **{m}**: better than baseline at low t, worse from **t = {flip[0]}** "
                         f"upward — the sampler starts at t = 1, so generation lives above that point.")
        elif (sign > 0).all():
            lines.append(f"- **{m}**: worse than baseline at every t measured.")
        elif (sign <= 0).all():
            lines.append(f"- **{m}**: better than or equal to baseline at every t measured — "
                         f"no inversion on Tier A.")
    return lines + [""]


def s2_decomposition(df, baseline, models):
    have = [k for k in WEIGHTS if k in df.columns and not df[k].isna().all()]
    if "loss" not in df.columns or len(have) < 4:
        return ["_insufficient per-term columns; S2 skipped._", ""]
    ct = cluster_table(df, have + ["loss"])
    b = ct[ct.model == baseline].set_index("cluster")
    lines = ["How much of the `loss` delta does each weighted term contribute? Weights are exactly",
             "those in `flow.py` (`fape` 1.0, `coord_fape` 0.5, `distogram` 0.3, `smoothlddt` 0.5,",
             "**`violation` 0.05**, **`coord_restraint` 1.5**). If the reconstructed sum matches the",
             "measured delta, the decomposition is complete.", "",
             "| model | " + " | ".join(have) + " | sum | measured Δloss |",
             "|---|" + "---|" * (len(have) + 2)]
    for m in models:
        if m == baseline:
            continue
        c = ct[ct.model == m].set_index("cluster")
        common = b.index.intersection(c.index)
        if len(common) < 2:
            continue
        contrib = {k: WEIGHTS[k] * float((c.loc[common, k] - b.loc[common, k]).mean())
                   for k in have}
        meas = float((c.loc[common, "loss"] - b.loc[common, "loss"]).mean())
        lines.append(f"| {m} | " + " | ".join(f"{contrib[k]:+.3f}" for k in have)
                     + f" | {sum(contrib.values()):+.3f} | {meas:+.3f} |")
    lines += ["",
              "A loss improvement carried almost entirely by `coord_restraint` is the fine-tune",
              "optimising the term it was trained on. Whether that is progress depends on whether the",
              "terms it traded away matter for the task — and for binder design, sterics do."]
    return lines + [""]


def s3_counterfactual_weight(df, baseline, models):
    have = [k for k in WEIGHTS if k in df.columns and not df[k].isna().all()]
    if "violation" not in have:
        return ["_`violation` not recorded; S3 skipped._", ""]
    ct = cluster_table(df, have)
    b = ct[ct.model == baseline].set_index("cluster")
    lines = ["The verdict depends on a weight nobody re-examined. Holding every other term fixed,",
             "`loss` delta is linear in the violation weight:",
             "",
             "    Δloss(w) = Δ(other weighted terms) + w · Δviolation",
             "",
             "so there is an exact weight at which the fine-tune stops looking better. Shipped value",
             "is **0.05**.", "",
             "| model | Δ other terms | Δ violation (raw) | flip weight w\\* | w\\* / 0.05 |",
             "|---|---|---|---|---|"]
    for m in models:
        if m == baseline:
            continue
        c = ct[ct.model == m].set_index("cluster")
        common = b.index.intersection(c.index)
        if len(common) < 2:
            continue
        other = sum(WEIGHTS[k] * float((c.loc[common, k] - b.loc[common, k]).mean())
                    for k in have if k != "violation")
        dv = float((c.loc[common, "violation"] - b.loc[common, "violation"]).mean())
        if dv <= 0:
            lines.append(f"| {m} | {other:+.3f} | {dv:+.3f} | — (violation also improves) | — |")
        else:
            w = -other / dv
            lines.append(f"| {m} | {other:+.3f} | {dv:+.3f} | **{w:.3f}** | {w/0.05:.0f}× |")
    lines += ["",
              "Read w\\* as: the violation weight would have to exceed this for the summed loss to",
              "call the fine-tune worse than the untuned model. A w\\* far above 0.05 means the",
              "configured weighting cannot express the steric failure, whatever the data shows."]
    return lines + [""]


def s4_contacts_mechanism(df, baseline, models):
    if "contacts" not in df.columns or df.contacts.nunique() < 2:
        return ["_only one contact stratum present; S4 skipped._", ""]
    if "violation" not in df.columns or df.violation.isna().all():
        return ["_`violation` not recorded; S4 skipped._", ""]
    tab = _paired_by(df, baseline, models, "violation", "contacts")
    lines = ["About half of Tier A has **zero** metal–protein contacts. That is normally a limitation,",
             "but here it is a free experiment. If the steric degradation is driven by the",
             "coordination term pulling protein toward the metal, then sites with no protein donors",
             "near the metal have little to pull and should degrade **less**. If they degrade just as",
             "much, the coordination pull is not the mechanism and something more general is wrong.",
             "",
             "| stratum | " + " | ".join(sorted(tab.model.unique())) + " | clusters |",
             "|---|" + "---|" * (tab.model.nunique() + 1)]
    for lvl, g in tab.groupby("level"):
        cells = [f"Δ {g[g.model==m].iloc[0].delta:+.2f}" if not g[g.model == m].empty else "—"
                 for m in sorted(tab.model.unique())]
        lines.append(f"| {lvl} | " + " | ".join(cells) + f" | {g.iloc[0].n} |")
    lines += ["", "Interpretation is directional, not inferential: these strata are small and this is",
              "a secondary analysis."]
    return lines + [""]


def s5_stage1_localisation(df, baseline, models):
    s1 = [m for m in models if "stage1" in m.lower()]
    s2 = [m for m in models if "stage2" in m.lower()]
    if not s1 or not s2 or "violation" not in df.columns:
        return ["_needs both a Stage 1 and a Stage 2 checkpoint; S5 skipped._", ""]
    ct = cluster_table(df, ["violation", "coord_restraint"] if "coord_restraint" in df.columns
                       else ["violation"])
    b = ct[ct.model == baseline].set_index("cluster")
    lines = ["Stage 1 trained **10,752 parameters** — only the new organometallic input columns, every",
             "pre-existing weight frozen and verified bit-identical. Stage 2 trained all 5.74 M. If",
             "Stage 1 alone leaves sterics intact and only Stage 2 breaks them, the damage belongs to",
             "the full fine-tune rather than to the added inputs, which narrows what needs changing.",
             "", "| model | violation Δ | coord_restraint Δ |", "|---|---|---|"]
    for m in s1 + s2:
        c = ct[ct.model == m].set_index("cluster")
        common = b.index.intersection(c.index)
        if len(common) < 2:
            continue
        dv = float((c.loc[common, "violation"] - b.loc[common, "violation"]).mean())
        dc = (f"{float((c.loc[common, 'coord_restraint'] - b.loc[common, 'coord_restraint']).mean()):+.3f}"
              if "coord_restraint" in ct.columns else "—")
        lines.append(f"| {m} | {dv:+.3f} | {dc} |")
    return lines + [""]


def s6_worst_case(df, baseline, models):
    if "violation" not in df.columns or df.violation.isna().all():
        return ["_`violation` not recorded; S6 skipped._", ""]
    ct = cluster_table(df, ["violation"])
    b = ct[ct.model == baseline].set_index("cluster")["violation"]
    lines = ["A design tool is used one target at a time, so the worst cluster matters more than the",
             "mean. A model that is acceptable on average and catastrophic on a fifth of targets is",
             "not usable.", "",
             "| model | mean Δ | median Δ | worst Δ | clusters worse | % worse |",
             "|---|---|---|---|---|---|"]
    for m in models:
        if m == baseline:
            continue
        c = ct[ct.model == m].set_index("cluster")["violation"]
        common = b.index.intersection(c.index)
        d = (c.loc[common] - b.loc[common]).to_numpy(float)
        d = d[np.isfinite(d)]
        if not len(d):
            continue
        lines.append(f"| {m} | {d.mean():+.2f} | {np.median(d):+.2f} | {d.max():+.2f} | "
                     f"{int((d > 0).sum())}/{len(d)} | {100 * (d > 0).mean():.0f} % |")
    return lines + [""]


def s7_size(df, baseline, models):
    if "n_tokens" not in df.columns or "violation" not in df.columns:
        return ["_needs n_tokens and violation; S7 skipped._", ""]
    lines = ["Generated binders collapsed with the *whole* 100-residue chain inside 6 Å of the",
             "cofactor, so it is worth asking whether the steric penalty grows with how much",
             "structure there is. Spearman correlation between complex size and the per-site",
             "violation delta:", "", "| model | rho (n_tokens vs Δviolation) | sites |", "|---|---|---|"]
    bs = df[df.model == baseline].groupby("site").violation.mean()
    tok = df.groupby("site").n_tokens.first()
    for m in models:
        if m == baseline:
            continue
        cs = df[df.model == m].groupby("site").violation.mean()
        common = bs.index.intersection(cs.index).intersection(tok.index)
        if len(common) < 5:
            continue
        d = (cs.loc[common] - bs.loc[common])
        r = pd.Series(tok.loc[common]).rank().corr(pd.Series(d).rank())
        lines.append(f"| {m} | {r:+.2f} | {len(common)} |")
    return lines + [""]


SECONDARY = [
    ("S1 · Steric violation by noise level", s1_violation_by_t),
    ("S2 · What the loss delta is made of", s2_decomposition),
    ("S3 · The violation weight that would flip the verdict", s3_counterfactual_weight),
    ("S4 · Zero-contact sites as a test of the coordination-pull mechanism", s4_contacts_mechanism),
    ("S5 · Stage 1 vs Stage 2: where the damage enters", s5_stage1_localisation),
    ("S6 · Worst cluster, not just the mean", s6_worst_case),
    ("S7 · Does the penalty scale with complex size?", s7_size),
]


def write_report(out: Path) -> None:
    out = Path(out)
    prov = json.loads((out / "provenance.json").read_text())
    df = pd.read_csv(out / "per_site.csv")
    baseline = prov["baseline"]
    models = list(prov["models"].keys())
    metrics = [m for m in METRICS if m in df.columns and df[m].notna().any()]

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
        "> **Read the primary result together with S1–S3.** A separate t-sweep found this model's "
        "steric `violation` inverts with noise level, and that the summed loss weights "
        "`coord_restraint` (1.5) thirty times above `violation` (0.05) — so a large coordination "
        "gain can hide a steric failure. The primary metrics below are registered and unchanged; "
        "they cannot detect that by construction.",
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
        cmp.insert(0, "stratum", "all"); cmp.insert(0, "split", split)
        all_cmp.append(cmp)
        parts += [md_table(cmp, metrics), ""]
        if split != "test":
            parts += ["_Too few clusters for inference; descriptive only._", ""]
            continue

        parts += ["### By noise level t (descriptive)", ""]
        for t in sorted(sd.t.unique()):
            sub = ["loss", "coord_restraint"] if "coord_restraint" in metrics else ["loss"]
            c = compare(sd[sd.t == t], baseline, models, sub)
            c.insert(0, "stratum", f"t={t}"); c.insert(0, "split", split)
            all_cmp.append(c)
            parts += [f"**t = {t}**", "", md_table(c, sub), ""]

        for col in ("a_subtype", "contacts"):
            parts += [f"### By {col} (descriptive)", ""]
            for val, g in sd.groupby(col, dropna=False):
                if g.cluster.nunique() < 3:
                    parts += [f"- {col}={val}: {g.site.nunique()} sites / "
                              f"{g.cluster.nunique()} clusters, too few to compare", ""]
                    continue
                c = compare(g, baseline, models, metrics)
                c.insert(0, "stratum", f"{col}={val}"); c.insert(0, "split", split)
                all_cmp.append(c)
                parts += [f"**{col} = {val}** ({g.site.nunique()} sites, "
                          f"{g.cluster.nunique()} clusters)", "", md_table(c, metrics), ""]

    # ---- secondary analyses: declared, additive, and never able to break the primary report
    test = df[df.split == "test"]
    parts += ["---", "", "# Secondary analyses", "",
              "Added 2026-11-13 19:30, after the primary specification and **declared as secondary**. "
              "None of these feeds the primary verdict above. They exist because the t-sweep "
              "(job 63976115) showed the registered metrics cannot express a steric failure this "
              "model is known to have. Population is split=test throughout.", ""]
    for title, fn in SECONDARY:
        parts += [f"## {title}", ""]
        try:
            parts += fn(test, baseline, models)
        except Exception as e:                                   # noqa: BLE001
            parts += [f"_failed: {type(e).__name__}: {e}_", ""]
            traceback.print_exc()

    try:
        pd.concat(all_cmp).to_csv(out / "comparison.csv", index=False)
    except Exception:                                            # noqa: BLE001
        traceback.print_exc()
    (out / "report.md").write_text("\n".join(parts))
    print(f"wrote {out / 'report.md'} and {out / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    write_report(Path(sys.argv[1]))
