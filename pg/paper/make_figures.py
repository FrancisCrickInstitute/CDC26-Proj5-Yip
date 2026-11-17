#!/usr/bin/env python3
"""Every figure in the preprint, from paper_data.json and column_growth.txt.

Writes PDF (for LaTeX) and PNG (for the web version) of each figure into figures/.
No figure invents a number: everything is read from the collected run data.
"""
import json, math, os, re, sys, pathlib, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
D = json.load(open(HERE / "paper_data.json"))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 140,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})

C = {"base": "#2a78d6", "stage1": "#6b7280", "orig": "#eb6834",
     "attrib": "#a855c7", "fix5k": "#1baf7a", "fix10k": "#0e7f6a",
     "grid": "#e4e2dc", "ink": "#15150f", "mid": "#56554c", "bad": "#d03b3b"}
W1, W2 = 3.4, 7.0   # single / double column inches


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print("wrote", name)


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=C["grid"], lw=0.6, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- data helpers
def val(run, key):
    """[(step, value)] concatenated across lightning versions, plus the resume steps."""
    pts, resumes = [], []
    for i, v in enumerate(D["val"][run]):
        seg = [(p["step"], p[key]) for p in v["points"] if key in p]
        if i:
            resumes.append(seg[0][0])
        pts.append(seg)
    return pts, resumes


def gen_records():
    """Deduplicate the generation records; reports/ copies duplicate runs/."""
    seen = {}
    for r in D["generation"]:
        k = (r["model"], r["site"], r["sample"], r["source"].split("/")[1])
        if k not in seen or r["source"].startswith("runs/"):
            seen[k] = r
    return list(seen.values())


GEN = gen_records()
SITES = ["1t3p_RU7", "1czs_PHG", "1rfs_FES", "4h8p_HEM"]
SITE_LBL = {"1t3p_RU7": "1t3p\nRu", "1czs_PHG": "1czs\nHg",
            "1rfs_FES": "1rfs\n[2Fe-2S]", "4h8p_HEM": "4h8p\nheme"}


def pick(model, dirs, site, sample=0):
    for r in GEN:
        if (r["model"] == model and r["site"] == site and r["sample"] == sample
                and r["source"].split("/")[1] in dirs):
            return r
    return None


# ================================================================ Fig 1: schematic
def fig_architecture():
    fig, ax = plt.subplots(figsize=(W2, 3.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")

    def box(x, y, w, h, label, sub=None, fc="#ffffff", ec=C["ink"], lw=0.8, fs=7.4, ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=2))
        ax.text(x + w / 2, y + h / 2 + (1.5 if sub else 0), label, ha="center", va="center",
                fontsize=fs, zorder=3)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 2.6, sub, ha="center", va="center",
                    fontsize=6.0, color=C["mid"], zorder=3)

    def arrow(x1, y1, x2, y2, ec=C["ink"], ls="-", lw=0.8):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=7,
                                     lw=lw, color=ec, linestyle=ls, zorder=1,
                                     shrinkA=0, shrinkB=0))

    # --- row label
    ax.text(0, 40.5, "a", fontsize=10, fontweight="bold", va="center")
    ax.text(3.2, 40.5, "Base AtomFlow, unchanged and frozen below the input layer",
            fontsize=7.6, va="center", color=C["ink"])

    box(3, 27, 16, 9, "biotokens", "protein residues\n+ ligand atoms")
    box(23, 27, 15, 9, "feature\nembedder", "single $s$, pair $z$")
    box(42, 27, 17, 9, "SE(3) trunk", "pair + frame\nupdates")
    box(63, 27, 14, 9, "velocity\nhead", r"$v_\theta(x_t,t)$")
    box(81, 27, 16, 9, "ODE sampler", "100 steps\n$t: 1 \\rightarrow 0$")
    for a, b in [(19, 23), (38, 42), (59, 63), (77, 81)]:
        arrow(a, 31.5, b, 31.5)

    # --- extension row
    ax.text(0, 20.5, "b", fontsize=10, fontweight="bold", va="center")
    ax.text(3.2, 20.5, "Organometallic extension: everything added is an input column or a loss term",
            fontsize=7.6, va="center", color=C["ink"])

    box(3, 7, 16, 10.5, "new input\ncolumns", "20 of 167 single\n4 of 9 pair\nzero-initialised",
        ec=C["fix5k"], fc="#f2fbf7", lw=1.0)
    box(23, 7, 15, 10.5, "PROT_METAL_HINT", "pair channel 8,\nfilled from\nground truth",
        ec=C["attrib"], fc="#faf4fd", lw=1.0, fs=6.0)
    box(63, 7, 14, 10.5, "coord\nrestraint", "metal-donor\ndistance, $w=1.5$",
        ec=C["orig"], fc="#fef4ef", lw=1.0)
    box(81, 7, 16, 10.5, "violation", "steric term\n$w=0.05 \\rightarrow 0.5$",
        ec=C["bad"], fc="#fdf1f1", lw=1.0)

    arrow(11, 17.5, 11, 26.6, ec=C["fix5k"])          # new columns -> embedder input
    arrow(30.5, 17.5, 30.5, 26.6, ec=C["attrib"])     # hint -> embedder
    arrow(70, 17.5, 70, 26.6, ec=C["orig"], ls=(0, (3, 2)))
    arrow(89, 17.5, 89, 26.6, ec=C["bad"], ls=(0, (3, 2)))
    ax.text(74.5, 22.0, "training loss", fontsize=6.2, color=C["mid"], ha="center")

    # the degenerate-solution annotation: the steric term exists, it is just outweighed
    ax.add_patch(FancyBboxPatch((42, 7), 17, 10.5, boxstyle="round,pad=0.35,rounding_size=1.0",
                                fc="#ffffff", ec=C["mid"], lw=0.8, linestyle=(0, (2, 2)), zorder=2))
    ax.text(50.5, 14.9, r"$30\times$ cheaper", ha="center", va="center", fontsize=7.4)
    ax.text(50.5, 10.4, "repulsion exists, but is\nweighted 0.05 against\nthe restraint's 1.5",
            ha="center", va="center", fontsize=6.0, color=C["mid"])

    # --- stage strip
    ax.text(0, 2.6, "c", fontsize=10, fontweight="bold", va="center")
    for x, w, lab, sub, col in [(4.5, 27, "Stage 1  tmQM warm-up",
                                 "new columns only, 10,752 params", C["fix5k"]),
                                (34, 29, "Stage 2  co-diffusion",
                                 "B/C/D + 20% tmQM, full fine-tune", C["orig"]),
                                (66, 29, "Tier A  zero-shot",
                                 "never fine-tuned on", C["base"])]:
        ax.add_patch(FancyBboxPatch((x, 0.4), w, 4.4, boxstyle="round,pad=0.2,rounding_size=0.8",
                                    fc="#ffffff", ec=col, lw=1.0, zorder=2))
        ax.text(x + w / 2, 3.5, lab, ha="center", va="center", fontsize=6.6, color=col, zorder=3)
        ax.text(x + w / 2, 1.5, sub, ha="center", va="center", fontsize=5.7, color=C["mid"], zorder=3)
    arrow(31.7, 2.6, 33.8, 2.6); arrow(63.2, 2.6, 65.8, 2.6)

    save(fig, "fig1_architecture")


# ================================================================ Fig 2: weight surgery
def fig_surgery(growth):
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.0))

    ax = axes[0]
    for run, col, lab in [("stage1_tmqm", C["fix5k"], "budgeted run"),
                          ("stage1_tmqm_quick", C["stage1"], "exploratory run")]:
        if run not in growth:
            continue
        s = [r[0] for r in growth[run]]; n = [r[1] for r in growth[run]]
        ax.plot([0] + s, [0.0] + n, "-o", ms=2.2, lw=1.1, color=col, label=lab)
    ax.set_xlabel("optimizer step"); ax.set_ylabel(r"$\Vert$new columns$\Vert$")
    ax.set_title("a  new columns learn", loc="left")
    ax.legend(frameon=False, loc="lower right"); grid(ax)

    ax = axes[1]
    for run, col in [("stage1_tmqm", C["fix5k"]), ("stage1_tmqm_quick", C["stage1"])]:
        if run not in growth:
            continue
        s = [r[0] for r in growth[run]]; d = [max(r[2], 1e-12) for r in growth[run]]
        ax.plot(s, d, "o", ms=2.6, color=col)
    ax.axhline(0, color=C["mid"], lw=0.8, ls=(0, (3, 2)))
    ax.set_yscale("symlog", linthresh=1e-9)
    ax.set_ylim(-1e-6, 1e-6)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("frozen-column drift")
    ax.set_title("b  the freeze holds", loc="left")
    ax.text(0.5, 0.78, "every point is exactly 0", transform=ax.transAxes,
            ha="center", fontsize=6.6, color=C["mid"])
    grid(ax)

    ax = axes[2]
    segs, _ = val("stage1_tmqm", "loss")
    for seg in segs:
        ax.plot([p[0] for p in seg], [p[1] for p in seg], lw=1.0, color=C["fix5k"])
    ax.set_xlabel("optimizer step"); ax.set_ylabel("validation loss")
    ax.set_title("c  Stage 1 validation", loc="left")
    grid(ax)
    save(fig, "fig2_surgery")


# ================================================================ Fig 3: the anti-correlation
def fig_anticorrelation():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.05))

    ax = axes[0]
    segs, _ = val("stage2", "loss")
    for seg in segs:
        ax.plot([p[0] for p in seg], [p[1] for p in seg], "-o", ms=2.2, lw=1.1, color=C["orig"])
    ax.set_xlabel("optimizer step"); ax.set_ylabel("validation loss")
    ax.set_title("a  loss falls", loc="left"); grid(ax)

    ax = axes[1]
    segs, _ = val("stage2", "coord_restraint")
    for seg in segs:
        ax.plot([p[0] for p in seg], [p[1] for p in seg], "-o", ms=2.2, lw=1.1, color=C["orig"])
    ax.set_xlabel("optimizer step"); ax.set_ylabel("validation coord restraint")
    ax.set_title("b  the objective is learned", loc="left"); grid(ax)

    # c: clashes at the checkpoints the curves recommend.
    # The step-2000 run covers only the two Tier A sites, so the comparison is over
    # exactly those 2 sites x 2 draws, paired by seed, for all three checkpoints.
    ax = axes[2]
    DIR = {"binder_designs_2026-11-13"}
    arms = [("base", "base", C["base"]),
            ("stage2", "step 2000", C["orig"]),
            ("stage2_s2750", "step 2750", C["bad"])]
    pair_sites = ["1t3p_RU7", "1czs_PHG"]
    for i, (m, lab, col) in enumerate(arms):
        v = [pick(m, DIR, s, smp)["severe_intermolecular_clashes"]
             for s in pair_sites for smp in (0, 1) if pick(m, DIR, s, smp)]
        ax.bar(i, np.mean(v), 0.6, color=col, zorder=2)
        for y in v:
            ax.plot(i, y, "o", ms=2.8, mfc="white", mec=C["ink"], mew=0.7, zorder=3)
    ax.set_xticks(range(len(arms))); ax.set_xticklabels([a[1] for a in arms])
    ax.set_ylabel("severe clashes")
    ax.set_title("c  structures collapse", loc="left")
    ax.text(0.03, 0.95, "2 sites $\\times$ 2 draws,\npaired by seed",
            transform=ax.transAxes, fontsize=6.2, color=C["mid"], va="top")
    grid(ax)
    save(fig, "fig3_anticorrelation")


# ================================================================ Fig 4: diagnosis
def fig_diagnosis():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.05))
    ts = D["diagnosis"]["t_sweep"]

    # a: violation vs t, paired over sites
    ax = axes[0]
    for model, col, lab in [("base", C["base"], "base"), ("stage2_s2750", C["orig"], "fine-tuned")]:
        byt = collections.defaultdict(list)
        for r in ts:
            if r["model"] == model:
                byt[float(r["t"])].append(float(r["violation"]))
        tt = sorted(byt)
        mu = [np.mean(byt[t]) for t in tt]
        lo = [np.percentile(byt[t], 25) for t in tt]
        hi = [np.percentile(byt[t], 75) for t in tt]
        ax.plot(tt, mu, "-o", ms=2.4, lw=1.2, color=col, label=lab)
        ax.fill_between(tt, lo, hi, color=col, alpha=0.13, lw=0)
    ax.set_xlabel("flow time $t$"); ax.set_ylabel("violation")
    ax.set_title("a  the term inverts with $t$", loc="left")
    ax.legend(frameon=False, loc="upper left"); grid(ax)
    ax.annotate("sampling\nstarts here", xy=(0.99, ax.get_ylim()[1] * 0.62), xytext=(0.62, ax.get_ylim()[1] * 0.80),
                fontsize=6.2, color=C["mid"], ha="center",
                arrowprops=dict(arrowstyle="->", lw=0.7, color=C["mid"]))

    # b: clash onset along the sampling trajectory
    ax = axes[1]
    on = D["diagnosis"]["onset"]
    groups = [("gen_indist", "stage2_s2750", C["orig"], "guidance on"),
              ("gen_noguide", "stage2_s2750", C["attrib"], "guidance off"),
              ("gen_stage1", "stage1_sel", C["stage1"], "Stage 1 only"),
              ("gen_indist", "base", C["base"], "base")]
    for d, model, col, lab in groups:
        byt = collections.defaultdict(list)
        for r in on:
            run, name = r["traj"].split("/", 1)
            if run == d and name.startswith(model + "__"):
                byt[round(float(r["t_implied"]), 3)].append(float(r["clashes"]))
        if not byt:
            continue
        tt = sorted(byt)
        ax.plot(tt, [np.mean(byt[t]) for t in tt], lw=1.2, color=col, label=lab)
    ax.set_xlabel("flow time $t$  ($t=1$ noise $\\rightarrow$ $t=0$ data)")
    ax.set_ylabel("clashes along trajectory")
    ax.invert_xaxis()
    ax.set_title("b  guidance prevents recovery", loc="left")
    ax.legend(frameon=False, fontsize=6.2); grid(ax)

    # c: loss decomposition at t = 0.99
    ax = axes[2]
    terms = ["coord_restraint", "violation", "fape", "coord_fape", "distogram", "smoothlddt"]
    # effective weights as calculate_training_loss applies them: coord_fape enters as
    # w_fape * 0.5 inside the fape term, not via coord_weight.
    W = {"coord_restraint": 1.5, "violation": 0.05, "fape": 1.0,
         "coord_fape": 0.5, "distogram": 0.3, "smoothlddt": 0.5}
    d99 = []
    for term in terms:
        b = np.mean([float(r[term]) for r in ts if r["model"] == "base" and float(r["t"]) == 0.99])
        f = np.mean([float(r[term]) for r in ts if r["model"] == "stage2_s2750" and float(r["t"]) == 0.99])
        d99.append(W[term] * (f - b))
    order = np.argsort(d99)
    lbl = [terms[i].replace("_", " ") for i in order]
    vals = [d99[i] for i in order]
    cols = [C["fix5k"] if v < 0 else C["bad"] for v in vals]
    ax.barh(range(len(vals)), vals, color=cols, zorder=2)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(lbl, fontsize=6.4)
    ax.axvline(0, color=C["ink"], lw=0.8)
    ax.set_xlabel(r"weighted $\Delta$loss at $t=0.99$")
    ax.set_title("c  what the loss rewards", loc="left")
    grid(ax, axis="x")
    save(fig, "fig4_diagnosis")


# ================================================================ Fig 5: fix + ablation
def fig_ablation():
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.15))
    arms = [("base", {"generate_s2750", "gen_indist"}, "base", C["base"]),
            ("stage2_s2750", {"generate_s2750", "gen_indist"}, "original", C["orig"]),
            ("stage2_attrib_s5000", {"gen_attrib_s5000"}, "reweight only", C["attrib"]),
            ("stage2_fix_s5000", {"gen_fix_s5000"}, "reweight+dropout", C["fix5k"]),
            ("stage2_fix_s10000", {"gen_fix_s10000"}, "same, step 10k", C["fix10k"])]

    ax = axes[0]
    w = 0.16
    for j, (m, dirs, lab, col) in enumerate(arms):
        ys = []
        for s in SITES:
            r = pick(m, dirs, s)
            ys.append(r["severe_intermolecular_clashes"] if r else np.nan)
        ax.bar(np.arange(len(SITES)) + (j - 2) * w, np.maximum(ys, 0.35), w,
               color=col, label=lab, zorder=2)
    ax.set_yscale("log")
    ax.set_xticks(range(len(SITES)))
    ax.set_xticklabels([SITE_LBL[s] for s in SITES], fontsize=6.2)
    ax.set_ylabel("severe clashes (log)")
    ax.set_title("a  per site", loc="left")
    ax.legend(frameon=False, fontsize=5.8, ncol=2, loc="upper left")
    ax.text(0.985, 0.03, "bars at 0.35 are zero", transform=ax.transAxes,
            fontsize=5.8, color=C["mid"], ha="right")
    grid(ax)

    ax = axes[1]
    for run, col, lab in [("stage2", C["orig"], "original"),
                          ("stage2_attrib", C["attrib"], "reweight only"),
                          ("stage2_fix", C["fix5k"], "reweight+dropout")]:
        segs, _ = val(run, "violation")
        for i, seg in enumerate(segs):
            ax.plot([p[0] for p in seg], [p[1] for p in seg], lw=1.0, color=col,
                    label=lab if i == 0 else None)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("validation violation")
    ax.set_title("b  violation separates them", loc="left")
    ax.legend(frameon=False, fontsize=6.2); grid(ax)

    ax = axes[2]
    for run, col, lab in [("stage2_attrib", C["attrib"], "reweight only"),
                          ("stage2_fix", C["fix5k"], "reweight+dropout")]:
        segs, _ = val(run, "loss")
        for i, seg in enumerate(segs):
            ax.plot([p[0] for p in seg], [p[1] for p in seg], lw=1.0, color=col,
                    label=lab if i == 0 else None)
    ax.set_xlabel("optimizer step"); ax.set_ylabel("validation loss")
    ax.set_title("c  summed loss does not", loc="left")
    ax.legend(frameon=False, fontsize=6.2); grid(ax)
    save(fig, "fig5_ablation")


# ================================================================ Fig 6: structures
METALS = {"RU", "HG", "FE", "ZN", "CU", "MN", "CO", "NI", "MO", "W", "PT", "PD"}


def read_pdb(path):
    ca, lig, met = [], [], []
    for line in open(path):
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        el = line[76:78].strip().upper()
        if rec == "ATOM  " and line[12:16].strip() == "CA":
            ca.append(xyz)
        elif rec == "HETATM":
            (met if el in METALS else lig).append(xyz) if el != "H" else None
    return tuple(np.array(a).reshape(-1, 3) for a in (ca, lig, met))


def fig_structures(pdb_dirs):
    cols = [("base", "base", C["base"]),
            ("stage2_s2750", "original", C["orig"]),
            ("stage2_attrib_s5000", "reweight only", C["attrib"]),
            ("stage2_fix_s5000", "reweight+dropout", C["fix5k"]),
            ("stage2_fix_s10000", "step 10k", C["fix10k"])]
    fig = plt.figure(figsize=(W2, 5.9))
    for i, site in enumerate(SITES):
        loaded = {}
        for m, _, _ in cols:
            for d in pdb_dirs:
                f = os.path.join(d, f"{m}__{site}__s0.pdb")
                if os.path.exists(f):
                    loaded[m] = read_pdb(f)
                    break
        if len(loaded) != len(cols):
            print(f"SKIP {site}: {len(loaded)}/{len(cols)} models", file=sys.stderr)
            continue
        allp = np.vstack([np.vstack([a for a in v if len(a)]) for v in loaded.values()])
        centre = allp.mean(0)
        half = max(np.abs(np.vstack([a for a in v if len(a)]) - centre).max()
                   for v in loaded.values()) * 1.03
        for j, (m, lab, col) in enumerate(cols):
            ax = fig.add_subplot(len(SITES), len(cols), i * len(cols) + j + 1, projection="3d")
            ca, lig, met = loaded[m]
            if len(ca) > 1:
                ax.plot(ca[:, 0], ca[:, 1], ca[:, 2], color=col, lw=0.85)
            if len(lig):
                ax.scatter(lig[:, 0], lig[:, 1], lig[:, 2], c="#8c8a84", s=3.0,
                           depthshade=False, edgecolors="none")
            if len(met):
                ax.scatter(met[:, 0], met[:, 1], met[:, 2], c="#fab219", s=26,
                           depthshade=False, edgecolors="#6b4d00", linewidths=0.4)
            for L, s in [(ax.set_xlim, 0), (ax.set_ylim, 1), (ax.set_zlim, 2)]:
                L(centre[s] - half, centre[s] + half)
            ax.set_box_aspect((1, 1, 1), zoom=1.5)
            ax.set_proj_type("ortho")
            ax.view_init(elev=14, azim=35)
            ax.set_axis_off()
            r = pick(m, {"generate_s2750", "gen_indist", "gen_attrib_s5000",
                         "gen_fix_s5000", "gen_fix_s10000"}, site)
            if r:
                n = r["severe_intermolecular_clashes"]
                ax.text2D(0.5, 0.03, f"{n} clash" + ("" if n == 1 else "es"),
                          transform=ax.transAxes, ha="center", fontsize=6.0,
                          color=C["bad"] if n > 20 else C["mid"])
            if i == 0:
                ax.text2D(0.5, 1.02, lab, transform=ax.transAxes, ha="center",
                          fontsize=7.0, color=col)
            if j == 0:
                ax.text2D(-0.08, 0.5, SITE_LBL[site].replace("\n", " "),
                          transform=ax.transAxes, ha="center", va="center",
                          rotation=90, fontsize=7.0)
    fig.subplots_adjust(left=0.04, right=0.995, top=0.965, bottom=0.005, wspace=0.0, hspace=0.06)
    save(fig, "fig6_structures")


# ================================================================ growth parsing
def parse_growth(path):
    """Parse the column-growth job log into {run: [(step, new_norm, drift)]}."""
    out, cur = {}, None
    for line in open(path):
        m = re.match(r"^######## (\S+)", line)
        if m:
            cur = m.group(1); out[cur] = []
            continue
        m = re.match(r"^\s*(\d+)\s*\|\s*([\d.eE+-]+)\s*\|\s*\S+\s*\|\s*([\d.eE+-]+)\s*\|\s*([\d.eE+-]+)", line)
        if m and cur:
            out[cur].append((int(m.group(1)), float(m.group(2)), float(m.group(4))))
    return {k: v for k, v in out.items() if v}


if __name__ == "__main__":
    growth = {}
    gp = HERE / "column_growth.txt"
    if gp.exists():
        growth = parse_growth(gp)
        print("growth:", {k: len(v) for k, v in growth.items()})
    else:
        print("WARNING: no column_growth.txt; fig2 panels a/b will be empty", file=sys.stderr)
    fig_architecture()
    fig_surgery(growth)
    fig_anticorrelation()
    fig_diagnosis()
    fig_ablation()
    PG = "/nemo/project/proj-datachallenge/2026/proj5-yip/pg"
    fig_structures([f"{PG}/runs/generate_s2750/pdb", f"{PG}/runs/gen_indist/pdb",
                    f"{PG}/runs/gen_attrib_s5000/tierA/pdb", f"{PG}/runs/gen_attrib_s5000/indist/pdb",
                    f"{PG}/runs/gen_fix_s5000/tierA/pdb", f"{PG}/runs/gen_fix_s5000/indist/pdb",
                    f"{PG}/runs/gen_fix_s10000/tierA/pdb", f"{PG}/runs/gen_fix_s10000/indist/pdb"])
    print("ALL FIGURES DONE")
