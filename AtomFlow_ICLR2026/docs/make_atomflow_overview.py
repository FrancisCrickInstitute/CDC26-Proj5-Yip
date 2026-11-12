"""Short high-level overview animation of AtomFlow: inputs, inside, outputs.

A ~30 s companion to make_atomflow_video.py (the long explainer), for slides.
Reuses that module's drawing primitives and toy geometry.

What is depicted, read from AtomFlow/app.py and the sampling loop:
  inputs  : a ligand SMILES string + the residue count of the binder (100-225)
  inside  : residues and ligand atoms become one row of tokens; from Gaussian
            noise, 100 flow steps move every token to its final position;
            a steric-violation score then decides accept or restart (3 tries)
  output  : a PDB file - backbone N, CA, C, O - with the ligand in the pocket

Render:
  uv run --with matplotlib --with numpy python make_atomflow_overview.py FRAMES
  ffmpeg -framerate 30 -i FRAMES/f%05d.png -c:v libx264 -pix_fmt yuv420p \
         -crf 18 atomflow-overview.mp4
"""
import os
import sys
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_atomflow_video import (  # noqa: E402
    W, H, FPS, BG, PANEL, EDGE, TXT, MUTED, PROT, LIG, NOISE, OK, WARN,
    clamp, ease, appear, pulse, panel, text, arrow, project, draw_structure,
    PROT3D, LIG3D, LIG_BONDS,
)

MONO = "DejaVu Sans Mono"
SMILES = "Cc1c(ccc(n1)N)c2cnn(c2)[C@H](CC3CC3)c4ccc"   # OQO, the app default

# --------------------------------------------------------------- geometry --
SUB = 7                                    # PROT3D samples per residue
BEADS = PROT3D[::SUB]
_rng = np.random.default_rng(3)
# a self-avoiding-ish random walk reads as a disordered *chain*, whereas
# independent Gaussians per residue read as crossing spikes
_steps = _rng.normal(0, 1, BEADS.shape)
_steps /= np.linalg.norm(_steps, axis=1, keepdims=True)
NOISE_BEADS = np.cumsum(_steps, axis=0) * 4.2
NOISE_BEADS -= NOISE_BEADS.mean(axis=0)
NOISE_LIG = _rng.normal(0, 1, LIG3D.shape) * 1.6

# a dense noise curve that interpolates the per-residue noise, so the noisy
# chain can be drawn with the same polyline as the folded one
NOISE_DENSE = np.empty_like(PROT3D)
for _k in range(len(PROT3D)):
    _i = min(_k // SUB, len(BEADS) - 2)
    _u = (_k - _i * SUB) / SUB
    NOISE_DENSE[_k] = (1 - _u) * NOISE_BEADS[_i] + _u * NOISE_BEADS[_i + 1]


def lerp(a, b, u):
    return a + (b - a) * u


def caption(ax, s, a, y=0.78, size=21, color=TXT):
    text(ax, W / 2, y, s, size=size, color=color, a=a, ha="center")


# ------------------------------------------------------------ header strip --
STAGES = [("INPUTS", PROT), ("INSIDE ATOMFLOW", NOISE), ("OUTPUT", OK)]
STAGE_X = [3.3, 8.0, 12.8]


def header(ax, active, a=1.0):
    for k, ((s, col), x) in enumerate(zip(STAGES, STAGE_X)):
        on = (k == active)
        w = 1.55 if k != 1 else 2.3
        panel(ax, x - w, 8.02, 2 * w, 0.66, a, fc=col if on else PANEL,
              ec=col, lw=1.6, r=0.33, z=6)
        text(ax, x, 8.35, s, size=15, color=BG if on else MUTED, a=a,
             ha="center", weight="bold", z=7)
        if k < 2:
            x0 = x + w + 0.18
            x1 = STAGE_X[k + 1] - (1.55 if k + 1 != 1 else 2.3) - 0.18
            arrow(ax, (x0, 8.35), (x1, 8.35), a=a * 0.75, color=MUTED, lw=1.8,
                  z=6)


# ================================================================= SCENES ===
def scene_title(ax, t, dur):
    draw_structure(ax, PROT3D, LIG3D, 0.45 * t, a=0.20 * appear(t, 0.0, 1.0),
                   scale=0.20, cx=8.0, cy=4.6, lw=2.6)
    text(ax, W / 2, 5.5, "AtomFlow", size=80, a=appear(t, 0.1, 0.7), ha="center",
         weight="bold")
    text(ax, W / 2, 4.25, "design a protein that binds a chosen molecule",
         size=26, color=PROT, a=appear(t, 0.8, 0.7), ha="center")
    text(ax, W / 2, 3.45, "what goes in  ·  what happens  ·  what comes out",
         size=17, color=MUTED, a=appear(t, 1.5, 0.7), ha="center")


def scene_inputs(ax, t, dur):
    header(ax, 0, appear(t, 0.0, 0.4))

    # -- input 1: the ligand, as a SMILES string ---------------------------
    a1 = appear(t, 0.25, 0.5)
    text(ax, 4.3, 7.15, "1.  The molecule to bind", size=23, a=a1, ha="center",
         weight="bold")
    panel(ax, 1.0, 6.05, 6.6, 0.8, a1, fc="#0f1520", ec=PROT)
    n = int(len(SMILES) * clamp((t - 0.6) / 1.6))
    cur = "|" if (n < len(SMILES) and (t * 3) % 1 < 0.6) else ""
    text(ax, 1.25, 6.45, SMILES[:n] + cur, size=14, color=TXT, a=a1, family=MONO)
    text(ax, 4.3, 5.7, "a SMILES string - one line of text", size=15,
         color=MUTED, a=appear(t, 1.1), ha="center")

    a2 = appear(t, 2.3, 0.6)
    draw_structure(ax, None, LIG3D, 0.5 * t, a=a2, scale=0.42, cx=4.3, cy=3.7)
    text(ax, 4.3, 2.15, "which is just a 2D drawing of the molecule", size=15,
         color=LIG, a=appear(t, 2.9), ha="center")

    # -- input 2: how big the binder should be -----------------------------
    a3 = appear(t, 3.6, 0.5)
    text(ax, 11.7, 7.15, "2.  How big the binder is", size=23, a=a3,
         ha="center", weight="bold")

    # slider 100 - 225, sweeping to 100 (the app default)
    x0, x1, y = 9.0, 14.4, 6.35
    ax.plot([x0, x1], [y, y], color=EDGE, lw=5, alpha=clamp(a3), zorder=4,
            solid_capstyle="round")
    u = 0.62 - 0.62 * ease(clamp((t - 4.2) / 1.6))
    ax.plot([x0, x0 + (x1 - x0) * u], [y, y], color=PROT, lw=5,
            alpha=clamp(a3), zorder=5, solid_capstyle="round")
    ax.add_patch(Circle((x0 + (x1 - x0) * u, y), 0.17, fc=TXT, ec=BG, lw=2,
                        alpha=clamp(a3), zorder=6))
    text(ax, x0, 5.85, "100", size=13, color=MUTED, a=a3, ha="center",
         family=MONO)
    text(ax, x1, 5.85, "225", size=13, color=MUTED, a=a3, ha="center",
         family=MONO)
    text(ax, 11.7, 7.6 - 0.9, f"{int(100 + 125 * u)} residues", size=17,
         color=PROT, a=a3, ha="center", family=MONO)

    a4 = appear(t, 5.0, 0.6)
    text(ax, 11.7, 4.6, "a chain of amino acids,", size=17, color=TXT, a=a4,
         ha="center")
    text(ax, 11.7, 4.15, "whose shape is not yet decided", size=17, color=MUTED,
         a=a4, ha="center")
    # a row of blank residue beads
    for k in range(18):
        aa = a4 * appear(t, 5.3 + 0.03 * k, 0.3)
        ax.add_patch(Circle((9.3 + k * 0.28, 3.3), 0.11, fc=PANEL, ec=PROT,
                            lw=1.4, alpha=clamp(aa), zorder=5))

    caption(ax, "two inputs: a molecule, and how long the protein should be",
            appear(t, 6.0), y=1.5)


def scene_inside(ax, t, dur):
    header(ax, 1, 1.0)

    # -- everything becomes one row of tokens ------------------------------
    a1 = appear(t, 0.1, 0.5)
    fade1 = 1 - appear(t, 2.6, 0.6)
    aa = a1 * fade1
    if aa > 0.01:
        text(ax, W / 2, 6.9, "the protein and the molecule become one list",
             size=24, a=aa, ha="center", weight="bold")
        for k in range(22):
            av = aa * appear(t, 0.5 + 0.035 * k, 0.3)
            ax.add_patch(Circle((3.6 + k * 0.42, 5.4), 0.16, fc=PANEL, ec=PROT,
                                lw=1.8, alpha=clamp(av), zorder=5))
        for k in range(7):
            av = aa * appear(t, 1.3 + 0.045 * k, 0.3)
            ax.add_patch(Circle((13.0 + k * 0.42, 5.4), 0.16, fc=PANEL, ec=LIG,
                                lw=1.8, alpha=clamp(av), zorder=5))
        text(ax, 8.2, 4.7, "one entry per residue", size=16, color=PROT, a=aa,
             ha="center")
        text(ax, 14.3, 4.7, "one per ligand atom", size=16, color=LIG, a=aa,
             ha="center")
        caption(ax, "the model treats them all the same way", appear(t, 1.9) * fade1)

    # -- noise -> structure -------------------------------------------------
    a2 = appear(t, 3.0, 0.7)
    if a2 > 0.01:
        # u = 0 at pure noise, 1 at the finished structure
        u = ease(clamp((t - 4.4) / 5.2))
        prot = lerp(NOISE_DENSE, PROT3D, u)
        lig = lerp(LIG3D + NOISE_LIG, LIG3D, u)
        yaw = 0.35 * t
        draw_structure(ax, prot, lig, yaw, a=a2, scale=0.25, cx=8.0, cy=4.5,
                       lw=2.4 + 0.9 * u, dot=0.0)

        text(ax, W / 2, 7.6, "start from random positions,", size=24,
             color=NOISE, a=a2 * (1 - appear(t, 5.0, 0.6)), ha="center",
             weight="bold")
        text(ax, W / 2, 7.6, "then move every atom, 100 small steps",
             size=24, color=TXT, a=a2 * appear(t, 5.0, 0.6), ha="center",
             weight="bold")

        step = int(100 * clamp((t - 4.4) / 5.2))
        text(ax, 14.9, 2.2, f"step {step:3d} / 100", size=18, color=NOISE,
             a=a2, ha="right", family=MONO)
        # progress bar for the flow
        ax.plot([10.4, 14.9], [1.85, 1.85], color=EDGE, lw=4, alpha=clamp(a2),
                zorder=4, solid_capstyle="round")
        ax.plot([10.4, 10.4 + 4.5 * step / 100], [1.85, 1.85], color=NOISE,
                lw=4, alpha=clamp(a2), zorder=5, solid_capstyle="round")

        caption(ax, "the chain folds around the molecule as it goes",
                appear(t, 7.4) * a2)


def scene_check(ax, t, dur):
    header(ax, 1, 1.0)
    text(ax, W / 2, 7.4, "a quick sanity check", size=28, a=appear(t, 0.0, 0.5),
         ha="center", weight="bold")

    draw_structure(ax, PROT3D, LIG3D, 0.4 * t, a=appear(t, 0.2, 0.6), scale=0.17,
                   cx=4.3, cy=4.7, lw=2.4)

    a1 = appear(t, 0.9, 0.6)
    panel(ax, 8.4, 5.0, 6.6, 1.5, a1, fc="#182231", ec=OK)
    text(ax, 8.75, 6.1, "do any atoms overlap?", size=19, color=TXT, a=a1,
         weight="bold")
    text(ax, 8.75, 5.5, "no  →  keep this design", size=17, color=OK, a=a1)

    a2 = appear(t, 2.0, 0.6)
    panel(ax, 8.4, 3.1, 6.6, 1.5, a2, fc="#2a1d12", ec=WARN)
    text(ax, 8.75, 4.2, "yes  →  throw it away", size=19, color=WARN, a=a2,
         weight="bold")
    text(ax, 8.75, 3.6, "and start again from new random positions", size=17,
         color=TXT, a=a2)

    caption(ax, "up to three attempts", appear(t, 3.0), y=1.9, color=MUTED)


def scene_output(ax, t, dur):
    header(ax, 2, 1.0)

    draw_structure(ax, PROT3D, LIG3D, 0.45 * t, a=appear(t, 0.1, 0.8),
                   scale=0.185, cx=4.8, cy=4.7, lw=2.8)

    text(ax, 11.9, 6.9, "a designed protein", size=30, a=appear(t, 0.6, 0.6),
         ha="center", weight="bold")
    text(ax, 11.9, 6.2, "shaped to hold that molecule", size=20, color=PROT,
         a=appear(t, 1.0, 0.6), ha="center")

    items = [
        ("a PDB file", "the standard structure format", OK),
        ("the backbone only", "N, CA, C and O for each residue", PROT),
        ("plus the molecule", "placed in the pocket it sits in", LIG),
    ]
    for k, (head, sub, col) in enumerate(items):
        aa = appear(t, 1.6 + 0.55 * k, 0.5)
        yy = 4.9 - k * 1.1
        ax.add_patch(Rectangle((8.9, yy - 0.05), 0.06, 0.78, fc=col, ec="none",
                               alpha=clamp(aa), zorder=4))
        text(ax, 9.25, 0.5 + yy, head, size=19, a=aa, weight="bold")
        text(ax, 9.25, 0.13 + yy, sub, size=14.5, color=MUTED, a=aa)

    caption(ax, "a starting point for the lab, not a finished answer",
            appear(t, 3.6), y=1.45, color=MUTED, size=19)
    text(ax, W / 2, 0.85, "AtomFlow  ·  ICLR 2026 release", size=13,
         color=MUTED, a=appear(t, 4.1), ha="center")


SCENES = [
    (scene_title,  3.5),
    (scene_inputs, 7.5),
    (scene_inside, 11.0),
    (scene_check,  4.5),
    (scene_output, 5.5),
]


# ================================================================= render ===
def render(outdir, fps=FPS, scale=120):
    os.makedirs(outdir, exist_ok=True)
    fig = plt.figure(figsize=(W, H), dpi=scale)
    fig.patch.set_facecolor(BG)
    ax = fig.add_axes([0, 0, 1, 1])

    total = sum(d for _, d in SCENES)
    n_frames = int(total * fps)
    print(f"{total:.1f}s  ->  {n_frames} frames", flush=True)

    idx, elapsed = 0, 0.0
    XF = 0.4
    for si, (fn, dur) in enumerate(SCENES):
        for f in range(int(dur * fps)):
            t = f / fps
            ax.clear()
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            ax.axis("off")
            ax.set_facecolor(BG)
            fn(ax, t, dur)

            fade = 0.0
            if t < XF and si > 0:
                fade = 1 - t / XF
            if t > dur - XF and si < len(SCENES) - 1:
                fade = 1 - (dur - t) / XF
            if si == 0 and t < 0.5:
                fade = max(fade, 1 - t / 0.5)
            if si == len(SCENES) - 1 and t > dur - 0.8:
                fade = max(fade, 1 - (dur - t) / 0.8)
            if fade > 0.005:
                ax.add_patch(Rectangle((0, 0), W, H, fc=BG, ec="none",
                                       alpha=clamp(fade), zorder=50))

            p = (elapsed + t) / total
            ax.add_patch(Rectangle((0, 0), W * p, 0.045, fc=PROT, ec="none",
                                   alpha=0.5, zorder=60))

            fig.savefig(os.path.join(outdir, f"f{idx:05d}.png"),
                        facecolor=BG, dpi=scale)
            idx += 1
            if idx % 150 == 0:
                print(f"  {idx}/{n_frames}", flush=True)
        elapsed += dur
    plt.close(fig)
    print(f"done: {idx} frames", flush=True)
    return idx


if __name__ == "__main__":
    render(sys.argv[1] if len(sys.argv) > 1 else "frames_overview")
