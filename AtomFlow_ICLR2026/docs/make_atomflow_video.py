"""Render an explainer animation for AtomFlow (ICLR2026 release).

Everything depicted is read from the shipped source:
  app.py (cfg), atomflow/model/denoise.py, atomflow/gm/flow/flow.py,
  atomflow/entity/molecule_constants.py, atomflow/data/data_pipeline.py
"""
import os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch, Polygon

W, H = 16.0, 9.0
FPS = 30

BG      = "#0b0f16"
PANEL   = "#141b26"
EDGE    = "#2a3545"
TXT     = "#e6edf3"
MUTED   = "#8b949e"
PROT    = "#4c9aff"
LIG     = "#ff8c42"
NOISE   = "#a371f7"
OK      = "#3fb950"
WARN    = "#f0b429"
PINK    = "#f778ba"

plt.rcParams["font.family"] = "DejaVu Sans"


# ---------------------------------------------------------------- easing ----
def clamp(x, a=0.0, b=1.0):
    return max(a, min(b, x))


def ease(x):
    x = clamp(x)
    return x * x * (3 - 2 * x)


def appear(t, start, dur=0.6):
    """0 before `start`, smoothly 1 after start+dur."""
    return ease((t - start) / dur) if dur > 0 else float(t >= start)


def pulse(t, period=2.0):
    return 0.5 + 0.5 * math.sin(2 * math.pi * t / period)


# ------------------------------------------------------------- primitives ---
def panel(ax, x, y, w, h, a=1.0, fc=PANEL, ec=EDGE, lw=1.4, r=0.12, z=1):
    if a <= 0.01:
        return
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, alpha=a, zorder=z)
    ax.add_patch(p)
    return p


def text(ax, x, y, s, size=16, color=TXT, a=1.0, ha="left", va="center",
         weight="normal", style="normal", family=None, z=5, rotation=0):
    if a <= 0.01:
        return
    ax.text(x, y, s, fontsize=size, color=color, alpha=clamp(a), ha=ha, va=va,
            fontweight=weight, fontstyle=style, rotation=rotation,
            family=family or plt.rcParams["font.family"], zorder=z)


def arrow(ax, p0, p1, a=1.0, color=MUTED, lw=2.0, style="-|>", ms=14, z=4,
          rad=0.0):
    if a <= 0.01:
        return
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms,
                                 color=color, lw=lw, alpha=clamp(a), zorder=z,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=2, shrinkB=2))


def caption(ax, t, lines, y=0.52):
    """lines: list of (start_time, string)."""
    cur = None
    for st, s in lines:
        if t >= st:
            cur = (st, s)
    if cur is None:
        return
    a = appear(t, cur[0], 0.35)
    text(ax, W / 2, y, cur[1], size=19, color=TXT, a=a, ha="center")


def grid(ax, x, y, w, h, nx, ny, vals, a=1.0, cmap="magma", ec=None, lw=0.0, z=3,
         vmin=0.0, vmax=1.0):
    """Draw a small matrix as a mesh of rectangles (fast enough at these sizes)."""
    if a <= 0.01:
        return
    cm = matplotlib.colormaps[cmap]
    dx, dy = w / nx, h / ny
    for i in range(ny):
        for j in range(nx):
            v = (vals[i][j] - vmin) / (vmax - vmin + 1e-9)
            ax.add_patch(Rectangle((x + j * dx, y + h - (i + 1) * dy), dx, dy,
                                   fc=cm(clamp(v)), ec=ec, lw=lw,
                                   alpha=clamp(a), zorder=z))


def bracket(ax, x, y0, y1, a=1.0, color=MUTED, lw=1.6, side="left", z=4):
    if a <= 0.01:
        return
    d = 0.12 if side == "left" else -0.12
    ax.plot([x + d, x, x, x + d], [y0, y0, y1, y1], color=color, lw=lw,
            alpha=clamp(a), zorder=z, solid_capstyle="round")


# ---------------------------------------------------- scene geometry data ---
RNG = np.random.default_rng(7)


def _helix(cx, cz, n_res, up, phase=0.0, sub=7):
    """Densely sampled alpha helix: 2.3 A radius, 1.5 A rise, 100 deg per residue."""
    pts = []
    for i in range(n_res * sub):
        u = i / sub
        ang = phase + u * math.radians(100.0)
        y = (u - n_res / 2) * 1.5 * up
        pts.append([cx + 2.3 * math.cos(ang), y, cz + 2.3 * math.sin(ang)])
    return pts


def _loop(a, b, bulge=3.2, sub=14):
    """Smooth arc joining the end of one helix to the start of the next."""
    a, b = np.array(a), np.array(b)
    mid = (a + b) / 2 + np.array([0.0, np.sign(a[1]) * bulge, 1.5])
    out = []
    for i in range(1, sub):
        u = i / sub
        out.append(((1 - u) ** 2 * a + 2 * (1 - u) * u * mid + u ** 2 * b).tolist())
    return out


def make_protein(n_res=14):
    """Three-helix bundle backbone, densely sampled so the coil reads as a coil."""
    specs = [(-4.2, 0.0, +1, 0.0), (0.4, 3.9, -1, 1.1), (4.6, 0.4, +1, 2.3)]
    pts = []
    for k, (cx, cz, up, ph) in enumerate(specs):
        h = _helix(cx, cz, n_res, up, ph)
        if pts:
            pts += _loop(pts[-1], h[0])
        pts += h
    return np.array(pts)


def make_ligand():
    """A small fused-ring-ish ligand graph: positions (n,3) + bond list."""
    ring = [[2.4 * math.cos(a), 2.4 * math.sin(a), 0.0]
            for a in np.linspace(0, 2 * math.pi, 6, endpoint=False)]
    pos = ring + [[4.6, 1.3, 0.6], [6.4, 0.6, -0.4], [4.4, -1.6, -0.8],
                  [-4.3, 0.9, 0.5], [-6.0, -0.4, 0.9]]
    bonds = [(0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1),
             (0, 6, 1), (6, 7, 1), (6, 8, 2), (3, 9, 1), (9, 10, 1)]
    return np.array(pos) * 0.52, bonds


PROT3D = make_protein()
LIG3D, LIG_BONDS = make_ligand()
LIG3D = LIG3D + np.array([0.0, 0.0, 1.6])
NOISE3D = RNG.normal(0, 1, (len(PROT3D), 3)) * np.array([4.0, 5.0, 4.0])


def project(p3, yaw=0.0, pitch=0.22, scale=0.30, cx=8.0, cy=5.0):
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    x = p3[:, 0] * cy_ + p3[:, 2] * sy_
    z = -p3[:, 0] * sy_ + p3[:, 2] * cy_
    y = p3[:, 1] * cp - z * sp
    d = p3[:, 1] * sp + z * cp
    return np.stack([cx + x * scale, cy + y * scale], 1), d


def draw_structure(ax, prot, lig, yaw, a=1.0, scale=0.30, cx=8.0, cy=5.0,
                   pcol=PROT, lcol=LIG, lw=3.0, dot=0.0, z=3, lig_bonds=True):
    if a <= 0.01:
        return
    if prot is not None:
        p2, _ = project(prot, yaw, scale=scale, cx=cx, cy=cy)
        ax.plot(p2[:, 0], p2[:, 1], color=pcol, lw=lw, alpha=clamp(a),
                solid_capstyle="round", zorder=z)
        if dot > 0:
            ax.scatter(p2[:, 0], p2[:, 1], s=dot, c=pcol, alpha=clamp(a),
                       zorder=z + 1, edgecolors="none")
    if lig is not None:
        l2, _ = project(lig, yaw, scale=scale, cx=cx, cy=cy)
        if lig_bonds:
            for i, j, order in LIG_BONDS:
                ax.plot(l2[[i, j], 0], l2[[i, j], 1], color=lcol,
                        lw=2.6 if order == 1 else 3.6, alpha=clamp(a), zorder=z + 2,
                        solid_capstyle="round")
        ax.scatter(l2[:, 0], l2[:, 1], s=70, c=lcol, alpha=clamp(a),
                   zorder=z + 3, edgecolors=BG, linewidths=1.2)


# ================================================================= SCENES ===
def scene_title(ax, t, dur):
    a = appear(t, 0.2, 0.9)
    text(ax, W / 2, 6.1, "AtomFlow", size=72, color=TXT, a=a, ha="center",
         weight="bold")
    text(ax, W / 2, 5.1, "generating a ligand-binding protein from SMILES",
         size=24, color=PROT, a=appear(t, 0.8, 0.8), ha="center")

    yaw = 0.5 * t
    draw_structure(ax, PROT3D, LIG3D, yaw, a=appear(t, 1.5, 1.2) * 0.95,
                   scale=0.135, cx=8.0, cy=2.8, lw=2.2)

    text(ax, W / 2, 0.75,
         "flow matching over rigid frames  ·  ~5.8 M parameters  ·  inference-only release",
         size=15, color=MUTED, a=appear(t, 2.6, 0.9), ha="center")


def scene_inputs(ax, t, dur):
    text(ax, 1.0, 8.2, "1 · What goes in", size=30, color=TXT,
         a=appear(t, 0.0, 0.5), weight="bold")

    # --- inputs ------------------------------------------------------------
    a1 = appear(t, 0.5)
    panel(ax, 0.9, 6.0, 6.4, 1.5, a1)
    text(ax, 1.25, 7.15, "ligand, as SMILES", size=15, color=LIG, a=a1)
    text(ax, 1.25, 6.5, "O=C(Nc1ccccc1)c1ccc(Cl)cc1", size=19, color=TXT, a=a1,
         family="DejaVu Sans Mono")

    a2 = appear(t, 1.2)
    panel(ax, 8.7, 6.0, 6.4, 1.5, a2)
    text(ax, 9.05, 7.15, "binder length, an integer", size=15, color=PROT, a=a2)
    text(ax, 9.05, 6.5, "length = 100 residues", size=19, color=TXT, a=a2,
         family="DejaVu Sans Mono")

    text(ax, W / 2, 5.4, "that is the entire user input — no target sequence, no pocket",
         size=16, color=MUTED, a=appear(t, 2.0), ha="center")

    # --- tokenisation ------------------------------------------------------
    a3 = appear(t, 3.0)
    arrow(ax, (4.1, 5.95), (4.9, 4.55), a3)
    arrow(ax, (11.9, 5.95), (11.1, 4.55), a3)

    panel(ax, 1.6, 2.1, 12.8, 2.3, a3)
    text(ax, 2.0, 4.05, "one token sequence for the whole complex", size=16,
         color=TXT, a=a3)

    # protein tokens
    n_prot, n_lig = 16, 9
    x_tok, dx = 2.1, 0.47
    a4 = appear(t, 3.6, 1.0)
    for i in range(n_prot + n_lig):
        k = clamp(a4 * (n_prot + n_lig) * 1.15 - i)
        if k <= 0:
            continue
        col = PROT if i < n_prot else LIG
        ax.add_patch(FancyBboxPatch((x_tok + i * dx, 2.85), 0.39, 0.62,
                                    boxstyle="round,pad=0,rounding_size=0.07",
                                    fc=col, ec="none", alpha=0.88 * k, zorder=4))

    a5 = appear(t, 5.2)
    bracket(ax, x_tok - 0.12, 2.8, 3.52, a5, color=PROT)
    text(ax, x_tok, 2.4, "1 token = 1 amino-acid residue", size=14, color=PROT, a=a5)
    bracket(ax, x_tok + n_prot * dx - 0.06, 2.8, 3.52, a5, color=LIG)
    text(ax, x_tok + n_prot * dx + 0.05, 2.4, "1 token = 1 heavy atom",
         size=14, color=LIG, a=a5)

    text(ax, W / 2, 1.55,
         "140 token types: 21 residue names + *1 … *118 (every element) + *UNKMolAtom",
         size=15, color=MUTED, a=appear(t, 6.3), ha="center")

    caption(ax, t, [
        (7.3, "Protein and ligand live in one array — the model never treats them separately."),
    ])


def scene_features(ax, t, dur):
    text(ax, 1.0, 8.2, "2 · How a token is represented", size=30, color=TXT,
         a=appear(t, 0.0, 0.5), weight="bold")

    # ---- per-token (single) features --------------------------------------
    a1 = appear(t, 0.6)
    text(ax, 1.0, 7.4, "per-token vector  ·  147 dims", size=18, color=TXT, a=a1)

    segs = [("time embedding  t", 64, NOISE),
            ("RDKit atom descriptors", 80, LIG),
            ("entity type", 2, PROT),
            ("fixed mask", 1, OK)]
    x = 1.0
    total = 147
    span = 9.2
    for k, (name, d, col) in enumerate(segs):
        aa = appear(t, 0.9 + 0.35 * k)
        w = span * d / total
        ax.add_patch(Rectangle((x, 6.45), w, 0.62, fc=col, ec="none",
                               alpha=0.9 * aa, zorder=4))
        if d >= 60:
            text(ax, x + w / 2, 6.76, name, size=13.5, color=BG, a=aa,
                 ha="center", weight="bold")
            text(ax, x + w / 2, 6.2, f"{d} dims", size=13, color=col, a=aa,
                 ha="center")
        x += w

    a2 = appear(t, 2.3)
    text(ax, 10.5, 6.98, "entity type  ·  2", size=13.5, color=PROT, a=a2)
    text(ax, 13.0, 6.98, "protein or molecule", size=13.5, color=MUTED, a=a2)
    text(ax, 10.5, 6.58, "fixed mask  ·  1", size=13.5, color=OK, a=a2)
    text(ax, 13.0, 6.58, "is this token held still?", size=13.5, color=MUTED, a=a2)

    a3 = appear(t, 3.4)
    panel(ax, 1.0, 4.95, 14.0, 1.0, a3, fc="#2a1d12", ec=WARN)
    text(ax, 1.35, 5.62, "note  ·  enable_sequence: False in the shipped config",
         size=14, color=WARN, a=a3, weight="bold")
    text(ax, 1.35, 5.22,
         "the 140-dim token-type one-hot is dropped — the network never sees which element a ligand atom is",
         size=14, color=TXT, a=a3)

    # ---- pair features ----------------------------------------------------
    a4 = appear(t, 5.0)
    text(ax, 1.0, 4.4, "per-pair tensor  ·  [N, N, 5]", size=18, color=TXT, a=a4)
    text(ax, 1.0, 3.95, "one channel per RDKit bond type", size=14, color=MUTED, a=a4)

    n = 26
    nl = 8
    M = np.zeros((n, n))
    for i in range(n - nl):
        for j in range(n - nl):
            if abs(i - j) <= 1:
                M[i][j] = 0.75
    for i, j, o in LIG_BONDS:
        if i < nl and j < nl:
            M[n - nl + i][n - nl + j] = 0.9
            M[n - nl + j][n - nl + i] = 0.9
    for i in range(n):
        M[i][i] = max(M[i][i], 0.4)
    grid(ax, 1.0, 0.9, 2.9, 2.9, n, n, M, a=a4, cmap="magma")
    ax.add_patch(Rectangle((1.0, 0.9), 2.9, 2.9, fc="none", ec=EDGE, lw=1.2,
                           alpha=a4, zorder=5))

    a5 = appear(t, 6.2)
    bw = 2.9 * (n - nl) / n
    ax.add_patch(Rectangle((1.0, 0.9 + 2.9 - bw), bw, bw, fc="none", ec=PROT,
                           lw=2.0, alpha=a5, zorder=6))
    ax.add_patch(Rectangle((1.0 + bw, 0.9), 2.9 - bw, 2.9 - bw, fc="none", ec=LIG,
                           lw=2.0, alpha=a5, zorder=6))
    text(ax, 4.25, 2.95, "protein block", size=14, color=PROT, a=a5)
    text(ax, 4.25, 2.5, "ligand block — covalent bonds", size=14, color=LIG, a=a5)

    a6 = appear(t, 7.2)
    ax.add_patch(Rectangle((1.0 + bw, 0.9 + 2.9 - bw), 2.9 - bw, bw, fc="none",
                           ec=PINK, lw=2.0, alpha=a6, zorder=6, ls="--"))
    text(ax, 4.25, 1.95, "off-diagonal blocks are left at zero", size=14, color=PINK, a=a6)
    text(ax, 4.25, 1.5, "make_complex_feature writes only the diagonal blocks,", size=13,
         color=MUTED, a=a6)
    text(ax, 4.25, 1.12, "so no protein ↔ ligand pair feature can be stated at all", size=13,
         color=MUTED, a=a6)

    caption(ax, t, [(8.4, "Geometry has to be learned; chemistry between the two entities cannot be given.")],
            y=0.42)


def scene_model(ax, t, dur):
    text(ax, 1.0, 8.3, "3 · The network", size=30, color=TXT,
         a=appear(t, 0.0, 0.5), weight="bold")
    text(ax, 5.3, 8.33, "Denoise  (atomflow/model/denoise.py)", size=16, color=MUTED,
         a=appear(t, 0.3, 0.5))

    # three input streams
    ins = [(0.8, 4.4, "features", "token + pair features", LIG, 0.6),
           (5.6, 4.4, "current guess", "noisy coordinates  x_t", NOISE, 1.0),
           (10.4, 4.8, "scalar", "flow time  t ∈ [0, 1]", MUTED, 1.4)]
    for x, w, tag, lab, col, st in ins:
        a = appear(t, st)
        panel(ax, x, 6.65, w, 1.1, a, ec=col)
        text(ax, x + 0.3, 7.44, tag, size=13, color=col, a=a)
        text(ax, x + 0.3, 7.0, lab, size=16, color=TXT, a=a)

    # the stack
    blocks = [
        ("FeatureEmbedder", "builds  s [N, 256]  and  z [N, N, 128]", PROT, 1.9),
        ("InputEmbedder", "x_t → pairwise distogram → template track", NOISE, 2.3),
        ("TemplatePairStack ×2  +  PointwiseAttention",
         "folds the distance track into z", PROT, 2.7),
        ("z_pair_stack ×16", "triangular attention + multiplication on z", PROT, 3.1),
        ("IPAStructure ×4  (shared weights)",
         "invariant point attention → one rigid frame per token", OK, 3.5),
    ]
    TOP, GAP, BH = 5.58, 0.88, 0.74
    for k, (name, sub, col, st) in enumerate(blocks):
        aa = appear(t, st, 0.5)
        yy = TOP - k * GAP
        panel(ax, 2.2, yy, 11.6, BH, aa, fc="#182231", ec=col)
        text(ax, 2.55, yy + 0.48, name, size=16.5, color=TXT, a=aa, weight="bold")
        text(ax, 2.55, yy + 0.18, sub, size=12.5, color=MUTED, a=aa)
        if k > 0:
            arrow(ax, (8.0, yy + BH + 0.13), (8.0, yy + BH + 0.01), aa, color=col,
                  lw=1.8, ms=11)

    # feeds into first block
    a0 = appear(t, 1.9, 0.5)
    arrow(ax, (3.0, 6.6), (4.4, 6.37), a0, color=LIG, lw=1.8)
    arrow(ax, (7.8, 6.6), (8.0, 6.37), a0, color=NOISE, lw=1.8)
    arrow(ax, (12.8, 6.6), (11.6, 6.37), a0, color=MUTED, lw=1.8)

    # outputs
    ao = appear(t, 4.3, 0.6)
    yb = TOP - 4 * GAP
    arrow(ax, (5.0, yb - 0.02), (5.0, yb - 0.22), ao, color=OK, lw=1.8, ms=11)
    arrow(ax, (11.0, yb - 0.02), (11.0, yb - 0.22), ao, color=OK, lw=1.8, ms=11)
    panel(ax, 2.2, 0.95, 5.6, 0.92, ao, fc="#10251a", ec=OK)
    text(ax, 2.5, 1.56, "frames", size=13, color=OK, a=ao)
    text(ax, 2.5, 1.2, "rigid [R | t] per token → backbone atoms", size=14.5,
         color=TXT, a=ao)
    panel(ax, 8.2, 0.95, 5.6, 0.92, ao, fc="#10251a", ec=OK)
    text(ax, 8.5, 1.56, "distogram head", size=13, color=OK, a=ao)
    text(ax, 8.5, 1.2, "90-bin distance logits over z", size=14.5, color=TXT, a=ao)

    caption(ax, t, [
        (5.4, "A ligand atom gets a frame too — a molecule token is a single-atom rigid group."),
    ], y=0.42)


def scene_flow(ax, t, dur):
    text(ax, 1.0, 8.2, "4 · What flow matching means here", size=30, color=TXT,
         a=appear(t, 0.0, 0.5), weight="bold")

    a1 = appear(t, 0.5)
    text(ax, W / 2, 7.4,
         "a straight path between a Gaussian cloud and the real structure",
         size=18, color=MUTED, a=a1, ha="center")

    # the interpolation bar
    x0, x1, y = 2.6, 13.4, 6.45
    a2 = appear(t, 1.2)
    ax.plot([x0, x1], [y, y], color=EDGE, lw=3, alpha=a2, zorder=2)
    text(ax, x0, y - 0.42, "t = 0", size=16, color=OK, a=a2, ha="center")
    text(ax, x0, y - 0.8, "real structure  x₀", size=13.5, color=MUTED, a=a2, ha="center")
    text(ax, x1, y - 0.42, "t = 1", size=16, color=NOISE, a=a2, ha="center")
    text(ax, x1, y - 0.8, "Gaussian noise, σ = 10", size=13.5, color=MUTED, a=a2,
         ha="center")

    a3 = appear(t, 2.0)
    text(ax, W / 2, 4.95, "x_t  =  (1 − t) · x₀   +   t · noise", size=30, color=TXT,
         a=a3, ha="center", family="DejaVu Sans Mono")
    text(ax, W / 2, 4.35,
         "flow.py · data_postprocess — the noise is first RMSD-aligned onto the true coordinates",
         size=14, color=MUTED, a=a3, ha="center")

    # travelling sample
    a4 = appear(t, 3.0)
    if a4 > 0.01:
        ph = clamp((t - 3.2) / 4.6)
        tau = clamp(0.5 - 0.5 * math.cos(2 * math.pi * ph) if ph < 1 else 0.0)
        xm = x0 + (x1 - x0) * tau
        ax.scatter([xm], [y], s=150, c=TXT, alpha=a4, zorder=6, edgecolors="none")
        text(ax, xm, y + 0.4, f"t = {tau:0.2f}", size=14, color=TXT, a=a4, ha="center")

        mix = PROT3D * (1 - tau) + NOISE3D * tau
        ncol = matplotlib.colors.to_rgb(NOISE)
        pcol = matplotlib.colors.to_rgb(PROT)
        blend = tuple(pcol[i] * (1 - tau) + ncol[i] * tau for i in range(3))
        draw_structure(ax, mix, LIG3D, 0.35 * t, a=a4, scale=0.125, cx=8.0, cy=2.8,
                       pcol=blend, lcol=LIG, lw=1.8)
        text(ax, 8.0, 0.95,
             "in data_postprocess the ligand tokens get fixed_mask = 1 — they are held at the truth",
             size=13.5, color=LIG, a=appear(t, 4.2), ha="center")

    caption(ax, t, [
        (7.9, "Training learns to undo this. Sampling walks the same line backwards."),
    ], y=0.4)


def scene_training(ax, t, dur):
    text(ax, 1.0, 8.2, "5 · Training", size=30, color=TXT, a=appear(t, 0.0, 0.5),
         weight="bold")

    steps = [
        ("take a real complex from the PDB", "protein + bound ligand, both with coordinates", PROT),
        ("pick a random time t and corrupt", "x_t = (1 − t)·x₀ + t·noise", NOISE),
        ("run Denoise on (features, x_t, t)", "predict a rigid frame for every token", PROT),
        ("rebuild atoms, compare to truth", "FAPE + distogram + MSE + smooth-lDDT + violation", OK),
        ("backpropagate", "the error flows into ~5.8 M parameters", PINK),
    ]
    for k, (title, sub, col) in enumerate(steps):
        st = 0.6 + 1.0 * k
        aa = appear(t, st, 0.5)
        yy = 6.9 - k * 1.08
        panel(ax, 1.3, yy, 9.4, 0.88, aa, fc="#182231", ec=col)
        ax.add_patch(Circle((1.85, yy + 0.44), 0.22, fc=col, ec="none", alpha=aa,
                            zorder=5))
        text(ax, 1.85, yy + 0.44, str(k + 1), size=14, color=BG, a=aa, ha="center",
             weight="bold")
        text(ax, 2.35, yy + 0.58, title, size=16, color=TXT, a=aa, weight="bold")
        text(ax, 2.35, yy + 0.22, sub, size=13, color=MUTED, a=aa)
        if k < 4:
            arrow(ax, (6.0, yy), (6.0, yy - 0.2), aa, color=col, lw=1.6, ms=10)

    # loop-back arrow
    al = appear(t, 5.2)
    arrow(ax, (10.85, 2.4), (10.85, 7.35), al, color=PINK, lw=2.0, rad=-0.45)
    text(ax, 11.6, 4.9, "repeat", size=15, color=PINK, a=al)

    # honest note
    an = appear(t, 6.2)
    panel(ax, 1.3, 0.75, 13.4, 1.35, an, fc="#2a1d12", ec=WARN)
    text(ax, 1.7, 1.78, "what this release actually contains", size=14, color=WARN,
         a=an, weight="bold")
    text(ax, 1.7, 1.38,
         "the loss functions are shipped (gm/flow/utils.py) but there is no training loop:",
         size=14, color=TXT, a=an)
    text(ax, 1.7, 1.03,
         "learning_rate: 0.0, every loss weight 0.0, dataset paths 'xxx' — the checkpoint is frozen",
         size=14, color=MUTED, a=an)


def scene_inference(ax, t, dur):
    text(ax, 1.0, 8.3, "6 · Inference", size=30, color=TXT, a=appear(t, 0.0, 0.5),
         weight="bold")
    text(ax, 4.6, 8.33, "FlowMatching.sample — 100 steps, t: 1 → 0", size=16,
         color=MUTED, a=appear(t, 0.3, 0.5))

    # ---- left: the loop body ---------------------------------------------
    body = [
        (1.3, "model_out = model(batch)", "predict frames at the current t", PROT),
        (2.1, "compute_backbone(...)", "frames → N, CA, C, O  (and the ligand atom)", PROT),
        (2.9, "rmsdalign(pred, noisy)", "superimpose before stepping", MUTED),
        (3.7, "noisy ← (s/t)·noisy + (1 − s/t)·pred", "move a little toward the prediction", NOISE),
    ]
    for k, (st, code, sub, col) in enumerate(body):
        aa = appear(t, st, 0.45)
        yy = 6.6 - k * 1.12
        panel(ax, 0.8, yy, 6.6, 0.92, aa, fc="#182231", ec=col)
        text(ax, 1.1, yy + 0.58, code, size=14.5, color=TXT, a=aa,
             family="DejaVu Sans Mono")
        text(ax, 1.1, yy + 0.22, sub, size=12.5, color=MUTED, a=aa)

    al = appear(t, 4.6)
    arrow(ax, (0.68, 2.72), (0.68, 7.05), al, color=NOISE, lw=2.0, rad=-0.14)
    text(ax, 0.22, 4.9, "next step", size=13, color=NOISE, a=al, ha="center",
         rotation=90)

    # ---- right: the structure emerging -----------------------------------
    a_s = appear(t, 1.0, 0.8)
    prog = clamp((t - 1.3) / 8.0)
    tau = (1 - prog) ** 1.5           # flow time, 1 → 0
    step = int(prog * 99)

    mix = PROT3D * (1 - tau) + NOISE3D * tau
    ligmix = LIG3D * (1 - tau) + NOISE3D[:len(LIG3D)] * 0.55 * tau
    ncol = matplotlib.colors.to_rgb(NOISE)
    pcol = matplotlib.colors.to_rgb(PROT)
    blend = tuple(ncol[i] * tau + pcol[i] * (1 - tau) for i in range(3))

    panel(ax, 8.0, 2.35, 7.2, 5.5, a_s * 0.6, fc="#0f1622", ec=EDGE)
    draw_structure(ax, mix, ligmix, 0.30 * t, a=a_s, scale=0.155, cx=11.6, cy=5.2,
                   pcol=blend, lcol=LIG, lw=2.2)

    # progress bar
    ab = appear(t, 1.3)
    ax.add_patch(Rectangle((8.5, 2.72), 6.2, 0.16, fc=EDGE, ec="none", alpha=ab,
                           zorder=5))
    ax.add_patch(Rectangle((8.5, 2.72), 6.2 * prog, 0.16, fc=NOISE, ec="none",
                           alpha=ab, zorder=6))
    text(ax, 8.5, 3.2, f"step {step + 1:3d} / 100", size=15, color=TXT, a=ab,
         family="DejaVu Sans Mono")
    text(ax, 14.7, 3.2, f"t = {tau:0.2f}", size=15, color=NOISE, a=ab, ha="right",
         family="DejaVu Sans Mono")

    av2 = appear(t, 5.6)
    panel(ax, 8.0, 0.85, 7.2, 1.3, av2, fc="#2a1d12", ec=WARN)
    text(ax, 8.35, 1.84, "the ligand moves too", size=13.5, color=WARN, a=av2,
         weight="bold")
    text(ax, 8.35, 1.45, "sample() resets diffused_mask to all ones, so", size=13,
         color=TXT, a=av2)
    text(ax, 8.35, 1.1, "the input conformer is overwritten, not conditioned on",
         size=13, color=TXT, a=av2)

    # ---- violation retry --------------------------------------------------
    av = appear(t, 9.6)
    panel(ax, 0.8, 0.85, 6.6, 1.3, av, fc="#182231", ec=OK)
    text(ax, 1.15, 1.84, "after the 100 steps", size=13.5, color=OK, a=av,
         weight="bold")
    text(ax, 1.15, 1.45, "a steric-violation score is computed; above 20,", size=13,
         color=TXT, a=av)
    text(ax, 1.15, 1.1, "the whole run restarts from fresh noise — 3 attempts",
         size=13, color=TXT, a=av)


def scene_output(ax, t, dur):
    text(ax, 1.0, 8.2, "7 · What comes out", size=30, color=TXT,
         a=appear(t, 0.0, 0.5), weight="bold")

    a1 = appear(t, 0.5, 0.9)
    draw_structure(ax, PROT3D, LIG3D, 0.4 * t, a=a1, scale=0.165, cx=5.0, cy=4.65,
                   lw=2.8)
    text(ax, 5.0, 2.25, "a designed binder, written as a PDB file", size=17,
         color=TXT, a=appear(t, 1.3), ha="center")
    text(ax, 5.0, 1.8, "backbone only — N, CA, C, O — plus the ligand atoms", size=14,
         color=MUTED, a=appear(t, 1.6), ha="center")

    items = [
        ("one array of tokens", "residues and ligand atoms, side by side", PROT),
        ("147 dims per token", "no element identity: enable_sequence is off", WARN),
        ("5 pair channels", "covalent bonds only, block-diagonal", WARN),
        ("frames, not atoms", "IPA predicts a rigid frame per token", OK),
        ("100 flow steps", "noise → structure, then a violation check", NOISE),
    ]
    for k, (head, sub, col) in enumerate(items):
        aa = appear(t, 2.2 + 0.5 * k, 0.5)
        yy = 6.9 - k * 1.05
        ax.add_patch(Rectangle((9.6, yy + 0.1), 0.06, 0.72, fc=col, ec="none",
                               alpha=aa, zorder=4))
        text(ax, 9.95, yy + 0.62, head, size=17, color=TXT, a=aa, weight="bold")
        text(ax, 9.95, yy + 0.26, sub, size=13.5, color=MUTED, a=aa)

    text(ax, W / 2, 0.45, "AtomFlow · ICLR 2026 release", size=14, color=MUTED,
         a=appear(t, 5.2), ha="center")


SCENES = [
    (scene_title,     6.0),
    (scene_inputs,    9.5),
    (scene_features, 10.5),
    (scene_model,     7.5),
    (scene_flow,      9.5),
    (scene_training,  8.5),
    (scene_inference,12.0),
    (scene_output,    7.5),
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

    idx = 0
    elapsed = 0.0
    XF = 0.45   # cross-fade duration
    for si, (fn, dur) in enumerate(SCENES):
        for f in range(int(dur * fps)):
            t = f / fps
            ax.clear()
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            ax.axis("off")
            ax.set_facecolor(BG)
            fn(ax, t, dur)

            # fade to/from black between scenes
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

            # progress hairline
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
    render(sys.argv[1] if len(sys.argv) > 1 else "frames")
