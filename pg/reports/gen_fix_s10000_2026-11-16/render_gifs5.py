"""Render rotating GIFs of the generated complexes, five models per site.

One GIF per (site, model). The camera, the scale and the centre are shared across the five
models of a site, so the columns are directly comparable: a collapsed chain looks collapsed
because it is, not because its box was drawn tighter.

Transparent background, so the frames sit on either page theme.

This is render_gifs.py from reports/gen_fix_s5000_2026-11-14/ with two models added -- the
attribution arm (reweighting only) and the fix arm's final step-10000 checkpoint. Adding a
column means re-rendering EVERY column of every site, because the shared box is recomputed
from whichever models are loaded; that is why this is a new script and not a second pass.
"""
import sys, math, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from PIL import Image

OUT = pathlib.Path(sys.argv[1])
DIRS = [pathlib.Path(a) for a in sys.argv[2:]]  # searched in order for each model/site


def find(model, site):
    """A site's models can live in different run dirs; all of them must be rendered in
    one pass, or the shared camera box is computed from whichever subset was present."""
    for d in DIRS:
        f = d / f"{model}__{site}__s0.pdb"
        if f.exists():
            return f
    return None

SITES = ["1t3p_RU7", "1czs_PHG", "1rfs_FES", "4h8p_HEM"]
MODELS = [("base", "#2a78d6"),              # upstream checkpoint
          ("stage2_s2750", "#eb6834"),      # original fine-tune, collapsed
          ("stage2_attrib_s5000", "#a855c7"),  # reweighting only
          ("stage2_fix_s5000", "#1baf7a"),  # reweighting + hint dropout, step 5000
          ("stage2_fix_s10000", "#0e7f6a")] # same arm, trained to max_steps
METALS = {"RU", "HG", "FE", "ZN", "CU", "MN", "CO", "NI", "MO", "W", "PT", "PD"}
FRAMES, SIZE, DPI = 24, 4.2, 100


def read_pdb(path):
    ca, lig, met = [], [], []
    for line in path.read_text().splitlines():
        rec = line[:6]
        if rec not in ("ATOM  ", "HETATM"):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        el = line[76:78].strip().upper()
        name = line[12:16].strip()
        if rec == "ATOM  " and name == "CA":
            ca.append(xyz)
        elif rec == "HETATM":
            if el in METALS:
                met.append(xyz)
            elif el != "H":
                lig.append(xyz)
    return (np.array(ca).reshape(-1, 3), np.array(lig).reshape(-1, 3),
            np.array(met).reshape(-1, 3))


def frame(ca, lig, met, color, centre, half, azim):
    fig = plt.figure(figsize=(SIZE, SIZE), dpi=DPI)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_axis_off()
    fig.patch.set_alpha(0.0)
    ax.patch.set_alpha(0.0)
    if len(ca) > 1:
        ax.plot(ca[:, 0], ca[:, 1], ca[:, 2], color=color, lw=2.1, solid_capstyle="round")
    if len(lig):
        ax.scatter(lig[:, 0], lig[:, 1], lig[:, 2], c="#8c8a84", s=26, depthshade=False,
                   edgecolors="none")
    if len(met):
        ax.scatter(met[:, 0], met[:, 1], met[:, 2], c="#fab219", s=150, depthshade=False,
                   edgecolors="#6b4d00", linewidths=.6)
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1), zoom=1.45)
    ax.set_proj_type("ortho")  # no perspective: equal scale is the whole point of the panel
    ax.view_init(elev=14, azim=azim)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(),
                           fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).copy()
    plt.close(fig)
    return img


def to_palette(img):
    """RGBA -> P with a transparent index, so the GIF has no background."""
    alpha = img.getchannel("A")
    p = img.convert("RGB").quantize(colors=255, method=Image.FASTOCTREE)
    p.paste(255, alpha.point(lambda a: 255 if a <= 128 else 0))
    return p


OUT.mkdir(parents=True, exist_ok=True)
for site in SITES:
    loaded = {}
    for model, _ in MODELS:
        f = find(model, site)
        if f is None:
            print(f"MISSING {model}__{site}__s0.pdb in any source dir", flush=True)
            continue
        loaded[model] = read_pdb(f)
    if len(loaded) != len(MODELS):
        print(f"REFUSING {site}: {len(loaded)}/{len(MODELS)} models found, "
              f"a shared camera box needs all of them", flush=True)
        continue
    # One camera box for the whole site, centred on the centroid of everything the models
    # draw. Centring on the metal instead wastes half the frame, because a designed
    # protein sits to one side of its cofactor.
    allpts = np.vstack([np.vstack([a for a in m if len(a)]) for m in loaded.values()])
    centre = allpts.mean(0)
    half = 0.0
    for ca, lig, met in loaded.values():
        pts = np.vstack([a for a in (ca, lig, met) if len(a)])
        half = max(half, np.abs(pts - centre).max())
    half *= 1.03
    for model, color in MODELS:
        if model not in loaded:
            continue
        ca, lig, met = loaded[model]
        frames = [to_palette(frame(ca, lig, met, color, centre, half, 360 * i / FRAMES))
                  for i in range(FRAMES)]
        dest = OUT / f"{model}__{site}.gif"
        frames[0].save(dest, save_all=True, append_images=frames[1:], loop=0, duration=90,
                       transparency=255, disposal=2, optimize=True)
        print(f"{dest.name}  {dest.stat().st_size // 1024} KB  "
              f"(CA {len(ca)}, lig {len(lig)}, metal {len(met)}, box {2*half:.1f} A)", flush=True)
print("RENDER DONE", flush=True)
