#!/usr/bin/env python3
"""Are the new organometallic columns actually moving away from zero?

The Stage 1 training loss is a single-batch value at batch size 1 and cannot resolve what
10,752 masked parameters are doing (86,656 sit in the four widened tensors, but the
gradient mask holds all but 10,752 of them bit-identical). This measures the thing directly instead: the surgery
zero-initialises the new input columns, so ||new columns|| is exactly 0 at step 0 and its
growth is an unambiguous measure of whether the warm-up is learning anything at all --
independent of the loss, and immune to its noise.

Also reports ||old columns||, which MUST be constant: those are the protein-learned weights
Stage 1 is required to leave untouched. Any drift there is a freeze failure.
"""
import re
import sys
from pathlib import Path

import torch

#: as resolved at runtime by train_tmqm_stage1.apply_stage1_freeze
SLICES = {
    "linear_seq_s.weight": (144, 164, 167),
    "linear_seq_z_i.weight": (144, 164, 167),
    "linear_seq_z_j.weight": (144, 164, 167),
    "linear_pair_z.weight": (5, 9, 9),
}


def find(sd, suffix):
    hits = [k for k in sd if k.endswith(suffix)]
    if not hits:
        return None
    # prefer the Denoise copy; the FlowMatching one mirrors it
    hits.sort(key=lambda k: (not k.startswith("model."), len(k)))
    return hits[0]


def step_of(p: Path) -> int:
    m = re.search(r"step=0*(\d+)", p.name)
    return int(m.group(1)) if m else -1


run = Path(sys.argv[1])
ckpts = sorted([p for p in run.glob("*.ckpt") if step_of(p) >= 0], key=step_of)
if not ckpts:
    sys.exit(f"no step checkpoints under {run}")

print(f"{len(ckpts)} checkpoints: steps {[step_of(p) for p in ckpts]}\n")
hdr = f"{'step':>6} | {'||new cols||':>13} | {'delta':>9} | {'||old cols||':>13} | {'old drift':>10}"
print(hdr)
print("-" * len(hdr))

base_old = {}
prev_new = None
for p in ckpts:
    sd = torch.load(p, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    new_sq = old_sq = 0.0
    drift = 0.0
    for suffix, (lo, hi, width) in SLICES.items():
        k = find(sd, suffix)
        if k is None:
            sys.exit(f"{p.name}: no tensor ending {suffix}")
        w = sd[k].float()
        if w.shape[1] != width:
            sys.exit(f"{p.name}: {suffix} width {w.shape[1]} != expected {width}; "
                     "the feature layout changed and SLICES is stale")
        keep = torch.ones(width, dtype=torch.bool)
        keep[lo:hi] = False
        new_sq += float((w[:, lo:hi] ** 2).sum())
        old = w[:, keep]
        old_sq += float((old ** 2).sum())
        if suffix in base_old:
            drift = max(drift, float((old - base_old[suffix]).abs().max()))
        else:
            base_old[suffix] = old.clone()
    new_n, old_n = new_sq ** 0.5, old_sq ** 0.5
    d = "" if prev_new is None else f"{new_n - prev_new:+9.5f}"
    print(f"{step_of(p):>6} | {new_n:13.6f} | {d:>9} | {old_n:13.6f} | {drift:10.2e}")
    prev_new = new_n

print(f"\nnew-column norm at step 0 is exactly 0 by construction (zero-init surgery).")
print(f"old-column drift must stay 0.00e+00 -- anything else is a freeze failure.")
