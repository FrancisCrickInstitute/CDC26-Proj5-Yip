#!/usr/bin/env python
"""Add a zero-initialised metal-coordination PAIR branch to the feature embedder.

Three edits to atomflow/model/denoise.py, all idempotent:

  1. FeatureEmbedder.__init__ gains `linear_metal_pair_z`, a Linear(metal_pair_dim, c_z) whose
     weight AND bias are zeroed after construction.
  2. forward() gains `metal_pair=None` and, when given, adds its projection to pair_emb --
     straight after the existing linear_pair_z contribution, so the two are siblings.
  3. Denoise.forward passes batch["metal_pair"] through when present.

Why additive rather than widening pair_feat: pair_feat_num is computed as len(bond_types), so
touching that table grows pair_dim 5 -> 6 and invalidates linear_pair_z [128, 5] in the
released checkpoint. A new tensor avoids the problem entirely -- and because it is NEW rather
than resized, no checkpoint surgery is needed: load_state_dict(strict=False) leaves the
module's own zero init in place.

With the weight exactly zero, pair_emb is unchanged, so day-0 outputs are bitwise identical.
That is what the parity run checks; it is not asserted here.

Usage:  python 09_patch_metal_pair.py <path-to-AtomFlow>  [--revert]
"""
import os, sys

TARGET = "atomflow/model/denoise.py"

INIT_OLD = """        self.linear_pair_z = Linear(pair_dim, c_z)"""
INIT_NEW = """        self.linear_pair_z = Linear(pair_dim, c_z)
        # PATCHED-METAL-PAIR: coordination channel, zero-initialised so the released model is
        # reproduced exactly until these weights are trained. kwargs is used so an unpatched
        # config (no metal_pair_dim) simply does not create the layer.
        _mpd = kwargs.get("metal_pair_dim", 0)
        if _mpd:
            self.linear_metal_pair_z = Linear(_mpd, c_z)
            import torch as _torch
            with _torch.no_grad():
                self.linear_metal_pair_z.weight.zero_()
                if self.linear_metal_pair_z.bias is not None:
                    self.linear_metal_pair_z.bias.zero_()
        else:
            self.linear_metal_pair_z = None"""

SIG_OLD = """        sc_cb_pos=None,
        metal_feat=None,
    ):"""
SIG_NEW = """        sc_cb_pos=None,
        metal_feat=None,
        metal_pair=None,
    ):"""

ADD_OLD = """        pair_emb += self.linear_pair_z(pair_feat)"""
ADD_NEW = """        pair_emb += self.linear_pair_z(pair_feat)
        # Sibling of the line above: same target, separate weight, zero at initialisation.
        if metal_pair is not None and self.linear_metal_pair_z is not None:
            pair_emb += self.linear_metal_pair_z(metal_pair.type(pair_emb.dtype))"""

CALL_OLD = """            metal_feat=batch["metal_feat"] if "metal_feat" in batch else None
        )"""
CALL_NEW = """            metal_feat=batch["metal_feat"] if "metal_feat" in batch else None,
            metal_pair=batch["metal_pair"] if "metal_pair" in batch else None
        )"""

EDITS = [("embedder init", INIT_OLD, INIT_NEW),
         ("forward signature", SIG_OLD, SIG_NEW),
         ("pair_emb contribution", ADD_OLD, ADD_NEW),
         ("Denoise.forward call site", CALL_OLD, CALL_NEW)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    revert = "--revert" in sys.argv
    path = os.path.join(args[0] if args else ".", TARGET)
    src = open(path).read()
    applied, already = [], []
    for label, old, new in EDITS:
        a, b = (new, old) if revert else (old, new)
        if b in src:
            already.append(label)
            continue
        n = src.count(a)
        if n != 1:
            raise SystemExit(f"{label}: expected exactly 1 anchor match, found {n}. Refusing to "
                             f"guess -- {path} is not the expected revision. Note this patch "
                             "requires 06_patch_metal_embedder.py to have been applied first.")
        src = src.replace(a, b)
        applied.append(label)
    if applied:
        open(path, "w").write(src)
    print(f"{'reverted' if revert else 'patched'}: {applied or 'nothing'}")
    print(f"already in target state: {already or 'none'}")
    if not revert:
        final = open(path).read()
        i_base = final.find("pair_emb += self.linear_pair_z(pair_feat)")
        i_new = final.find("pair_emb += self.linear_metal_pair_z(")
        assert 0 < i_base < i_new, "metal pair contribution is not added after the base one"
        print("verified: metal pair branch is a sibling of linear_pair_z")
    return 0


if __name__ == "__main__":
    sys.exit(main())

