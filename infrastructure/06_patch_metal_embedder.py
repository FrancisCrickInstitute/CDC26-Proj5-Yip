#!/usr/bin/env python
"""Let the embedder read a `metal_feat` block appended to the END of seq_feat.

Three edits to atomflow/model/denoise.py, all idempotent:

  1. FeatureEmbedder.forward gains an optional `metal_feat=None` argument.
  2. Straight after seq_feat is assembled (either branch of the enable_sequence test),
     the metal block is concatenated on the END. End placement is not cosmetic: the
     zero-column checkpoint surgery in pipeline/metal_surgery.py appends its new columns
     at the end too, and the two orders must agree or every prediction silently changes.
  3. Denoise.forward passes batch["metal_feat"] through when the key is present.

With `metal_feat=None` the concatenation is skipped entirely, so an unpatched batch runs
the released model on the released seq_dim of 147. With the block present and its columns
still zero in the checkpoint, the arithmetic is unchanged -- which is what the GPU parity
run checks.

Usage:  python 06_patch_metal_embedder.py <path-to-AtomFlow>   [--revert]
"""
import os, sys

TARGET = "atomflow/model/denoise.py"

SIG_OLD = """        entity_type,
        sc_cb_pos=None,
    ):"""
SIG_NEW = """        entity_type,
        sc_cb_pos=None,
        metal_feat=None,
    ):"""

CAT_OLD = """                fixed_mask[..., None]
            ], dim=-1)
        seq_emb_i = self.linear_seq_z_i(seq_feat)"""
CAT_NEW = """                fixed_mask[..., None]
            ], dim=-1)
        # Metal descriptor block, appended at the END of seq_feat. Must stay last: the
        # zero-init checkpoint surgery appends its new weight columns at the end as well.
        if metal_feat is not None:
            seq_feat = torch.concat([seq_feat, metal_feat.type(seq_feat.dtype)], dim=-1)
        seq_emb_i = self.linear_seq_z_i(seq_feat)"""

CALL_OLD = """            entity_type=batch["entity_type"]
        )"""
CALL_NEW = """            entity_type=batch["entity_type"],
            metal_feat=batch["metal_feat"] if "metal_feat" in batch else None
        )"""

EDITS = [("forward signature", SIG_OLD, SIG_NEW),
         ("seq_feat concatenation", CAT_OLD, CAT_NEW),
         ("Denoise.forward call site", CALL_OLD, CALL_NEW)]


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    revert = "--revert" in sys.argv
    root = args[0] if args else "."
    path = os.path.join(root, TARGET)
    src = open(path).read()
    applied, already = [], []
    for label, old, new in EDITS:
        a, b = (new, old) if revert else (old, new)
        if b in src:
            already.append(label)
            continue
        n = src.count(a)
        if n != 1:
            raise SystemExit(f"{label}: expected exactly 1 match of the anchor, found {n}. "
                             f"Refusing to guess -- {path} is not the expected revision.")
        src = src.replace(a, b)
        applied.append(label)
    if applied:
        open(path, "w").write(src)
    print(f"{'reverted' if revert else 'patched'}: {applied or 'nothing'}")
    print(f"already in target state: {already or 'none'}")
    # The concatenation must be the last thing done to seq_feat before it is consumed.
    final = open(path).read()
    if not revert:
        i_cat = final.find("seq_feat = torch.concat([seq_feat, metal_feat")
        i_use = final.find("seq_emb_i = self.linear_seq_z_i(seq_feat)")
        assert 0 < i_cat < i_use, "metal block is not appended before seq_feat is consumed"
        print("verified: metal block appended last, before linear_seq_z_i")
    return 0


if __name__ == "__main__":
    sys.exit(main())

