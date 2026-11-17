#!/usr/bin/env python
"""Surgery must widen the input dimension and change nothing else."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pipeline.metal_surgery import widen, widen_checkpoint, SEQ_MATRICES
from pipeline.metal_features import METAL_FEAT_DIM

CKPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                    "AtomFlow_ICLR2026", "AtomFlow", "checkpoint", "atomflow.pt")
# the zero-init checkpoint is consumed by 11_generate.sbatch / 21_train.sbatch; override with AF_WORK
OUT = os.path.join(os.environ.get("AF_WORK", "/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar"),
                   "checkpoints", "atomflow_metal_zeroinit.pt")


def main():
    fails = []
    print("metal block dim:", METAL_FEAT_DIM)
    rep = widen_checkpoint(CKPT, OUT, METAL_FEAT_DIM, verify=True)
    for w in rep["widened"]:
        print("  %-56s %s -> %s  (+%d)" % (w["key"].split("embedder.")[-1], w.get("from"),
                                           w.get("to"), w.get("new_params", 0)))
    print("total new parameters:", rep["total_new_params"])
    print("unrelated tensors changed:", rep["unexpected_changes"] or "none")
    par = rep["parity"]
    for k, v in par.items():
        if isinstance(v, dict):
            print("  parity %-14s orig_cols_preserved=%s new_cols_zero=%s "
                  "maxdiff=%.3g within_tol=%s"
                  % (k.split(".")[-2], v["original_columns_preserved"],
                     v["appended_columns_zero"], v["max_abs_diff"],
                     v["within_tolerance"]))
    # Exact guarantees. These are what make the widened model the released model.
    if not par["structural_ok"]:
        fails.append("widened matrices are not the originals plus zero columns")
    # Numerical residual. A 165-term float32 sum and a 147-term one round in a
    # different order even with 18 exact zeros, so this is tolerance-judged noise,
    # not a behaviour change; bitwise equality is reported but never required.
    if not par["within_tolerance"]:
        fails.append("parity residual %.3g exceeds tol %.3g"
                     % (par["max_abs_diff"], par["tolerance"]))
    print("parity: structural_ok=%s within_tolerance=%s max_abs_diff=%.3g "
          "(bitwise=%s, not required)"
          % (par["structural_ok"], par["within_tolerance"],
             par["max_abs_diff"], par["all_identical"]))

    sd = torch.load(OUT, map_location="cpu")
    for k in SEQ_MATRICES:
        if sd[k].shape[1] != 147 + METAL_FEAT_DIM:
            fails.append(f"{k} wrong width {tuple(sd[k].shape)}")
        if float(sd[k][:, 147:].abs().max()) != 0.0:
            fails.append(f"{k} new columns not zero")
    print("widths:", {k.split(".")[-2]: tuple(sd[k].shape) for k in SEQ_MATRICES})
    print("new columns all zero:", all(float(sd[k][:, 147:].abs().max()) == 0.0
                                      for k in SEQ_MATRICES))
    print("tensor count preserved:", rep["n_tensors"],
          "==", len(torch.load(CKPT, map_location="cpu")))

    _, rep2 = widen(sd, METAL_FEAT_DIM)
    ok = all(w.get("already") for w in rep2["widened"])
    print("idempotent:", ok)
    if not ok:
        fails.append("re-widening was not a no-op")

    print()
    if fails:
        print("FAILURES:"); [print("  -", f) for f in fails]; return 1
    print("SURGERY TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

