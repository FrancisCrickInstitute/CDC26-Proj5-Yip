#!/usr/bin/env python
"""Exempt chemically bonded ligand atom pairs from the steric clash term.

WHY
---
between_residue_clash_loss masks only two things: pairs within the same residue, and the
backbone C--N bond between consecutive residues (plus disulfides further down). Every ligand
heavy atom is its OWN token with its own token_index, so for a ligand every chemically bonded
pair is "between residue" and is scored as a clash: two bonded carbons sit at ~1.4 A against a
summed radius near 3 A, which is a large penalty the model can never remove without breaking
the molecule.

Measured consequence: the violation term ROSE during training in every run regardless of the
coordination weight (about 22.1 -> 28.0 with coordination off, 22.3 -> 28.6 with it on), and
intra-ligand bonded pairs got worse for organics (HEM 98.26 -> 110.51). The clash term is the
only thing holding the backbone together, so capacity it wastes here is the mechanism behind
structural collapse.

WHAT THIS CHANGES
-----------------
Three edits, all additive and all no-ops when the mask is absent:
  1. gm/flow/utils.py   between_residue_clash_loss gains bonded_pair_mask=None
  2. gm/flow/flow.py    calculate_loss forwards batch.get("bonded_pair_mask")
  3. pipeline/training.py builds the mask from the ligand bond list already loaded for the
     fidelity terms, so no new file reading and no new failure mode.

Idempotent; --revert undoes it.
"""
import argparse, sys, os

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
AF = REPO + "/AtomFlow_ICLR2026/AtomFlow/atomflow"
INFRA = REPO + "/infrastructure"

EDITS = [
 (AF + "/gm/flow/utils.py",
  """    residue_index: torch.Tensor,
    overlap_tolerance_soft=1.5,
    overlap_tolerance_hard=1.5,
    eps=1e-10,
):""",
  """    residue_index: torch.Tensor,
    overlap_tolerance_soft=1.5,
    overlap_tolerance_hard=1.5,
    eps=1e-10,
    bonded_pair_mask=None,
):"""),

 (AF + "/gm/flow/utils.py",
  """    # Backbone C--N bond between subsequent residues is no clash.""",
  """    # --- BEGIN bonded ligand pairs are not clashes (13_patch_bonded_clash.py) ---
    # Every ligand heavy atom is its own token, so without this every chemically bonded pair
    # in the ligand is scored as a steric clash at ~1.4 A against a ~3 A summed radius. The
    # mask is [..., N, N], 1 where the pair is bonded, and is broadcast over the 14x14 atom
    # slots. Absent (None) this block does nothing, so the protein-only path is unchanged.
    if bonded_pair_mask is not None:
        dists_mask = dists_mask * (
            1.0 - bonded_pair_mask[..., :, :, None, None].type(fp_type))
    # --- END bonded ligand pairs are not clashes ---

    # Backbone C--N bond between subsequent residues is no clash."""),

 (AF + "/gm/flow/flow.py",
  """            overlap_tolerance_soft=self.cfg.gm.loss.violation.clash_overlap_tolerance,
        )""",
  """            overlap_tolerance_soft=self.cfg.gm.loss.violation.clash_overlap_tolerance,
            bonded_pair_mask=batch.get("bonded_pair_mask"),
        )"""),

 (INFRA + "/pipeline/training.py",
  """        v = fm.calculate_loss(batch, model_out)["violation"]""",
  """        # Bonded ligand pairs are not clashes. The bond list is the one already loaded for
        # the fidelity terms, so this adds no file reading and cannot disagree with it.
        if fidelity is not None and "bonded_pair_mask" not in batch:
            batch["bonded_pair_mask"] = _bonded_pair_mask(batch, fidelity)
        v = fm.calculate_loss(batch, model_out)["violation"]"""),

 (INFRA + "/pipeline/training.py",
  """def ligand_reference(item, feats):""",
  """def _bonded_pair_mask(batch, fidelity):
    \"\"\"[..., N, N] mask, 1 where two tokens are chemically bonded ligand atoms.

    Built from fidelity["token_rows"] (global token index of each ligand atom) and
    fidelity["bond_idx"] (pairs of LOCAL ligand atom indices), so it is correct by the same
    alignment check ligand_reference already enforces.
    \"\"\"
    import torch
    rows = fidelity["token_rows"]
    bond_idx = fidelity["bond_idx"]
    ref = batch["seq_mask"]
    n = ref.shape[-1]
    m = ref.new_zeros(ref.shape[:-1] + (n, n))
    if len(bond_idx) == 0:
        return m
    gi = rows[bond_idx[:, 0].to(rows.device)].to(m.device)
    gj = rows[bond_idx[:, 1].to(rows.device)].to(m.device)
    m[..., gi, gj] = 1.0
    m[..., gj, gi] = 1.0
    return m


def ligand_reference(item, feats):"""),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revert", action="store_true")
    a = ap.parse_args()
    changed = 0
    for path, old, new in EDITS:
        src = open(path).read()
        frm, to = (new, old) if a.revert else (old, new)
        # Each replacement keeps its anchor text and adds code around it, so "old text present"
        # does not mean "not yet patched". Decide from whether the NEW text is present.
        already = (new not in src) if a.revert else (new in src)
        if already:
            print("already in target state:", os.path.basename(path)); continue
        if src.count(frm) != 1:
            print("ANCHOR MATCHED %d TIMES in %s -- refusing" % (src.count(frm), path),
                  file=sys.stderr)
            return 2
        open(path, "w").write(src.replace(frm, to)); changed += 1
        print(("reverted " if a.revert else "patched ") + path)
    print("edits applied:", changed)
    return 0


if __name__ == "__main__":
    sys.exit(main())

