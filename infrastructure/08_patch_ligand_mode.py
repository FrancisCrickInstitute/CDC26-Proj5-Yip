#!/usr/bin/env python
"""Let the sampler hold the input ligand conformer rigid instead of co-generating it.

WHY THIS EXISTS. AtomFlow co-generates the ligand conformer alongside the protein. For a
flexible ligand that is the right thing to do. For a rigid cofactor it is not: haem's internal
geometry is physically invariant -- Fe-N at 2.06 A, a porphyrin core flat to ~0.02 A -- so there
is nothing to predict, and co-generating it only creates the opportunity to get it wrong. Our
baseline got it badly wrong: bonds crushed to 0.595 A and stretched to 3.057 A against an input
range of 1.249-2.065 A, the core buckled to 0.619 A, Fe-N out at 2.55-3.06 A.

WHAT IT CHANGES. sample() sets diffused_mask = seq_mask for every token, so fixed_mask is all
zeros and nothing is held. The frame update is

    rigids_pred = final_rigids * (1 - fixed_mask) + rigids_0 * fixed_mask

so setting fixed_mask = 1 on molecule tokens substitutes the INPUT frames for the predicted ones
at every step: the ligand stays exactly as supplied while the protein is generated around it. The
machinery is already there and is what data_postprocess does for training batches; the sampler
simply never uses it.

WHAT IT DOES NOT CHANGE. This is a change of PROBLEM, not an improvement in the model. It does
not teach the network anything about metal geometry, and it cannot help a ligand whose conformer
is genuinely unknown. It makes internal-geometry failure impossible for rigid cofactors by not
asking for internal geometry at all. Report it as such -- a perfect bond-length score under
--ligand-mode fixed is a tautology, not a result.

Usage:  python 08_patch_ligand_mode.py <path-to-AtomFlow>  [--revert]
"""
import os, sys

TARGET = "atomflow/gm/flow/flow.py"

OLD = """            batch["diffused_mask"] = diffused_mask.to(batch_type)
            batch["fixed_mask"] = ((1 - diffused_mask) * batch["seq_mask"]).to(batch_type)"""
NEW = """            # PATCHED-LIGAND-MODE: hold the supplied ligand conformer rigid when asked.
            # The frame update below substitutes rigids_0 wherever fixed_mask is 1, so marking
            # molecule tokens fixed keeps the ligand exactly as supplied and generates the
            # protein around it. Default is unchanged (nothing fixed, ligand co-generated).
            if getattr(self, "ligand_mode", "diffuse") == "fixed":
                diffused_mask = diffused_mask * (~is_mol).to(diffused_mask.dtype)
            batch["diffused_mask"] = diffused_mask.to(batch_type)
            batch["fixed_mask"] = ((1 - diffused_mask) * batch["seq_mask"]).to(batch_type)"""


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    revert = "--revert" in sys.argv
    path = os.path.join(args[0] if args else ".", TARGET)
    src = open(path).read()
    a, b = (NEW, OLD) if revert else (OLD, NEW)
    if b in src:
        print("already in target state")
        return 0
    n = src.count(a)
    if n != 1:
        raise SystemExit(f"expected exactly 1 anchor match, found {n}; {path} is not the "
                         "expected revision and this script will not guess")
    open(path, "w").write(src.replace(a, b))
    # is_mol must already be defined above the anchor, or the patch would raise at runtime.
    final = open(path).read()
    if not revert:
        i_ismol = final.find('is_mol = batch["entity_type"]')
        i_use = final.find('diffused_mask = diffused_mask * (~is_mol)')
        assert 0 < i_ismol < i_use, "is_mol is not defined before the patched line"
        print("patched; verified is_mol is in scope")
    else:
        print("reverted")
    return 0


if __name__ == "__main__":
    sys.exit(main())

