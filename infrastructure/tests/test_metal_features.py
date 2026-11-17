#!/usr/bin/env python
"""The one test that matters: do Zn, Mg and Ca stop being identical?

Baseline fact being fixed: in the shipped 80-bit descriptor block the seven common
divalent ions collapse to 5 distinct vectors, with Zn2+/Mg2+/Ca2+ bit-identical.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
AF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "AtomFlow_ICLR2026", "AtomFlow")
sys.path.insert(0, os.path.join(AF, "atomflow"))
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from pipeline.metal_features import (atom_metal_features, mol_metal_features, describe,
                                     METAL_FEAT_DIM, FIELDS)

LIG = "/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed/ligands/ccd_metal"
IONS = ["ZN", "MG", "CA", "FE", "MN", "CU", "NI"]


def main():
    cwd = os.getcwd(); os.chdir(AF)
    from entity.molecule_processing import mol_from_file, mol_extra_featurizer
    fails = []

    print("METAL_FEAT_DIM =", METAL_FEAT_DIM, "\nfields:", ", ".join(FIELDS), "\n")

    # --- baseline: the shipped 80-bit block ---
    base, new = {}, {}
    for ion in IONS:
        p = os.path.join(LIG, ion + ".sdf")
        if not os.path.isfile(p):
            continue
        mol = mol_from_file(p, sanitize=True, calc_charges=False, remove_hs=True)
        base[ion] = tuple(mol_extra_featurizer(mol)[0].tolist())
        new[ion] = tuple(np.concatenate([mol_extra_featurizer(mol)[0],
                                         mol_metal_features(mol)[0]]).tolist())
    os.chdir(cwd)

    print("distinct vectors across %d divalent/common ions:" % len(base))
    print("  shipped 80-bit block      : %d" % len(set(base.values())))
    print("  with metal block appended : %d" % len(set(new.values())))
    if len(set(base.values())) >= len(base):
        fails.append("baseline unexpectedly already distinguishes all ions")
    if len(set(new.values())) != len(new):
        fails.append("metal block does NOT make all ions distinct")

    trio = [i for i in ("ZN", "MG", "CA") if i in base]
    print("\nZn / Mg / Ca specifically:")
    print("  identical under shipped block : %s" % (len({base[i] for i in trio}) == 1))
    print("  distinct with metal block     : %s" % (len({new[i] for i in trio}) == len(trio)))
    if len({base[i] for i in trio}) != 1:
        fails.append("expected Zn/Mg/Ca identical in the baseline, they were not")
    if len({new[i] for i in trio}) != len(trio):
        fails.append("Zn/Mg/Ca still not distinct after adding the metal block")

    print("\nwhat the block actually says:")
    for ion in trio:
        print("  %-3s %s" % (ion, describe(atom_metal_features(ion, 2, 0))))

    # non-metals must stay essentially empty so organics are unaffected
    c = atom_metal_features("C", 0, 3)
    nz = {k for k, v in zip(FIELDS, c) if v != 0}
    print("\ncarbon non-zero fields:", sorted(nz))
    if "is_metal" in nz:
        fails.append("carbon was flagged as a metal")

    # oxidation state must never be invented
    v_noox = atom_metal_features("FE", 3, 0)
    v_ox = atom_metal_features("FE", 3, 0, oxidation_state=3)
    ki = FIELDS.index("oxidation_state_known")
    print("oxidation_state_known: without %g, with %g" % (v_noox[ki], v_ox[ki]))
    if v_noox[ki] != 0.0 or v_ox[ki] != 1.0:
        fails.append("oxidation state handling is wrong")

    print()
    if fails:
        print("FAILURES:"); [print("  -", f) for f in fails]; return 1
    print("METAL FEATURE TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
