#!/usr/bin/env python
"""T0 exit test: can AtomFlow's molecule pipeline ingest metal-containing ligands?

Runs the four stages the data pipeline uses - parse, extra (per-atom) features, pair
(bond) features, FAPE frame indices - on real CCD ligands, and asserts the checkpoint's
pair dimension is unchanged.

Expected before the unblock patch (from plan.md's verified taxonomy):
  bare ions (ZN, MG, CA, FE, ...)  -> IndexError in mol_make_fape_frame_idx
  HEM / HEC / CLA / B12            -> KeyError: BondType.DATIVE in mol_pair_featurizer
  SF4 / FES / MOS / cisplatin      -> already passed (plain SINGLE bonds)
"""
import os, sys, traceback
AF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "AtomFlow_ICLR2026", "AtomFlow")
sys.path.insert(0, os.path.join(AF, "atomflow"))
os.chdir(AF)

from entity import molecule_constants as mc
from entity.molecule_processing import (
    mol_from_file, mol_extra_featurizer, mol_pair_featurizer, mol_make_fape_frame_idx)

LIG_DIR = "/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed/ligands/ccd_metal"
BARE   = ["ZN", "MG", "CA", "FE", "FE2", "MN", "CU", "NI"]
DATIVE = ["HEM", "HEC", "CLA", "B12"]
CONTROL = ["SF4", "FES", "MOS"]


def stage_run(comp):
    path = os.path.join(LIG_DIR, comp + ".sdf")
    if not os.path.isfile(path):
        return {"found": False}
    out = {"found": True}
    try:
        mol = mol_from_file(path, sanitize=True, calc_charges=False, remove_hs=True)
        if mol is None:
            out["parse"] = "None"
            return out
        out["parse"] = "ok"
        out["n_atoms"] = mol.GetNumAtoms()
        out["n_bonds"] = mol.GetNumBonds()
    except Exception as e:
        out["parse"] = f"{type(e).__name__}: {e}"
        return out
    for name, fn in (("extra", mol_extra_featurizer),
                     ("pair", mol_pair_featurizer),
                     ("frames", mol_make_fape_frame_idx)):
        try:
            res = fn(mol)
            if name == "pair":
                out["pair_dim"] = res[0].shape[-1]
            if name == "frames":
                import numpy as np
                self_triples = int(((res[:, 0] == res[:, 1]) & (res[:, 1] == res[:, 2])).sum())
                out["sentinels"] = self_triples
            out[name] = "ok"
        except Exception as e:
            out[name] = f"{type(e).__name__}: {e}"
    return out


def main():
    print(f"pair_feat_num = {mc.pair_feat_num}  (checkpoint requires 5)")
    print(f"bond_types entries = {len(mc.bond_types)}")
    if mc.pair_feat_num != 5:
        print("FATAL: pair dimension changed - the released checkpoint is now invalid")
        return 1

    rows, failures = [], []
    for group, comps in (("bare ion", BARE), ("dative", DATIVE), ("control", CONTROL)):
        for comp in comps:
            r = stage_run(comp)
            rows.append((group, comp, r))
            if not r.get("found"):
                continue
            for st in ("parse", "extra", "pair", "frames"):
                if r.get(st) not in ("ok", None):
                    failures.append(f"{comp}.{st}: {r[st]}")

    hdr = f"{'group':<9} {'lig':<5} {'atoms':>5} {'bonds':>5} {'pairdim':>7} {'sent':>4}  stages"
    print("\n" + hdr); print("-" * len(hdr))
    for group, comp, r in rows:
        if not r.get("found"):
            print(f"{group:<9} {comp:<5} {'-':>5} {'-':>5} {'-':>7} {'-':>4}  (no sdf in CCD set)")
            continue
        stages = ",".join(f"{s}={r.get(s,'-')}" for s in ("parse", "extra", "pair", "frames"))
        print(f"{group:<9} {comp:<5} {r.get('n_atoms','-'):>5} {r.get('n_bonds','-'):>5} "
              f"{r.get('pair_dim','-'):>7} {r.get('sentinels','-'):>4}  {stages}")

    print()
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  -", f)
        return 1
    print("T0 PASSED: every located metal ligand reaches a built feature set")
    return 0


if __name__ == "__main__":
    sys.exit(main())
