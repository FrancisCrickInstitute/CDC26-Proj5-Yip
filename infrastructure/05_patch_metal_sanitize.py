#!/usr/bin/env python
# Let RDKit read metal ligands whose metal-donor bonds are written as plain bonds.
#
# HEM, HEC, B12 and MOS fail at PARSE, not at the bond-type or frame stages:
#   "Explicit valence for atom # 69 O, 2, is greater than permitted"
# A carboxylate/hydroxyl oxygen also bonded to the metal exceeds its permitted valence, so
# strict sanitization rejects the entire molecule and SDMolSupplier returns None. The
# pipeline then calls SanitizeMol(None) and reports a confusing C++ signature error.
#
# Fix: on a None parse, retry with sanitization off and then run the standard partial
# sanitization for metal complexes - everything except SANITIZE_PROPERTIES, which is the
# valence check. Molecules read this way are flagged so the later strict calls are skipped.
#
# Caveat recorded deliberately: with the valence check skipped, RDKit's derived per-atom
# properties (implicit valence, hybridisation, aromaticity) are unreliable for the donor
# atoms. Those are exactly the descriptors that are already near-meaningless for metals, so
# nothing of value is lost - but a molecule read this way is marked, not silently accepted.
#
# No tensor dimension changes. Idempotent; keeps a .orig backup.
import os, shutil, sys

MARK = "PATCHED-METAL-SANITIZE"
FLAG = "_metal_lenient_sanitize"

E1_OLD = (
    "    elif input_file.endswith('.sdf'):\n"
    "        supplier = Chem.SDMolSupplier(input_file, sanitize=sanitize, removeHs=remove_hs)\n"
    "        mol = supplier[0]"
)
E1_NEW = (
    "    elif input_file.endswith('.sdf'):\n"
    "        supplier = Chem.SDMolSupplier(input_file, sanitize=sanitize, removeHs=remove_hs)\n"
    "        mol = supplier[0]\n"
    "        if mol is None and sanitize:\n"
    "            # PATCHED-METAL-SANITIZE: metal-donor bonds written as plain bonds push\n"
    "            # donor atoms over their permitted valence (HEM/HEC/B12/MOS). Retry with\n"
    "            # the valence check disabled rather than discarding the molecule.\n"
    "            from rdkit.Chem import SanitizeFlags as _SF\n"
    "            mol = Chem.SDMolSupplier(input_file, sanitize=False,\n"
    "                                     removeHs=False)[0]\n"
    "            if mol is not None:\n"
    "                Chem.SanitizeMol(mol, sanitizeOps=_SF.SANITIZE_ALL ^\n"
    "                                 _SF.SANITIZE_PROPERTIES)\n"
    "                mol.SetProp('_metal_lenient_sanitize', '1')\n"
    "                logger.warning(\n"
    "                    'lenient sanitization (valence check skipped) for %s; derived '\n"
    "                    'per-atom properties on donor atoms are unreliable', input_file)"
)

E2_OLD = (
    "        if sanitize or calc_charges:\n"
    "            Chem.SanitizeMol(mol)"
)
E2_NEW = (
    "        if (sanitize or calc_charges) and not mol.HasProp('_metal_lenient_sanitize'):\n"
    "            Chem.SanitizeMol(mol)"
)

E3_OLD = (
    "        if remove_hs:\n"
    "            mol = Chem.RemoveHs(mol, sanitize=sanitize)"
)
E3_NEW = (
    "        if remove_hs:\n"
    "            _lenient = mol.HasProp('_metal_lenient_sanitize')\n"
    "            mol = Chem.RemoveHs(mol, sanitize=sanitize and not _lenient)\n"
    "            if _lenient:\n"
    "                mol.SetProp('_metal_lenient_sanitize', '1')\n"
    "                # RemoveHs without sanitization leaves RingInfo uninitialised,\n"
    "                # which mol_extra_featurizer needs (GetRingInfo().NumAtomRings).\n"
    "                # FastFindRings restores it without the valence check.\n"
    "                Chem.FastFindRings(mol)"
)

TARGET = "entity/molecule_processing.py"
EDITS = [(E1_OLD, E1_NEW), (E2_OLD, E2_NEW), (E3_OLD, E3_NEW)]


def main(af_root):
    path = os.path.join(af_root, "atomflow", TARGET)
    src = open(path).read()
    if MARK in src:
        print("already patched: " + TARGET)
        return 0
    for old, new in EDITS:
        n = src.count(old)
        if n != 1:
            print(f"NEEDLE x{n} (want 1) -- refusing to guess:\n  {old[:70]}", file=sys.stderr)
            return 3
        src = src.replace(old, new)
    if not os.path.exists(path + ".sanitize.orig"):
        shutil.copy2(path, path + ".sanitize.orig")
    open(path, "w").write(src)
    for root, dirs, files in os.walk(os.path.join(af_root, "atomflow")):
        if os.path.basename(root) == "__pycache__":
            shutil.rmtree(root, ignore_errors=True)
    print("patched: " + TARGET)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
