#!/usr/bin/env python
"""Format study: what survives a round trip through AtomFlow's own ligand loader?

Controlled comparison - the SAME pdbbind ligand is read from its shipped .sdf and .mol2,
and from .pdb / .xyz written out of the .sdf. Everything goes through
molecule_processing.mol_from_file, i.e. the loader AtomFlow actually uses, then through the
four feature stages. Reports what each format retains, not what it could retain in theory.
"""
import csv, os, sys, collections
AF = "/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow"
sys.path.insert(0, os.path.join(AF, "atomflow"))
os.chdir(AF)
D = "/nemo/project/proj-datachallenge/2026/proj5-yip/data"

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from entity.molecule_processing import (
    mol_from_file, mol_extra_featurizer, mol_pair_featurizer, mol_make_fape_frame_idx)

METALS = {"ZN","FE","MG","CA","MN","CU","NI","CO","MO","W","V","CD","HG","PB","PT","PD",
          "RU","RH","NA","K","SE","AS"}


def describe(mol):
    if mol is None:
        return None
    bt = collections.Counter(str(b.GetBondType()) for b in mol.GetBonds())
    els = collections.Counter(a.GetSymbol().upper() for a in mol.GetAtoms())
    metals = {e: n for e, n in els.items() if e in METALS}
    # bonds that involve a metal atom at either end
    mb = sum(1 for b in mol.GetBonds()
             if b.GetBeginAtom().GetSymbol().upper() in METALS
             or b.GetEndAtom().GetSymbol().upper() in METALS)
    return {"atoms": mol.GetNumAtoms(), "bonds": mol.GetNumBonds(),
            "charge": sum(a.GetFormalCharge() for a in mol.GetAtoms()),
            "metals": metals, "metal_bonds": mb, "bond_types": dict(bt)}


def stages(mol):
    out = []
    for name, fn in (("extra", mol_extra_featurizer), ("pair", mol_pair_featurizer),
                     ("frames", mol_make_fape_frame_idx)):
        try:
            fn(mol); out.append(name + "=ok")
        except Exception as e:
            out.append(f"{name}={type(e).__name__}")
    return ",".join(out)


def try_load(path):
    try:
        return mol_from_file(path, sanitize=True, calc_charges=False, remove_hs=True), None
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:60]}"


def main():
    rows = list(csv.DictReader(open(f"{D}/processed/pretrain/pdbbind.csv")))
    cands = [r for r in rows if r.get("has_metal", "").strip().lower() in ("true", "1")]
    print(f"pdbbind entries flagged has_metal: {len(cands)}")

    picked = []
    for r in cands:
        base = os.path.join(D, os.path.dirname(r["ligand_path"]))
        sdf = os.path.join(D, r["ligand_path"])
        mol2 = sdf.replace("_ligand.sdf", "_ligand.mol2")
        if os.path.isfile(sdf) and os.path.isfile(mol2):
            picked.append((r["pdb"], r.get("ligand_code", "?"), sdf, mol2))
        if len(picked) >= 6:
            break
    print(f"metal entries with BOTH .sdf and .mol2: {len(picked)}\n")

    hdr = (f"{'pdb':<6}{'lig':<5}{'format':<7}{'atoms':>6}{'bonds':>6}{'chg':>5}"
           f"{'Mbond':>6}  {'metals':<14}{'stages':<34}bond types")
    print(hdr); print("-" * len(hdr))
    tmp = "/tmp/fmt_probe"
    os.makedirs(tmp, exist_ok=True)
    for pdb, lig, sdf, mol2 in picked:
        variants = [("sdf", sdf), ("mol2", mol2)]
        # derive pdb and xyz from the sdf with RDKit to test those loader branches
        base = Chem.SDMolSupplier(sdf, sanitize=False, removeHs=False)[0]
        if base is not None:
            p_pdb = os.path.join(tmp, f"{pdb}.pdb")
            open(p_pdb, "w").write(Chem.MolToPDBBlock(base))
            variants.append(("pdb", p_pdb))
            try:
                p_xyz = os.path.join(tmp, f"{pdb}.xyz")
                open(p_xyz, "w").write(Chem.MolToXYZBlock(base))
                variants.append(("xyz", p_xyz))
            except Exception:
                pass
        for fmt, path in variants:
            mol, err = try_load(path)
            d = describe(mol)
            if d is None:
                print(f"{pdb:<6}{lig:<5}{fmt:<7}{'-':>6}{'-':>6}{'-':>5}{'-':>6}  "
                      f"{'-':<14}{(err or 'returned None'):<34}")
                continue
            met = ",".join(f"{k}x{v}" for k, v in sorted(d["metals"].items())) or "none"
            bts = ",".join(f"{k[:4]}:{v}" for k, v in sorted(d["bond_types"].items()))
            print(f"{pdb:<6}{lig:<5}{fmt:<7}{d['atoms']:>6}{d['bonds']:>6}{d['charge']:>5}"
                  f"{d['metal_bonds']:>6}  {met:<14}{stages(mol):<34}{bts}")
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
