#!/usr/bin/env python3
"""Does geometric bond perception add anything to the ligands we already load?

Decision this answers: whether it is worth vendoring the bond-perception half of
convert_to_mol2.py into the feature pipeline (which would force a FEATURE_VERSION bump
and a full cache rebuild). If the ligands' .sdf connection tables already carry
everything, the integration buys nothing and should not happen.

For each ligand we compare three views of the SAME molecule:

  sdf        the bonds RDKit reads from the data package .sdf, typed the way
             features.ligand_bond_features types them (metal-involving -> coordination,
             everything else -> covalent). This is what the model sees TODAY.
  sdf+hapt   those same bonds, with classify_haptic_bonds() applied. Hapticity that is
             already derivable for free, without perceiving a single new bond.
  perceived  perceive_missing_bonds() over the 3D coordinates, which may ADD bonds the
             .sdf never declared, then classify_haptic_bonds().

LIGAND ATOMS ONLY. The protein is never passed in. Metal-protein coordination is a
training TARGET (data.build_item -> metal_res_dist, flow.coordination_loss), not an
input: at generation time the protein is what is being designed, so conditioning on it
would leak the answer. Perceiving bonds across a protein+ligand atom set would do exactly
that silently, which is why this script does not offer the option.

Hydrogens: data.load_ligand strips them, so M-H hydride perception cannot fire here. That
is consistent with the pipeline, but it means this diagnostic says nothing about hydrides.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PG = Path(__file__).resolve().parent
sys.path.insert(0, str(PG))
sys.path.insert(0, str(PG / "vendor"))

import convert_to_mol2 as C  # noqa: E402  (vendored, from pg/vendor)
from atomflow import data as D  # noqa: E402
from rdkit import Chem  # noqa: E402

BOND_TYPE_STR = {
    Chem.BondType.SINGLE: "1",
    Chem.BondType.DOUBLE: "2",
    Chem.BondType.TRIPLE: "3",
    Chem.BondType.AROMATIC: "ar",
    Chem.BondType.DATIVE: "1",
}


def is_metal_sym(sym: str) -> bool:
    return sym.upper() in C.METAL_ELEMENTS


def rdkit_to_moldata(mol: Chem.Mol, pos: np.ndarray, name: str) -> C.MoleculeData:
    """RDKit mol (0-based) -> the vendored MoleculeData (1-based indices).

    Every atom is one HETATM of a single residue so that perceive_missing_bonds' polymer
    heuristics (same_res / both_polymer_same_chain) admit all intra-ligand pairs.
    """
    atoms = []
    for i, a in enumerate(mol.GetAtoms()):
        q = float(a.GetFormalCharge())
        atoms.append(C.MolAtom(
            index=i + 1, orig_serial=i + 1,
            name=f"{a.GetSymbol()}{i + 1}",
            element=a.GetSymbol().upper(),
            x=float(pos[i][0]), y=float(pos[i][1]), z=float(pos[i][2]),
            res_name="UNL", res_seq=1, chain_id="A", is_hetatm=True,
            charge=q, has_explicit_charge=(q != 0.0),
        ))
    bonds = []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        mi = is_metal_sym(mol.GetAtomWithIdx(i).GetSymbol())
        mj = is_metal_sym(mol.GetAtomWithIdx(j).GetSymbol())
        kind = "metal_metal" if (mi and mj) else ("metal_sigma" if (mi or mj) else "covalent")
        bonds.append(C.MolBond(a1=i + 1, a2=j + 1,
                               bond_type=BOND_TYPE_STR.get(b.GetBondType(), "1"),
                               bond_kind=kind))
    return C.MoleculeData(name=name, atoms=atoms, bonds=bonds)


def bond_key(b: C.MolBond) -> tuple[int, int]:
    return (min(b.a1, b.a2), max(b.a1, b.a2))


def is_mc_bond(md: C.MoleculeData, b: C.MolBond) -> bool:
    """Metal-carbon: the bond that defines Tier A."""
    u, v = md.atoms[b.a1 - 1], md.atoms[b.a2 - 1]
    e = {u.element.upper(), v.element.upper()}
    return "C" in e and (u.is_metal or v.is_metal) and not (u.is_metal and v.is_metal)


def analyse(mol: Chem.Mol, pos: np.ndarray, name: str, cutoff: float) -> dict:
    # --- what the model sees today
    md_sdf = rdkit_to_moldata(mol, pos, name)
    sdf_keys = {bond_key(b) for b in md_sdf.bonds}
    n_metals = sum(1 for a in md_sdf.atoms if a.is_metal)
    n_mc_sdf = sum(1 for b in md_sdf.bonds if is_mc_bond(md_sdf, b))

    # aromaticity actually present on the unsanitised mol
    arom_atom = any(a.GetIsAromatic() for a in mol.GetAtoms())
    arom_bond = any(b.GetBondType() == Chem.BondType.AROMATIC for b in mol.GetBonds())

    # --- hapticity from existing bonds alone (no perception)
    md_h = rdkit_to_moldata(mol, pos, name)
    C.classify_haptic_bonds(md_h)
    n_hapt_free = sum(1 for b in md_h.bonds if b.bond_kind == "metal_haptic")

    # --- full geometric perception (calls classify_haptic_bonds itself)
    md_p = rdkit_to_moldata(mol, pos, name)
    C.perceive_missing_bonds(md_p, metal_cutoff=cutoff)
    new = [b for b in md_p.bonds if bond_key(b) not in sdf_keys]
    n_hapt_full = sum(1 for b in md_p.bonds if b.bond_kind == "metal_haptic")

    # --- planar aromatic ring perception on the perceived covalent framework
    adj: dict[int, list[C.MolBond]] = {a.index: [] for a in md_p.atoms}
    for b in md_p.bonds:
        if b.bond_kind == "covalent":
            adj[b.a1].append(b)
            adj[b.a2].append(b)
    arom_atoms, _ = C.detect_planar_aromatic_rings(md_p.atoms, adj)

    return dict(
        name=name,
        n_atoms=len(md_p.atoms), n_metals=n_metals,
        n_bonds_sdf=len(md_sdf.bonds), n_bonds_perceived=len(md_p.bonds),
        n_new=len(new),
        n_new_metal=sum(1 for b in new if b.bond_kind != "covalent"),
        n_new_mc=sum(1 for b in new if is_mc_bond(md_p, b)),
        n_mc_sdf=n_mc_sdf,
        n_mc_perceived=sum(1 for b in md_p.bonds if is_mc_bond(md_p, b)),
        n_haptic_free=n_hapt_free, n_haptic_perceived=n_hapt_full,
        n_metal_metal=sum(1 for b in md_p.bonds if b.bond_kind == "metal_metal"),
        arom_flag_sdf=bool(arom_atom or arom_bond),
        n_planar_arom_atoms=len(arom_atoms),
    )


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {"n_ligands": 0}
    frac = lambda f: round(100.0 * sum(1 for r in rows if f(r)) / n, 1)  # noqa: E731
    return {
        "n_ligands": n,
        "n_with_metal": sum(1 for r in rows if r["n_metals"] > 0),
        "pct_gaining_any_bond": frac(lambda r: r["n_new"] > 0),
        "pct_gaining_metal_bond": frac(lambda r: r["n_new_metal"] > 0),
        "pct_gaining_MC_bond": frac(lambda r: r["n_new_mc"] > 0),
        "pct_haptic_free": frac(lambda r: r["n_haptic_free"] > 0),
        "pct_haptic_perceived": frac(lambda r: r["n_haptic_perceived"] > 0),
        "pct_metal_metal": frac(lambda r: r["n_metal_metal"] > 0),
        "pct_with_aromatic_flag_in_sdf": frac(lambda r: r["arom_flag_sdf"]),
        "pct_with_planar_arom_ring": frac(lambda r: r["n_planar_arom_atoms"] > 0),
        "total_MC_bonds_sdf": sum(r["n_mc_sdf"] for r in rows),
        "total_MC_bonds_perceived": sum(r["n_mc_perceived"] for r in rows),
        "mean_new_bonds": round(float(np.mean([r["n_new"] for r in rows])), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="finetune", choices=["finetune", "pdbbind"])
    ap.add_argument("--per-group", type=int, default=400,
                    help="max ligands sampled per tier (deterministic)")
    ap.add_argument("--cutoff", type=float, default=2.8,
                    help="metal_cutoff passed to perceive_missing_bonds")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    src = D.SOURCES[args.source]
    df = pd.read_csv(src.manifest, low_memory=False)
    group_col = "tier" if "tier" in df.columns else None
    print(f"{args.source}: {len(df)} manifest rows"
          f"{'; tiers ' + str(sorted(df['tier'].dropna().unique())) if group_col else ''}",
          flush=True)

    groups = (sorted(df[group_col].dropna().unique()) if group_col else ["all"])
    per_group: dict[str, list[dict]] = {}
    failures: dict[str, int] = defaultdict(int)

    for g in groups:
        sub = df if group_col is None else df[df[group_col] == g]
        if len(sub) > args.per_group:
            sub = sub.sample(args.per_group, random_state=args.seed)
        rows = []
        for _, row in sub.iterrows():
            rel = row.get(src.ligand_col)
            if not isinstance(rel, str) or not rel:
                failures[f"{g}:no_path"] += 1
                continue
            try:
                path = D.resolve_path(rel)
            except FileNotFoundError:
                failures[f"{g}:missing_file"] += 1
                continue
            got = D.load_ligand(path)
            if got is None:
                failures[f"{g}:unparsable"] += 1
                continue
            mol, pos = got
            try:
                rows.append(analyse(mol, pos, str(row[src.id_col]), args.cutoff))
            except Exception as e:
                failures[f"{g}:{type(e).__name__}"] += 1
        per_group[str(g)] = rows
        s = summarise(rows)
        print(f"\n--- tier {g} ---", flush=True)
        for k, v in s.items():
            print(f"  {k:32s} {v}", flush=True)

    print("\n=== verdict ===", flush=True)
    for g, rows in per_group.items():
        s = summarise(rows)
        if not s["n_ligands"]:
            continue
        print(f"tier {g:>4s}: {s['pct_gaining_MC_bond']:5.1f}% gain an M-C bond | "
              f"{s['pct_haptic_perceived']:5.1f}% have haptic coordination | "
              f"{s['pct_with_aromatic_flag_in_sdf']:5.1f}% carry an aromatic flag today",
              flush=True)
    if failures:
        print(f"\nfailures: {dict(failures)}", flush=True)

    out = {"source": args.source, "cutoff": args.cutoff, "per_group_n": args.per_group,
           "summary": {g: summarise(r) for g, r in per_group.items()},
           "failures": dict(failures),
           "per_ligand": {g: r for g, r in per_group.items()}}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
