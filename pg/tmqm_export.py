#!/usr/bin/env python3
"""Materialise tmQM complexes as .xyz files plus train/val index JSONs for Stage 1.

Stage 1 warms up ONLY the new organometallic input columns on isolated transition-metal
complexes, with the pair and core stacks frozen, so the embedder sees real organometallic
3D chemistry before any protein-ligand training happens.

tmQM (108,541 CSD complexes, GFN2-xTB geometries) is the right source precisely because it
contains no protein: it cannot leak the Tier A organometallic test set, which every
protein-side option in this package risks.

Split policy: grouped by `stoichiometry` so that the same composition never straddles
train and val. Composition is a weak proxy for similarity -- it does not catch conformers
of different stoichiometry -- but it is the strongest grouping key the parquet offers, and
leaving it ungrouped would put near-duplicates on both sides.

Runs with the pg default env (needs pyarrow); the AtomFlow pipeline runs separately in the
atomflow-ref env, which has no pyarrow. That separation is why this is its own script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

PARQUET = ("/nemo/project/proj-datachallenge/2026/proj5-yip/"
           "data/processed/ligands/tmqm.parquet")


def write_xyz(path: Path, elements, coords, comment: str) -> None:
    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
    if len(xyz) != len(elements):
        raise ValueError(f"{len(xyz)} coords vs {len(elements)} elements")
    if not np.isfinite(xyz).all():
        raise ValueError("non-finite coordinates")
    lines = [str(len(elements)), comment]
    for e, (x, y, z) in zip(elements, xyz):
        lines.append(f"{e:<3s} {x:12.6f} {y:12.6f} {z:12.6f}")
    path.write_text("\n".join(lines) + "\n")


def bucket(key: str, val_frac: float) -> str:
    """Deterministic group assignment: same key always lands on the same side."""
    h = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if h < val_frac else "train"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=PARQUET)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-atoms", type=int, default=160,
                    help="skip complexes above this atom count (one token per atom)")
    ap.add_argument("--min-atoms", type=int, default=4)
    ap.add_argument("--val-frac", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None,
                    help="export at most N. NOTE the parquet is SORTED BY METAL, so a bare "
                         "--limit yields only the first metals alphabetically (Y/Sc/La). "
                         "Combine with --sample for a representative subset.")
    ap.add_argument("--metals", default=None,
                    help="comma-separated metal symbols to keep, e.g. Fe,Ru,Mn")
    ap.add_argument("--sample", type=int, default=None,
                    help="randomly subsample N rows (seeded) BEFORE export, so a partial "
                         "export is not biased by the parquet's metal ordering")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out = Path(args.out_dir)
    struct = out / "structures"
    struct.mkdir(parents=True, exist_ok=True)

    tbl = pq.read_table(args.parquet, columns=[
        "csd_code", "elements", "coords", "n_atoms", "metal",
        "charge", "spin", "stoichiometry"])
    rows = tbl.to_pylist()
    print(f"tmQM rows: {len(rows)}", flush=True)

    if args.metals:
        keep = {m.strip() for m in args.metals.split(",") if m.strip()}
        rows = [r for r in rows if r["metal"] in keep]
        print(f"after --metals {sorted(keep)}: {len(rows)}", flush=True)
    if args.sample and args.sample < len(rows):
        rng = np.random.default_rng(args.seed)
        rows = [rows[i] for i in rng.choice(len(rows), args.sample, replace=False)]
        print(f"after --sample: {len(rows)}", flush=True)

    sizes = np.array([r["n_atoms"] for r in rows])
    print("n_atoms percentiles: " + ", ".join(
        f"p{p}={int(np.percentile(sizes, p))}" for p in (50, 75, 90, 95, 99)), flush=True)
    print(f"within [{args.min_atoms}, {args.max_atoms}]: "
          f"{int(((sizes >= args.min_atoms) & (sizes <= args.max_atoms)).sum())}", flush=True)

    index = {"train": [], "val": []}
    skipped: Counter = Counter()
    metals: Counter = Counter()

    for r in rows:
        if args.limit and sum(len(v) for v in index.values()) >= args.limit:
            break
        n = int(r["n_atoms"])
        if not (args.min_atoms <= n <= args.max_atoms):
            skipped["size"] += 1
            continue
        name = r["csd_code"]
        # Shard by the first two characters of the CSD code: ~108k files in a single
        # directory makes listing and metadata operations painful on shared storage.
        shard = name[:2].upper()
        rel = f"structures/{shard}/{name}.xyz"
        try:
            dest = struct / shard
            dest.mkdir(exist_ok=True)
            write_xyz(dest / f"{name}.xyz", r["elements"], r["coords"],
                      f"tmQM {name} metal={r['metal']} q={r['charge']} s={r['spin']}")
        except Exception as e:                                   # noqa: BLE001
            skipped[f"bad:{type(e).__name__}"] += 1
            continue
        split = bucket(str(r["stoichiometry"]), args.val_frac)
        index[split].append({
            "name": name,
            "ligand_path": rel,
            "metal": r["metal"],
            "charge": int(r["charge"]),
            "spin": int(r["spin"]),
            "n_atoms": n,
        })
        metals[r["metal"]] += 1

    for split, recs in index.items():
        p = out / f"tmqm_{split}.json"
        p.write_text(json.dumps(recs, indent=1))
        print(f"{split}: {len(recs)} complexes -> {p}", flush=True)

    print(f"skipped: {dict(skipped)}", flush=True)
    print(f"distinct metals: {len(metals)}; top 12: {metals.most_common(12)}", flush=True)

    # a composition must never appear on both sides
    tr = {r["name"] for r in index["train"]}
    va = {r["name"] for r in index["val"]}
    assert not (tr & va), "name appears in both splits"
    print(f"disjoint: train {len(tr)}, val {len(va)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
