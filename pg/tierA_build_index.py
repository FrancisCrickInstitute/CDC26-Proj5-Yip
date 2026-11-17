#!/usr/bin/env python3
"""Build the Tier A (organometallic) zero-shot evaluation set.

Tier A is the held-out TEST chemistry: it never enters Stage 1 or Stage 2 training, and
no checkpoint is selected on it. This builder mirrors stage2_build_index.py exactly, using
the same filters and the same cif->pdb conversion (it imports `cif_gz_to_pdb`, which
carries the chain-id renaming fix), so a Tier A record is processed the same way as the
B/C/D records the models were fine-tuned on. That matters because any difference in
preprocessing would show up as a spurious "transfer" effect.

Filters (identical to Stage 2): fits_512, lig_complete, 0 < resolution <= 3.0 (resolution
-1.0 is an undocumented sentinel), n_tokens <= max_tokens.

Extra per-record metadata is kept for stratified reporting: a_subtype, metals, comp_id,
metal_protein_contacts (about half of Tier A has 0, which means no metal-protein coordination
signal at all).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import warnings
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage2_build_index import MANIFEST, cif_gz_to_pdb, resolve  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--splits", default="test,val")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    out = Path(args.out_dir)
    struct_root = out / "structures"
    struct_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(MANIFEST, low_memory=False)
    a = df[df.tier == "A"]
    print(f"Tier A rows in manifest: {len(a)}; split counts {a.split.value_counts().to_dict()}",
          flush=True)
    base = a[(a.fits_512 == True) & (a.lig_complete == True)]  # noqa: E712
    strict = base[(base.resolution > 0) & (base.resolution <= 3.0)]
    if args.max_tokens:
        strict = strict[strict.n_tokens <= args.max_tokens]
    print(f"after fits_512/lig_complete: {len(base)}; after 0<res<=3 and "
          f"n_tokens<={args.max_tokens}: {len(strict)}", flush=True)

    summary: dict = {"counts": {}, "written": {}, "failures": {}}
    failures: Counter = Counter()
    for split_name in [s.strip() for s in args.splits.split(",") if s.strip()]:
        sub = strict[strict.split == split_name]
        summary["counts"][split_name] = dict(
            rows=len(sub), clusters=int(sub.cluster.nunique()),
            a_subtype=sub.a_subtype.value_counts(dropna=False).to_dict())
        print(f"\n{split_name}: {len(sub)} rows, {sub.cluster.nunique()} clusters, "
              f"subtypes {sub.a_subtype.value_counts(dropna=False).to_dict()}", flush=True)
        recs = []
        for _, row in sub.iterrows():
            sid = str(row.site_id)
            dest = struct_root / sid
            try:
                src_prot = resolve(str(row.protein_path))
                src_lig = resolve(str(row.ligand_path))
            except FileNotFoundError as e:
                failures[f"{split_name}:missing_source"] += 1
                warnings.warn(f"{sid}: {e}")
                continue
            keep = None
            if isinstance(row.get("receptor_chains"), str):
                keep = {c.strip() for c in row["receptor_chains"].split(",") if c.strip()}
            dest.mkdir(parents=True, exist_ok=True)
            try:
                _, chain_map = cif_gz_to_pdb(src_prot, dest / "protein.pdb", keep)
            except Exception as e:                               # noqa: BLE001
                failures[f"{split_name}:cif2pdb:{type(e).__name__}"] += 1
                print(f"  FAIL {sid}: cif2pdb {type(e).__name__}: {e}", flush=True)
                shutil.rmtree(dest, ignore_errors=True)
                continue
            shutil.copyfile(src_lig, dest / "ligand.sdf")
            prim = row.get("primary_chain")
            prim = prim if isinstance(prim, str) else None
            mapped = chain_map.get(prim) if prim else None
            if prim and mapped is None:
                failures[f"{split_name}:primary_chain_not_kept"] += 1
                shutil.rmtree(dest, ignore_errors=True)
                continue
            recs.append({
                "name": sid,
                "protein_pdb": f"structures/{sid}/protein.pdb",
                "ligand_path": f"structures/{sid}/ligand.sdf",
                "chain_id": mapped,
                "chain_id_original": prim,
                "resolution": float(row.resolution),
                "tier": "A",
                "split": split_name,
                "cluster": str(row.cluster),
                "a_subtype": None if pd.isna(row.a_subtype) else str(row.a_subtype),
                "comp_id": str(row.comp_id),
                "metals": str(row.metals),
                "metal_protein_contacts": int(row.metal_protein_contacts),
                "n_tokens": int(row.n_tokens),
            })
        p = out / f"tierA_{split_name}.json"
        p.write_text(json.dumps(recs, indent=1))
        summary["written"][split_name] = len(recs)
        print(f"  wrote {len(recs)} records -> {p}", flush=True)

    summary["failures"] = dict(failures)
    (out / "tierA_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"\nfailures: {dict(failures)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
