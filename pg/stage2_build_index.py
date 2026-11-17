#!/usr/bin/env python3
"""Build the Stage 2 dataset: metal-generic protein-ligand fine-tuning on tiers B/C/D.

Stage 2 trains full pocket + ligand co-diffusion. Tier A (organometallic) is deliberately
NOT here: it is the test set, and `split == 'train'` already excludes everything homologous
to it. Verified consequence of that choice -- 23 PDBbind rows carry organometallic ligands
and every one of them is a Tier A crystal (19 test, 4 val); they are `train` under
`split_no_exclusion`, which is why that column must never be used for this. Tier A is
therefore reported as a zero-shot transfer result, not a fine-tuned one.

What the pool actually contains: tiers B (carbonyl/cyanide/carbide), C (coordination
complexes) and D (inorganic clusters) -- and ZERO organyl metal-carbon bonds. Measured over
the CCD bond graph: Tier A has 944 organyl M-C, Tier B 0 (its 1,643 M-C bonds are all
CO/CN/carbide), C and D 0. So this is a metal-GENERIC fine-tune. It teaches coordination
geometry, not the eta^n / M-aryl chemistry Tier A is made of.

Two conversions are unavoidable:

  * The manifest stores proteins as `.cif.gz`, but AtomFlow's `AllAtomDataPipeline.process_pdb`
    does a plain-text `open()` and parses PDB records. Every protein is converted with gemmi.
    PDB is a cramped format (5-digit serials, 1-char chain ids), so conversions that cannot be
    represented are counted and dropped rather than silently truncated.
  * `resolution == -1.0` is an undocumented sentinel in this manifest (183 rows). Because
    `-1.0 <= 3.0` is True it passes the loader's own "clean" filter, so this script uses
    `0 < resolution <= 3.0` and reports how many rows that removes.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import warnings
from collections import Counter
from pathlib import Path

import gemmi
import pandas as pd

ROOT = Path("/nemo/project/proj-datachallenge/2026/proj5-yip")
DATA = ROOT / "data"
MANIFEST = DATA / "processed/finetune/manifest.csv"


def resolve(rel: str) -> Path:
    for base in (DATA, ROOT, DATA / "processed"):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(rel)


#: single-character chain ids that PDB can actually hold (column 22)
PDB_CHAIN_ALPHABET = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789")


def cif_gz_to_pdb(src: Path, dst: Path,
                  keep_chains: set[str] | None) -> tuple[int, dict[str, str]]:
    """Convert one gzipped mmCIF to plain PDB, keeping only `keep_chains`.

    Returns (residues written, {original chain id -> written chain id}).

    Chains are RENAMED to unique single characters. PDB stores the chain id in one column,
    while mmCIF auth_asym_id may be longer ('3g', '1A', '10'), so gemmi truncates on write.
    Measured over the Stage 2 pool: 101 of 6,414 sites (1.57%) have a multi-character
    primary_chain, and for 12 of them truncation would map two DIFFERENT kept chains onto
    the same letter -- silently merging them into one chain with no error at all. The
    truncation also broke the index, which kept asking for '3g' in a file that now said
    'g', producing an empty protein entity. Renaming fixes both, and the returned mapping
    is what the index must store.
    """
    with gzip.open(src, "rt", encoding="utf-8", errors="replace") as fh:
        doc = gemmi.cif.read_string(fh.read())
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    st.remove_ligands_and_waters()        # the ligand comes from the .sdf, not the protein
    if len(st) > 1:
        del st[1:]                        # first model only
    if keep_chains:
        for model in st:
            for ch in [c.name for c in model]:
                if ch not in keep_chains:
                    model.remove_chain(ch)
    st.setup_entities()

    mapping: dict[str, str] = {}
    for model in st:
        if len(model) > len(PDB_CHAIN_ALPHABET):
            raise ValueError(f"{len(model)} chains exceeds what PDB can label")
        for k, ch in enumerate(model):
            mapping[ch.name] = PDB_CHAIN_ALPHABET[k]
        for ch in model:
            ch.name = mapping[ch.name]
        break                       # single model only; see `del st[1:]` above
    st.setup_entities()

    n_res = sum(len(ch) for model in st for ch in model)
    if n_res == 0:
        raise ValueError("no residues left after filtering")
    st.write_pdb(str(dst))
    return n_res, mapping


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tiers", default="B,C,D")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--require-contacts", action="store_true",
                    help="drop sites whose metal has no protein contact at all; they carry "
                         "no coordination signal for a coordination-focused fine-tune")
    ap.add_argument("--all-chains", action="store_true",
                    help="keep every chain instead of only `receptor_chains`")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    out = Path(args.out_dir)
    struct_root = out / "structures"
    struct_root.mkdir(parents=True, exist_ok=True)
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]

    df = pd.read_csv(MANIFEST, low_memory=False)
    print(f"manifest rows: {len(df)}", flush=True)

    base = df[df.tier.isin(tiers) & (df.fits_512 == True) & (df.lig_complete == True)]  # noqa: E712
    loose = base[base.resolution <= 3.0]
    strict = base[(base.resolution > 0) & (base.resolution <= 3.0)]
    print(f"tiers {tiers}: {len(base)} rows; resolution<=3.0 -> {len(loose)}; "
          f"0<resolution<=3.0 -> {len(strict)} "
          f"(dropped {len(loose) - len(strict)} sentinel rows)", flush=True)

    if args.require_contacts and "metal_protein_contacts" in strict.columns:
        before = len(strict)
        strict = strict[strict.metal_protein_contacts > 0]
        print(f"require-contacts: {before} -> {len(strict)}", flush=True)
    if args.max_tokens and "n_tokens" in strict.columns:
        strict = strict[strict.n_tokens <= args.max_tokens]

    counts = {}
    index: dict[str, list] = {"train": [], "val": []}
    failures: Counter = Counter()

    for split_name in ("train", "val"):
        sub = strict[strict.split == split_name]
        if args.limit:
            sub = sub.head(args.limit)
        counts[split_name] = dict(
            rows=len(sub), clusters=int(sub.cluster.nunique()) if "cluster" in sub else -1,
            tiers=sub.tier.value_counts().to_dict())
        print(f"\n{split_name}: {len(sub)} rows, "
              f"{counts[split_name]['clusters']} clusters, {counts[split_name]['tiers']}",
              flush=True)

        for n, (_, row) in enumerate(sub.iterrows(), 1):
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
            if not args.all_chains and isinstance(row.get("receptor_chains"), str):
                keep = {c.strip() for c in row["receptor_chains"].split(",") if c.strip()}

            dest.mkdir(parents=True, exist_ok=True)
            try:
                _, chain_map = cif_gz_to_pdb(src_prot, dest / "protein.pdb", keep)
            except Exception as e:                               # noqa: BLE001
                failures[f"{split_name}:cif2pdb:{type(e).__name__}"] += 1
                shutil.rmtree(dest, ignore_errors=True)
                continue
            shutil.copyfile(src_lig, dest / "ligand.sdf")

            # The index must name the chain AS WRITTEN, not as the manifest spells it.
            prim = row.get("primary_chain")
            prim = prim if isinstance(prim, str) else None
            mapped = chain_map.get(prim) if prim else None
            if prim and mapped is None:
                failures[f"{split_name}:primary_chain_not_kept"] += 1
                shutil.rmtree(dest, ignore_errors=True)
                continue

            index[split_name].append({
                "name": sid,
                "protein_pdb": f"structures/{sid}/protein.pdb",
                "ligand_path": f"structures/{sid}/ligand.sdf",
                "chain_id": mapped,
                "chain_id_original": prim,
                "resolution": float(row.resolution),
                "tier": str(row.tier),
                "cluster": str(row.get("cluster", "")),
                "sample_weight": float(row.get("sample_weight", 1.0)),
            })
            if n % 500 == 0:
                print(f"  {split_name}: {n}/{len(sub)} converted", flush=True)

        p = out / f"stage2_{split_name}.json"
        p.write_text(json.dumps(index[split_name], indent=1))
        print(f"  wrote {len(index[split_name])} records -> {p}", flush=True)

    # Tier A must not appear anywhere in this dataset.
    for split_name, recs in index.items():
        assert all(r["tier"] != "A" for r in recs), f"Tier A leaked into {split_name}"
    tr_cl = {r["cluster"] for r in index["train"]}
    va_cl = {r["cluster"] for r in index["val"]}
    print(f"\ntrain/val cluster overlap: {len(tr_cl & va_cl)} "
          f"(train {len(tr_cl)}, val {len(va_cl)})", flush=True)
    print(f"failures: {dict(failures)}", flush=True)
    (out / "stage2_summary.json").write_text(json.dumps(
        {"counts": counts, "written": {k: len(v) for k, v in index.items()},
         "failures": dict(failures),
         "cluster_overlap": len(tr_cl & va_cl)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
