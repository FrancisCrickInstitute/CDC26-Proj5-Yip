#!/usr/bin/env python3
"""Does the chain-renaming fix repair the sites that PDB truncation broke?

Checks the known failure 9fq7_HEM (primary_chain '3g' -> written as 'g', so the index asked
for a chain the file did not contain) plus a sample of other multi-character-chain sites,
including ones where two kept chains would truncate onto the same letter.
"""
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/nemo/project/proj-datachallenge/2026/proj5-yip/pg")
from stage2_build_index import cif_gz_to_pdb, resolve  # noqa: E402

ROOT = Path("/nemo/project/proj-datachallenge/2026/proj5-yip")
man = pd.read_csv(ROOT / "data/processed/finetune/manifest.csv",
                  low_memory=False).set_index("site_id")

sel = man[man.tier.isin(["B", "C", "D"]) & man.split.isin(["train", "val"])
          & (man.fits_512 == True) & (man.lig_complete == True)      # noqa: E712
          & (man.resolution > 0) & (man.resolution <= 3.0)]
multi = sel[sel.primary_chain.astype(str).str.len() > 1]

sites = ["9fq7_HEM"] + [s for s in multi.index[:6] if s != "9fq7_HEM"]
tmp = Path(tempfile.mkdtemp())
ok = bad = 0
for sid in sites:
    row = man.loc[sid]
    keep = {c.strip() for c in str(row.receptor_chains).split(",") if c.strip()}
    dst = tmp / f"{sid}.pdb"
    try:
        n_res, cmap = cif_gz_to_pdb(resolve(str(row.protein_path)), dst, keep)
    except Exception as e:                                            # noqa: BLE001
        print(f"{sid:12s} CONVERSION FAILED: {type(e).__name__}: {e}")
        bad += 1
        continue
    written = sorted({l[21] for l in dst.read_text().splitlines() if l.startswith("ATOM")})
    prim = str(row.primary_chain)
    mapped = cmap.get(prim)
    good = mapped is not None and mapped in written
    print(f"{sid:12s} keep={sorted(keep)} map={cmap} primary {prim!r}->{mapped!r} "
          f"in_file={written} residues={n_res}  {'OK' if good else 'STILL BROKEN'}")
    ok += good
    bad += not good

print(f"\n{ok} fixed, {bad} still broken, of {len(sites)} tested")
sys.exit(1 if bad else 0)
