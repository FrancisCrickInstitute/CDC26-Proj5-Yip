#!/usr/bin/env python3
"""How many Stage 2 sites have a chain id that PDB format cannot represent?

PDB stores the chain id in a single column (22); mmCIF's auth_asym_id may be longer.
gemmi truncates on write, so a site whose primary_chain is e.g. '3g' ends up as 'g' in the
converted file while the index still asks for '3g' -- the protein entity then comes back
empty and the record dies deep inside process_data as
`IndexError: index 0 is out of bounds for axis 0 with size 0`.
"""
import pandas as pd

ROOT = "/nemo/project/proj-datachallenge/2026/proj5-yip"
d = pd.read_csv(f"{ROOT}/data/processed/finetune/manifest.csv", low_memory=False)
sel = d[d.tier.isin(["B", "C", "D"]) & d.split.isin(["train", "val"])
        & (d.fits_512 == True) & (d.lig_complete == True)          # noqa: E712
        & (d.resolution > 0) & (d.resolution <= 3.0)]

pc = sel.primary_chain.astype(str)
multi = sel[pc.str.len() > 1]
print(f"Stage 2 pool: {len(sel)} sites")
print(f"  primary_chain > 1 char : {len(multi)}  ({100 * len(multi) / len(sel):.2f}%)")
print(f"  distinct such ids      : {sorted(set(multi.primary_chain.astype(str)))[:15]}")
print(f"  by split               : {multi.split.value_counts().to_dict()}")
print(f"  by tier                : {multi.tier.value_counts().to_dict()}")

rc = sel.receptor_chains.astype(str)
any_multi = sel[rc.apply(lambda s: any(len(c.strip()) > 1 for c in s.split(",")))]
print(f"  ANY receptor chain > 1 char: {len(any_multi)} "
      f"({100 * len(any_multi) / len(sel):.2f}%)")

# Does a single-char id collide with another kept chain after truncation?
def collides(row):
    chains = [c.strip() for c in str(row.receptor_chains).split(",") if c.strip()]
    trunc = [c[-1] for c in chains]
    return len(set(trunc)) != len(trunc)

coll = sel[sel.apply(collides, axis=1)]
print(f"  truncation would COLLIDE two kept chains: {len(coll)}")
