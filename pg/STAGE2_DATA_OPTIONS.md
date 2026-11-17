# Stage 2 training data for an organometallic fine-tune — options and verdict

Question: what in the proj5-yip package can serve as **Stage 2 training data** (protein +
organometallic ligand, co-diffused) that is **not Tier A and not homologous to Tier A**?

Companion to `pg/DATA_INVENTORY.md` (authoritative for counts). Everything new here is measured by
`pg/stage2_scan.py` (job 63899613) and `pg/stage2_scan2.py` (job 63899662); logs in
`pg/logs/stage2_scan*.out`, machine-readable results in `pg/runs/stage2_scan*.json`.

---

## Verdict first

**There is no usable protein–organometallic training pool in this package.** Measured:

| Candidate pool | Protein–organometallic? | Rows | Clusters | Usable for Stage 2? |
|---|---|---|---|---|
| Tier A | **yes** (944 M–C organyl) | 252 | 60 | **No** — it is the test/val set |
| Tier B | **no** (0 M–C organyl) | 343 train | 14 usable | Yes, but it is M–CO/CN chemistry, not organometallic |
| Tier C / D | no (0 M–C perceived) | 6,289 usable train | 639 | Yes, but no M–C at all |
| PDBbind organometallic rows | **yes** | 23 | 9 | **No** — all 23 are Tier A PDB entries |
| CCD organometallic ligands not in any site | ligand only | 57 | — | No protein, ligand-side only |

The realistic maximum Stage 2 set that excludes Tier A **and its homologs** is
**6,444 sites in 646 clusters (Tier B+C+D, `split == 'train'`, usable)**, of which **zero contain a
metal–carbon(organyl) bond**. Stage 2 as specified — protein pocket + *organometallic* ligand
co-diffusion — **cannot be trained from this package without either re-splitting Tier A or bringing
in data from outside it.** See §6 for the three ways out.

---

## 1. What actually separates Tier A from Tier B

The rule is **not** "has M–C bonds". Both tiers do. The rule is **what else the metal-bonded carbon
is bonded to**, decided purely on the **CCD bond graph** of the ligand component — never on the
deposited geometry.

Source: `scripts/scan_ccd_metal_ligands.py`, function `classify()`; `category` is mapped to a tier by
`TIER` in `scripts/20_finetune_sites.py` (lines 25-26). For each carbon bonded to a metal, the
classifier looks at its non-metal neighbours:

| neighbours of that carbon | counted as | 
|---|---|
| none | `carbide` |
| exactly `[O]` | `carbonyl` |
| exactly `[N]` | `cyanide` |
| anything containing C or H, or any other heteroatom set | `organyl` |

Then, **in this order**:

1. 1 heavy atom total → `single_ion` → **excluded from the site set entirely**
2. `organyl > 0` → `organometallic` → **Tier A**
3. `carbonyl or cyanide or carbide > 0` → `carbonyl_cyanide_carbide` → **Tier B**
4. ≥ 2 metal atoms → `inorganic_cluster` → **Tier D**
5. otherwise → `coordination_complex` → **Tier C**

So: **Tier A is defined by having at least one genuine M–C(organyl) σ/π bond; Tier B is defined by
having M–C bonds that are *only* CO, CN or bare carbide.** Tier B is not a weaker Tier A — it is a
disjoint chemistry, and the ordering guarantees no overlap (a ligand with one Cp ring and six CO
groups goes to A).

Measured on `data/derived/ccd_metal_ligands.csv`, M–C content declared in the CCD per category:

| category | organyl | CO | CN | carbide |
|---|---|---|---|---|
| `organometallic` (A) | **721** | 15 | 5 | 0 |
| `carbonyl_cyanide_carbide` (B) | **0** | 119 | 62 | 8 |
| `coordination_complex` (C) | 0 | 0 | 0 | 0 |
| `inorganic_cluster` (D) | 0 | 0 | 0 | 0 |

Summed over sites in the manifest: **Tier A = 944 organyl M–C, 38 CO, 0 CN. Tier B = 0 organyl,
447 CO, 511 CN, 108 carbide.**

### This re-reads the bond diagnostic

`pg/runs/diag_bonds_finetune.json` reports Tier B 1,643 M–C bonds over 396 ligands vs Tier A 963 over
252 — which looks like Tier B is the *richer* organometallic source. It is not. **All 1,643 Tier B
M–C bonds are CO / CN / carbide; the organyl count is exactly 0.** (The 1,643 exceeds the CCD's 1,066
metal-bonded carbons because an interstitial carbide in `ICS` is bonded to six Fe — six bonds, one
carbon.) Tier C perceived M–C = **0/400 ligands**; Tier D = **2 bonds in 400**. There is no hidden
organometallic chemistry in C or D.

---

## 2. Tier B in detail (measured, `pg/logs/stage2_scan.out` §1-2)

396 rows, 49 distinct `comp_id`, 388 distinct PDB entries, 42 clusters.
Splits: `train` 343, `excluded_similar_to_A` 46, `val` 4, `test` 3.

**Filter cascade on the train split:**

| step | rows | clusters | comp_ids |
|---|---|---|---|
| `split == 'train'` | 343 | 30 | 34 |
| `+ fits_512` | 169 | 16 | 20 |
| `+ lig_complete` | 161 | 16 | 20 |
| `+ resolution <= 3.0` (what the code applies) | **155** | **14** | 20 |
| `+ 0 < resolution <= 3.0` (strict, drops the −1.0 sentinel) | 154 | 13 | 20 |

`fits_512` is the killer: it removes **174 of 343 rows (51%)**. Tier B median `n_tokens` is 495 with
a 75th percentile of 571 — these are nitrogenases and hydrogenases, large multi-chain proteins. Only
1 sentinel `resolution == -1.0` row is in Tier B train, so the sentinel issue is immaterial here.

**Ligand concentration is worse than Tier C's heme problem.** Tier B train usable, by `comp_id`:
`ICS` 76, `FCO` 28, `CNC` 10, `FC6` 8, `REP` 5, `REQ` 5, `402` 4, then 13 components with ≤ 3 each.
`ICS` (the FeMo cofactor, interstitial carbide) alone is **49% of the usable train set**.

**Cluster concentration is extreme.** The 14 usable train clusters have sizes
84, 28, 11, 10, 6, 6, 2, 2, 1, 1, 1, 1, 1, 1 — **`ft:11my_ICS` (nitrogenase) is 84/155 = 54% of the
set**. Effective size, `sum(sample_weight)` = **11.45**.

**Metals** (usable train): `FE,MO` 82, `FE` 50, `RE` 10, `CO` 10, `FE,V` 2, `PT` 1.
**Ligand size**: median 18 heavy atoms; `n_metal_atoms` is 8 for 86 rows (the FeMoco/H-cluster
clusters), 1 for 58, 2 for 11. 20 of 155 have `metal_protein_contacts == 0`.

**Read:** Tier B usable train is, to a first approximation, *nitrogenase plus a hydrogenase or two*.
It is a legitimate ingredient in a metal-chemistry training mix and it is the only tier with any M–C
bond at all, but it is 14 clusters of one chemistry and cannot carry a fine-tune on its own, and it
teaches M–CO/M–CN geometry, not η⁵-Cp or M-aryl.

---

## 3. Homology between Tier B and Tier A — clean, and already handled

- Tier A occupies **60 MMseqs2 clusters** (48 → `test`, 12 → `val`; no Tier A row is ever `train`).
- Tier B rows sharing a cluster with Tier A: **46 rows in 9 clusters** — and **all 46 are already
  marked `excluded_similar_to_A`**. None leaks into `train`.
- **Tier B rows with `split == 'train'` that sit in a Tier A cluster: 0.** Verified independently of
  the `split` column by intersecting `cluster` values.
- Tier A and Tier B share **0 `comp_id`** (guaranteed by the disjoint tier rule) and **0 PDB entries**.

So the `split` column does its job for Tier B. Training on `split == 'train'` Tier B is safe with
respect to Tier A at 30% identity / 80% coverage. The price is 24 usable Tier B rows binned into the
excluded pool.

---

## 4. The PDBbind organometallic pool — found, and disqualified

**How identified:** join `pdbbind.csv.ligand_code` against
`data/derived/ccd_metal_ligands.csv.category` — i.e. the same CCD bond-graph rule as the tiers, run
over all **19,037** rows, not a sample. This is a full-set ligand-code lookup, not geometric
perception, so it cannot miss an entry for geometric reasons.

Result: **23 PDBbind rows have an organometallic ligand** (plus 32 `coordination_complex`,
2 `carbonyl_cyanide_carbide` — `FLL`, `OS1` — and 1 `single_ion`). Separately, only 63 of 19,037 rows
have `has_metal == True`. This revises the earlier 400-ligand sample that measured 0 M–C bonds:
23/19,037 = 0.12%, so a 400-row sample was expected to find ~0.05 hits. The sample was not wrong,
just underpowered.

The 23 entries (all Ru/Ir/Os half-sandwich kinase and protease inhibitors, the Meggers-type series):

```
2jld AG1   3cst E52   3bwf DWC   3fy0 DW1   3m1s DW1   3q4c RSW
3p3j 498   3p3h 84A   3p55 670   3p44 067   4daw 0H2   3rj7 RCS
4jhq B6F   4i60 B1R   3zp9 9TH   4jfw H58   4jfv H57   3whw RUX
5hlm B9F   6qfw JR8   6qfx JR3   6qfu J0K   6qfv J0N
```

**They are disqualified, and not marginally.** Measured:

- All 23 carry `split == 'excluded_similar_to_A'`. That flag means *this row shares an MMseqs2
  cluster with a Tier A site*. It is a **do-not-train marker**, the opposite of a training licence —
  a row is given that flag precisely because using it would contaminate the Tier A evaluation.
- Stronger: **all 23 PDB entries are themselves Tier A sites.** `set(pdbbind.pdb) ∩ set(TierA.pdb)`
  returns all 23. Spot-verified against the manifest: `3bwf_DWC` is Tier A `test` (`comp_id` DWC,
  OS, cluster `pb:4cff`) and PDBbind row `3bwf` has `ligand_code` DWC, same cluster. Likewise
  `3p3j_498` (Tier A test), `3whw_RUX` (Tier A val), `6qfw_JR8` (Tier A test). These are not
  homologs of the test set — they **are** the test set, reached through the other manifest.
- They fall in 9 clusters, all of them Tier A clusters: `pb:5cjf` (10 rows; 48 Tier A sites),
  `pb:4i60` (3), `pb:3sx9` (2), `pb:4wsk` (2), `pb:5z1e` (2), `pb:4cff`, `pb:4ykn`, `pb:5kkr`,
  `pb:6aa4` (1 each). Only 2 rows (`pb:4ykn`, `pb:5kkr`) sit in clusters with no *usable* Tier A
  site, and even those clusters hold Tier A val/test rows.

**Side warning, worth acting on:** under `split_no_exclusion` these 23 rows are `train`. A
paper-faithful stage-1 PDBbind run therefore trains directly on 23 Tier A test complexes. That is
already documented as a general risk in `DATA_INVENTORY.md` §3.3; this is the concrete, worst case
of it — not a homolog, the same crystal structure.

---

## 5. Organometallic material outside the tiers — there is essentially none

- **CCD**: 190 components classify as `organometallic`. **138** are used by at least one BioLiP
  entry; **133** of those appear in the manifest as Tier A. The gap is **5 components across 6 PDB
  entries / 7 BioLiP sites**: `NWN` (2 entries), `AAS`, `CUB`, `NFR`, `ZPT` (1 each).
- Cause, measured in `finetune/sites_raw.csv` (16,670 rows): Tier A had 259 raw rows, **253 `ok`**,
  **6 `ligand_not_found`** (`1n62_CUB`, `1wul_NFR`, `4u9h_NWN`, `4u9i_NWN`, `5k08_ZPT`, `8q4h_COB`),
  plus `1czm_AAS` dropped later by `40_splits.py` for having no modelled metal atom. Nothing was lost
  to a resolution or size filter; the losses are genuine data problems. **Recovering all 7 would add
  ~7 sites and would land them in Tier A anyway.**
- **BioLiP is the ceiling here**: `data/derived/tier_summary.csv` records only **246 PDB entries in
  all of BioLiP** containing an organometallic component (240 at ≤ 3.0 Å). Tier A already uses 239
  of them. There is no reserve pool inside this package.
- **Ligand-only** (no protein, so no Stage 2 pocket): `processed/ligands/ccd_metal/` holds SDFs for
  all 190 organometallic components (188 `ideal` geometry, 2 `partial`), of which **57 are used by no
  site at all**. Useful for ligand-side augmentation only.
- tmQM (108,541 complexes, ~57.8% with an M–C contact in a 3,000 sample) is organometallic but has
  no protein — it is the settled Stage 1 warm-up, not a Stage 2 pocket source.

---

## 6. Bottom line and the three ways forward

**The maximum Stage 2 training set that excludes Tier A and everything homologous to it:**

> `split == 'train'`, tiers B+C+D, `fits_512 & lig_complete & resolution <= 3.0`
> → **6,444 sites in 646 independent clusters** (B 155 / C 4,895 / D 1,394), effective size by
> `sample_weight` = **571**. **Organyl M–C bonds in it: 0.**

(646 is the *union* of clusters; the per-tier sum 14 + 436 + 217 = 667 in `DATA_INVENTORY.md` §9
double-counts clusters that hold more than one tier.)

That is plenty of data for *metal–ligand* fine-tuning and is useless as *organometallic* fine-tuning:
it contains no example of the bond the Tier A test is about. Three options, in order of what I'd pick:

**(a) Accept Stage 2 is metal-generic; Tier A stays zero-shot.** Train on the 6,444 / 646 above with
`sample_weight` and comp_id de-duplication, and report Tier A as a *transfer* result over
**19-25 clusters**. Honest, needs no new data, and is the only option that keeps the test set intact.
Weight Tier B up: it is the only M–C-bearing material, even if it is M–CO/CN.

**(b) Re-split Tier A to buy training data.** Measured headroom over the combined organometallic pool
(122 usable Tier A + the 23 PDBbind rows = 145 items in 32 clusters), holding out the k largest
clusters as test:

| hold out k clusters as test | test items (of which Tier A) | train items | train clusters |
|---|---|---|---|
| 8 | 99 (85) | 46 | 24 |
| 12 | 116 (98) | 29 | 20 |
| 15 | 124 (104) | 21 | 17 |
| 20 | 133 (112) | 12 | 12 |

The README's own suggestion — train on the Tier A **val** clusters — is the k=large end of this:
**11 usable sites in 5 clusters.** Even the most aggressive split gives ~46 training items in 24
clusters while cutting the test set to 8 clusters, at which point no Tier A result means anything.
**This trades away the only evaluation the project has, for a training set too small to fine-tune on.
I do not recommend it.**

**(c) Go outside the package — but know the ceiling.** The whole PDB, as indexed by BioLiP, offers
246 organometallic entries and Tier A has 239. So "more protein–organometallic structures" is not
available by simply widening this package. The one untested route is **re-scanning the local PDB
mirror without BioLiP's biological-relevance filter** — `data/pdb_mmcif` holds ~1,294 two-character
directories at ~247 files each (~240k entries), and BioLiP deliberately drops crystallographic
additives, which is exactly where organo-Hg/Sn and heavy-atom-derivative organometallics live. Cost:
one `sbatch` array over the mirror grepping for the 190 organometallic `comp_id`s, order a few
CPU-hours. **Unmeasured — I do not know what it would yield**, and any new sites must be clustered
against Tier A before use. Beyond that, external sources (CSD-derived, or PDB-REDO) are outside this
data package entirely.

**Plain verdict:** Stage 2 as specified (pocket + organometallic ligand co-diffusion) **needs data
from outside this package.** Inside it, the choice is between option (a), which is sound science with
a non-organometallic Stage 2, and option (b), which is not worth the test set. If organometallic
pockets are mandatory for Stage 2, run the mirror re-scan in (c) first and decide on the yield.

---

## Provenance

| Claim | Source |
|---|---|
| Tier rule, M–C sub-counts | `scripts/scan_ccd_metal_ligands.py::classify`, `data/derived/ccd_metal_ligands.csv` |
| Tier B profile, cascade, clusters | `pg/stage2_scan.py` → job 63899613 → `pg/logs/stage2_scan.out`, `pg/runs/stage2_scan.json` |
| PDBbind 23, cluster/entry overlap, re-split table | `pg/stage2_scan2.py` → job 63899662 → `pg/logs/stage2_scan2.out`, `pg/runs/stage2_scan2.json` |
| Perceived vs declared M–C per tier | `pg/runs/diag_bonds_finetune.json` (400/tier sample; A and B are complete tiers) |
| BioLiP organometallic ceiling | `data/derived/tier_summary.csv`, `data/derived/organometallic_counts.csv` |
| Site extraction losses | `data/processed/finetune/sites_raw.csv` |
| Baseline tier/split counts | `pg/DATA_INVENTORY.md` §3-4, re-verified in job 63899613 |

**Not measured / open:** the yield of a full-PDB-mirror rescan (§6c); whether any of the 57
unused organometallic CCD components appear in PDB entries that BioLiP filtered out; whether the 174
Tier B train rows failing `fits_512` could be recovered by pocket cropping.
