# proj5-yip — Data inventory

Scope: `/nemo/project/proj-datachallenge/2026/proj5-yip`. Built for planning training and testing runs.

**Provenance of the numbers.** Everything in this document labelled *measured* was computed on
`ncpu` compute nodes by two SLURM jobs, not on a login node:

| Job | Script | Raw output | Elapsed |
|---|---|---|---|
| 63892857 | `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_scan.py` (via `datainv_scan.sbatch`) | `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_results.txt` | 00:05:03, 1.03 GB peak RSS |
| 63893701 | `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_res2.py` (via `datainv_res2.sbatch`) | `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_res2.txt` | 00:00:03 |

Both used `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/.pixi/envs/default/bin/python`
(pandas 3.1.1, pyarrow 26.0.0, numpy 2.4.6). Job logs are in
`/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/`.

Statements marked *(README)* are assertions from
`/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed/README.md` that were **not**
independently re-derived. Where a measurement disagrees with or refines the README it is flagged.

All README headline counts that were checkable were reproduced exactly. Three things the README
does not mention are flagged in [§8](#8-known-gaps-and-data-quality-traps): a `resolution = -1.0`
sentinel, physically implausible `min_metal_protein_dist` values, and the fact that most Tier A
metals have no protein coordination contact at all.

---

## 1. Raw sources under `data/`

Sizes measured with scoped `du -sh` inside job 63892857.

| Directory | Size | Contents | Format | Feeds |
|---|---|---|---|---|
| `data/pdb_mmcif/` | **89 G**, 261,584 files in 1,294 two-char subdirs | Local PDB mirror, `{pdb[1:3]}/{pdb}.cif.gz` | gzipped mmCIF | Coordinate source for *both* the fine-tune sites and the SCOPe domains |
| `data/pdbbind/` | **16 G** | `P-L/1981-2000` (1,111 entries), `P-L/2001-2010` (5,691), `P-L/2011-2019` (12,235) = 19,037 dirs; plus `index/` (`INDEX_general_PL.2020R1.lst` + 3 others) and `index.tar.gz` | per entry: `{pdb}_protein.pdb`, `{pdb}_pocket.pdb`, `{pdb}_ligand.sdf`/`.mol2` | `pretrain/pdbbind.csv` |
| `data/biolip/` | **85 M** | `BioLiP.txt.gz` (74.7 MB), `BioLiP_nr.txt.gz` (14.0 MB) | gzipped TSV, no header | Supplies the *instances* (which PDB entry contains which ligand) for the fine-tune sites and the CCD usage counts |
| `data/ccd/` | **115 M** | `components.cif.gz` (119.8 MB) | gzipped mmCIF, one data block per component | Supplies ligand *chemistry* (atoms, bond orders, ideal coordinates) for everything |
| `data/scope/` | **466 M** | `dir.cla/des/hie/com/rep.scope.2.08-stable.txt`, `astral/scopeseq-2.08/` (incl. `astral-scopedom-seqres-gd-sel-gs-bib-40-2.08.id`), `scopeseq-2.08.tgz` | text | `pretrain/scope.csv` — domain boundaries only; coordinates come from `pdb_mmcif` |
| `data/tmqm/` | **396 M** | `tmQM_X{1,2,3}.xyz.gz`, `tmQM_X{1,2,3}.BO.gz`, `tmQM_X.q`, `tmQM_y.csv`, `README.md` | gzipped XYZ + CSV | `processed/ligands/tmqm.parquet` |
| `data/derived/` | **5.4 M** | `ccd_metal_ligands.csv`, `ccd_metal_parsed.pkl`, `organometallic_counts.csv`, `tierA_organometallic_sites.csv`, `tier_summary.csv` | CSV + pickle | Intermediate between the CCD scan and the processed outputs |
| `data/processed/` | **2.4 G** | the deliverable (§2) | CSV + gzipped mmCIF + SDF + parquet | — |

### How the raw sources combine

Read from `scripts/` (`scan_ccd_metal_ligands.py`, `10_ligand_library.py`, `20_finetune_sites.py`,
`30_pretrain_pdbbind.py`, `31_pretrain_scope.py`, `40_splits.py`, shared `pipeline_lib.py`):

```
ccd/components.cif.gz ──► scan_ccd_metal_ligands.py ──► derived/ccd_metal_ligands.csv
      (classify every metal-containing component)          (+ organometallic_counts.csv,
                                                             joined with BioLiP usage)
                                   │
                                   ├──► 10_ligand_library.py ──► processed/ligands/ccd_metal/*.sdf
                                   │                             processed/ligands/ccd_metal_ligands.csv
                                   │
biolip/BioLiP.txt.gz ──────────────┴──► 20_finetune_sites.py ──► processed/finetune/sites/{A,B,C,D}/...
pdb_mmcif/**/*.cif.gz ─────────────────►       (cut sites)       processed/finetune/sites_raw.csv

pdbbind/index/INDEX_general_PL.2020R1.lst ──► 30_pretrain_pdbbind.py ──► pretrain/pdbbind_manifest.csv
pdbbind/P-L/**/                            ──►

scope/dir.cla + astral …-40-2.08.id ──► 31_pretrain_scope.py ──► pretrain/scope/{sid}.cif.gz
pdb_mmcif/**/*.cif.gz               ──►                          pretrain/scope_manifest.csv

tmqm/*                              ──► 10_ligand_library.py ──► processed/ligands/tmqm.parquet

all three *_manifest/sites_raw ──► 40_splits.py (one joint MMseqs2 clustering)
                               ──► pretrain/pdbbind.csv, pretrain/scope.csv,
                                   finetune/manifest.csv, splits_summary.txt
```

Key parameters read from the scripts:

- `20_finetune_sites.py`: `CONTACT_CUTOFF = 6.0` Å (protein chains with any atom this close to the
  ligand are retained), `COORD_CUTOFF = 3.0` Å (metal-to-protein N/O/S distance counted as a
  coordination contact). One site per `(PDB entry, component)` — the first BioLiP instance listed.
- `31_pretrain_scope.py`: ASTRAL `sel-gs-bib-40` subset (<40% identity), SCOPe classes a–g,
  `MIN_RES, MAX_RES = 40, 512`.
- `40_splits.py`: `SEED = 2026`; MMseqs2 `easy-cluster --min-seq-id 0.3 -c 0.8 --cov-mode 1 -s 7`.

### `processed/ligands/tmqm.parquet` (measured)

108,541 rows, 1 row group, 20 columns:
`csd_code` (str), `charge` (int64), `spin` (int64), `stoichiometry` (str), `metal_node_degree`
(int64), `n_atoms` (int64), `elements` (list<string>), `coords` (list<double>), `electronic_e`,
`dispersion_e`, `dipole_m`, `metal_q`, `hl_gap`, `homo_energy`, `lumo_energy`, `polarizability`
(all double), `csd_years` (str), `smiles` (str), `metal` (str).

`coords` is a flat `[x0,y0,z0,x1,...]` list in Å, same order as `elements` *(README)*. Geometries
are GFN2-xTB; single-point properties are DFT (TPSSh-D3BJ/def2-SVP), except `polarizability` which
is xTB. **`smiles` can be null** — the first row inspected (`WELROW`, a La complex) has
`smiles: None`. The fraction of null SMILES was not measured.

tmQM is **not connected to any split or manifest**. It is a standalone ligand-space corpus (CSD
structures, no protein), usable for ligand-only pre-training or for conditioning, not for
protein-ligand training.

---

## 2. Processed manifests

All row counts, dtypes, null counts and unique counts below are *measured*.

### 2.1 `data/processed/finetune/manifest.csv` — 16,499 rows × 30 columns

The metal-ligand site set. One row per `(PDB entry, ligand component)`.

| Column | dtype | Nulls | Uniq | Meaning | Source / derived |
|---|---|---|---|---|---|
| `site_id` | str | 0 | 16,499 | `{pdb}_{COMP}`, the primary key | derived |
| `tier` | str | 0 | 4 | A/B/C/D — see §4 | derived (from CCD category) |
| `a_subtype` | str | 16,247 | 3 | Tier A only; empty for B/C/D | derived |
| `split` | str | 0 | 4 | leakage-controlled split — see §3 | derived |
| `split_no_exclusion` | str | 0 | 3 | paper-reproduction split — see §3 | derived |
| `pdb` | str | 0 | 12,807 | PDB id (lowercase) | source (BioLiP) |
| `comp_id` | str | 0 | 678 | CCD component id of the ligand | source (BioLiP/CCD) |
| `metals` | str | 0 | 52 | comma-separated metal elements in the component | derived (CCD scan) |
| `cluster` | str | 0 | 1,171 | MMseqs2 cluster representative id, prefixed `pb:`/`sc:`/`ft:` by the representative's dataset | derived |
| `cluster_size` | int64 | 0 | 97 | items of the same `(tier, cluster)` | derived |
| `sample_weight` | float64 | 0 | 97 | `1 / cluster_size`, rounded to 5 dp | derived |
| `resolution` | float64 | 0 | 1,158 | crystallographic resolution in Å — **`-1.0` is a sentinel, see §8** | source (BioLiP) |
| `release_date` | str | 0 | 1,768 | PDB release date | source |
| `n_res` | float64 | 0 | 1,275 | protein residues kept (all chains within 6 Å of the ligand) | derived |
| `n_lig_heavy` | float64 | 0 | 86 | ligand heavy atoms actually modelled in the entry | derived |
| `n_lig_ccd_heavy` | float64 | 0 | 84 | ligand heavy atoms the CCD says the component has | derived |
| `lig_complete` | bool | 0 | 2 | `n_lig_heavy == n_lig_ccd_heavy` | derived |
| `n_tokens` | float64 | 0 | 1,337 | `n_res + n_lig_heavy` — **verified exactly for all 16,499 rows** | derived |
| `fits_512` | bool | 0 | 2 | `n_tokens <= 512` | derived |
| `n_metal_atoms` | float64 | 0 | 17 | modelled metal atoms in the ligand | derived |
| `metal_protein_contacts` | float64 | 0 | 20 | count of metal→protein N/O/S pairs within 3.0 Å | derived |
| `min_metal_protein_dist` | float64 | 164 | 476 | closest such distance in Å | derived |
| `in_pdbbind` | bool | 0 | 2 | this PDB entry also appears in PDBbind | derived |
| `receptor_chains` | str | 0 | 642 | comma-separated author chain ids kept | derived |
| `primary_chain` | str | 0 | 186 | chain with the most ligand contacts | derived |
| `lig_chain` | str | 0 | 185 | author chain of the ligand | source |
| `lig_resseq` | str | 0 | 916 | author residue number of the ligand | source |
| `protein_path` | str | 0 | 16,499 | **relative to `data/`** | derived |
| `ligand_path` | str | 0 | 16,499 | **relative to `data/`** | derived |
| `primary_seq` | str | 0 | 7,588 | sequence of `primary_chain`; the clustering key | derived |

### 2.2 `data/processed/pretrain/pdbbind.csv` — 19,037 rows × 24 columns

| Column | dtype | Nulls | Uniq | Meaning | Source / derived |
|---|---|---|---|---|---|
| `pdb` | str | 0 | 19,037 | PDB id, primary key | source (PDBbind index) |
| `split` | str | 0 | 4 | see §3 | derived |
| `split_no_exclusion` | str | 0 | 3 | see §3 | derived |
| `cluster` | str | 0 | 2,046 | MMseqs2 cluster representative | derived |
| `cluster_size` | int64 | 0 | 99 | items of the same cluster within PDBbind | derived |
| `sample_weight` | float64 | 0 | 99 | `1 / cluster_size` | derived |
| `resolution` | float64 | **304** | 306 | Å; **NaN for NMR entries** | source (index) |
| `year` | int64 | 0 | 35 | 1982–2019 (median 2013) | source |
| `affinity` | str | 0 | 6,796 | e.g. `Kd=49uM`, as released — **unparsed string** | source |
| `ligand_code` | str | 0 | 12,736 | PDBbind ligand name, e.g. `2-mer` | source |
| `n_res` | int64 | 0 | 1,202 | residues of chains touching the ligand (from the pocket file) | derived |
| `n_res_all` | int64 | 0 | 1,847 | residues in the whole protein file | derived |
| `n_chains_all` | int64 | 0 | 18 | chains in the whole protein file | derived |
| `contact_chains` | str | 0 | 304 | chains touching the ligand; passed to the loader as `keep_chains` | derived |
| `n_lig_heavy` | int64 | 0 | 164 | ligand heavy atoms | derived |
| `has_metal` | bool | 0 | 2 | ligand contains a metal | derived |
| `n_metal_atoms` | int64 | 0 | 3 | metal atoms in the ligand | derived |
| `n_tokens` | int64 | 0 | 1,244 | `n_res + n_lig_heavy` — **verified exactly for all 19,037 rows** | derived |
| `fits_512` | bool | 0 | 2 | `n_tokens <= 512` | derived |
| `in_finetune_pdb` | bool | 0 | 2 | this entry also appears in the fine-tune set | derived |
| `protein_path` | str | 0 | 19,037 | **relative to the project root** (`data/pdbbind/...`) | derived |
| `pocket_path` | str | 0 | 19,037 | **relative to the project root** | derived |
| `ligand_path` | str | 0 | 19,037 | **relative to the project root** | derived |
| `primary_seq` | str | 0 | 10,011 | clustering key | derived |

There is **no `lig_complete` column** in `pdbbind.csv`.

### 2.3 `data/processed/pretrain/scope.csv` — 14,383 rows × 14 columns

| Column | dtype | Nulls | Uniq | Meaning | Source / derived |
|---|---|---|---|---|---|
| `sid` | str | 0 | 14,383 | SCOPe domain id, primary key | source |
| `pdb` | str | 0 | 11,662 | parent PDB entry | source |
| `range` | str | 0 | 6,275 | domain boundaries, e.g. `A:` or `A:1-100` | source |
| `sccs` | str | 0 | 4,502 | SCOPe concise classification string, e.g. `d.104.1.1` | source |
| `release_date` | str | 0 | 1,986 | parent entry release date | source |
| `n_res` | float64 | 0 | 471 | residues in the domain (min 40, max 512 — measured) | derived |
| `seq` | str | 0 | 14,383 | domain sequence, `/`-separated per segment | derived |
| `primary_seq` | str | 0 | 14,383 | longest segment of `seq`; the clustering key | derived |
| `cluster` | str | 0 | 9,223 | MMseqs2 cluster representative | derived |
| `split` | str | 0 | 4 | see §3 | derived |
| `cluster_size` | int64 | 0 | 23 | items of the same cluster within SCOPe | derived |
| `sample_weight` | float64 | 0 | 23 | `1 / cluster_size` | derived |
| `split_no_exclusion` | str | 0 | 3 | see §3 | derived |
| `path` | str | 0 | 14,383 | **relative to `data/`** | derived |

**`scope.csv` has no `n_tokens`, no `n_lig_heavy`, no `fits_512`, no `resolution`.** This matters
for the loader — see §5.3.

### 2.4 Supporting tables

| File | Rows | Cols | Notes |
|---|---|---|---|
| `processed/ligands/ccd_metal_ligands.csv` | 1,066 | 16 | one row per metal-containing CCD component. Columns: `comp_id`, `name`, `formula` (1 null), `smiles`, `tier`, `category`, `metals` (**8 nulls**), `n_metal_atoms`, `transition_metal`, `heavy_atoms`, `n_atoms_with_coords`, `coord_source`, `biolip_pdb_entries`, `biolip_sites`, `best_resolution` (288 nulls), `sdf`. `coord_source`: `ideal` 999, `model` 58, `partial` 9. `transition_metal`: True 933 / False 133. All 1,066 referenced SDFs exist. |
| `processed/finetune/sites_raw.csv` | 16,670 | 23 | pre-filter log with a `status` column; see §8 |
| `processed/pretrain/scope_manifest.csv` | 15,129 | 8 | pre-filter log with a `status` column; see §8 |
| `processed/pretrain/pdbbind_manifest.csv` | 19,037 | 19 | `status` is `ok` for **all 19,037** rows — no PDBbind entry was lost |
| `processed/eval_paper_ligands.csv` | 24 | 11 | the paper's evaluation ligands; 4 `main` + 1 annotation + 19 `extended` |
| `processed/splits_summary.txt` | — | — | the build's own split summary; reproduced exactly by this inventory |

On-disk artefacts (measured): `processed/pretrain/scope/` holds **14,383** `.cif.gz` files (one per
`scope.csv` row); `processed/ligands/ccd_metal/` holds **1,066** `.sdf` files;
`processed/finetune/sites/` holds **252 / 396 / 10,664 / 5,187** directories for tiers A/B/C/D —
exactly matching the manifest tier counts.

### 2.5 Path roots — confirmed by resolution test

Every path in every manifest was resolved against `data/`, the project root, and `data/processed/`
in that order (the `resolve_path` logic in `pg/atomflow/data.py`). **Result: zero missing files**,
and the roots are unambiguous:

| Manifest | Column(s) | Root that resolves | Rows |
|---|---|---|---|
| `finetune/manifest.csv` | `protein_path`, `ligand_path` | `…/proj5-yip/data` | 16,499 / 16,499 |
| `pretrain/scope.csv` | `path` | `…/proj5-yip/data` | 14,383 / 14,383 |
| `pretrain/pdbbind.csv` | `protein_path`, `pocket_path`, `ligand_path` | `…/proj5-yip` (project root) | 19,037 / 19,037 |
| `ligands/ccd_metal_ligands.csv` | `sdf` | `…/proj5-yip/data` | 1,066 / 1,066 |

This confirms the README's warning about mixed roots, and confirms that **no manifest row points at
a missing file**. The known-missing mmCIFs (§8) were dropped *before* the manifests were written.

---

## 3. Splits

### 3.1 How the splits were constructed

From `scripts/40_splits.py` (seed 2026, deterministic):

1. The primary receptor sequence of **every** item — 19,037 PDBbind + 14,383 SCOPe + 16,499
   fine-tune — is pooled into one FASTA and clustered **together** with MMseqs2 at 30% identity and
   80% coverage of the target (`--min-seq-id 0.3 -c 0.8 --cov-mode 1 -s 7`). Sequences shorter than
   10 residues are not written. A cluster is therefore a *cross-dataset* object; its id is the
   representative's item id, so a fine-tune row can legitimately carry a `sc:`- or `pb:`-prefixed
   cluster.
2. The 60 clusters containing at least one Tier A site are split **80% test / 20% val** at cluster
   level: 48 test clusters, 12 val clusters (measured).
3. **Any item of any dataset** in one of those 60 clusters is labelled `excluded_similar_to_A`
   (Tier A items themselves instead get `val`/`test` from step 2).
4. Every remaining cluster is assigned by `md5("2026:" + cluster_id) % 1000` → `train` if < 900,
   `val` if < 950, else `test`. 90/5/5 at cluster level, so split sizes are only approximately 90/5/5
   at item level.
5. `split_no_exclusion` = `split` with `excluded_similar_to_A` rewritten to `train`.

The build asserts that no cluster spans more than one of `train`/`val`/`test`.

**Measured: `cluster` is non-null for all rows of all three manifests (0 nulls each).** The
`excluded_no_cluster` label that `40_splits.py` can emit is therefore **not used anywhere** — it
does not appear in any manifest.

### 3.2 Exact counts

**`split` (leakage-controlled — use for honest Tier A evaluation):**

| Split | PDBbind | SCOPe | Fine-tune |
|---|---|---|---|
| `train` | 14,286 | 12,822 | 12,988 |
| `val` | 718 | 716 | 339 |
| `test` | 1,017 | 684 | 1,973 |
| `excluded_similar_to_A` | 3,016 | 161 | 1,199 |
| **total** | **19,037** | **14,383** | **16,499** |

**`split_no_exclusion` (reproduces the paper — Tier A homologs stay in train):**

| Split | PDBbind | SCOPe | Fine-tune |
|---|---|---|---|
| `train` | 17,302 | 12,983 | 14,187 |
| `val` | 718 | 716 | 339 |
| `test` | 1,017 | 684 | 1,973 |
| **total** | **19,037** | **14,383** | **16,499** |

The two columns differ **only** in where the `excluded_similar_to_A` rows go. `val` and `test` are
byte-for-byte identical between the two columns.

**Clusters per split (measured):**

| Dataset | train | val | test | excluded_similar_to_A | total |
|---|---|---|---|---|---|
| PDBbind | 1,813 | 90 | 115 | 28 | 2,046 |
| SCOPe | 8,249 | 477 | 451 | 46 | 9,223 |
| Fine-tune | 992 | 70 | 109 | 26 | 1,171 |

### 3.3 Leakage semantics, stated unambiguously

- **60 clusters** contain at least one Tier A (organometallic) site. Measured: 48 → `test`,
  12 → `val`. **No Tier A site is in `train` under either split column.**
- Membership of those 60 clusters is what `excluded_similar_to_A` marks. Measured, it catches
  **3,016 PDBbind complexes (15.84%)**, **161 SCOPe domains (1.12%)** and **1,199 non-Tier-A
  fine-tune sites (7.27%)**. These three numbers are exactly the counts of rows whose `cluster` is
  one of the 60 Tier A clusters — verified independently of the `split` column.
- Therefore:
  - Training on **`split == 'train'`** guarantees the model has seen **no protein within 30%
    identity / 80% coverage of any Tier A test or val protein**. Tier A results are honest.
  - Training on **`split_no_exclusion == 'train'`** puts all 4,376 of those homologs
    (3,016 + 161 + 1,199) into training. The model then *has* seen homologs of the Tier A test
    proteins — carbonic anhydrase, kinases, HIV protease, streptavidin etc. all bind organometallics
    *(README)*. Tier A numbers from such a model are **optimistically biased and must not be
    reported as held-out performance**. Use it only to reproduce the paper's stage 1.
- Within `split_no_exclusion`, `val`/`test` remain clean with respect to *each other* (cluster-level
  90/5/5), so the paper-style run still has a valid ordinary val/test — it is only the **Tier A**
  claim that is compromised.
- Because clustering is joint, the leakage guarantee is **cross-dataset**: measured cluster overlaps
  are PDBbind∩SCOPe 1,388 clusters, PDBbind∩fine-tune 197, SCOPe∩fine-tune 575, all three 168. A
  PDBbind-only split would not have been safe.

### 3.4 Redundancy and `sample_weight`

`sample_weight = 1 / cluster_size`, so the sum of weights over a manifest is its number of distinct
clusters — the *effective* dataset size. Measured:

| Dataset | Rows | Σ `sample_weight` (effective n) | Redundancy factor | `cluster_size` median / max |
|---|---|---|---|---|
| PDBbind | 19,037 | **2,046** | 9.3× | 44 / 767 |
| SCOPe | 14,383 | **9,223** | 1.6× | 2 / 28 |
| Fine-tune | 16,499 | **1,280** | 12.9× | 82 / 772 |

The fine-tune set is the most redundant by a wide margin: 16,499 rows carry only ~1,280 clusters of
independent information. **Always sample it with `sample_weight`**, or the loss will be dominated by
heme/myoglobin-like families. Note `cluster_size` for fine-tune is computed per `(tier, cluster)`,
not per cluster, so weights are tier-local.

---

## 4. Tiers

### 4.1 Definitions

From `scripts/scan_ccd_metal_ligands.py` (`classify`) and the `TIER` map in
`10_ligand_library.py` / `20_finetune_sites.py`. Classification is **purely graph-based on the CCD
bond list** — it asks what each metal-bonded carbon is *also* bonded to. It does not look at the
deposited geometry.

| Tier | CCD `category` | Rule (applied in this order) | Role |
|---|---|---|---|
| — | `single_ion` | the component has exactly 1 heavy atom | **excluded** from the site set |
| **A** | `organometallic` | at least one metal-bonded carbon that is *not* a bare carbide/CO/CN — i.e. a genuine M–C(organyl) σ/π bond: Cp\*, arene, aryl, alkyl, carbene, cobalamin, organo-Hg/Sn | **val/test only** |
| **B** | `carbonyl_cyanide_carbide` | metal-bonded carbons exist but are **only** M–CO, M–CN or bare carbide (hydrogenase H-cluster, FeMoco) | train curriculum |
| **C** | `coordination_complex` | no metal-bonded carbon, and only one metal atom — metal bound to N/O/S/P/halide only (heme, Ru/Ir polypyridyl, cisplatin-like) | train curriculum |
| **D** | `inorganic_cluster` | no metal-bonded carbon, and ≥ 2 metal atoms (Fe-S, Mo-Fe-S, CuA, Mn₄CaO₅) | train curriculum |

Measured on `ccd_metal_ligands.csv` — the category→tier map is exactly one-to-one, with no leakage
between categories:

| `category` | A | B | C | D | ion | total |
|---|---|---|---|---|---|---|
| `organometallic` | **190** | 0 | 0 | 0 | 0 | 190 |
| `carbonyl_cyanide_carbide` | 0 | **60** | 0 | 0 | 0 | 60 |
| `coordination_complex` | 0 | 0 | **507** | 0 | 0 | 507 |
| `inorganic_cluster` | 0 | 0 | 0 | **230** | 0 | 230 |
| `single_ion` | 0 | 0 | 0 | 0 | **79** | 79 |
| **total** | 190 | 60 | 507 | 230 | 79 | **1,066** |

**Tier A subtypes** (`a_subtype`, assigned in `40_splits.py`): `cobalamin` if the component name
contains "COBALAMIN"; else `organo_main_group_Hg_Sn_Pb` if every metal is in
{HG, SN, PB, BI, TL, AS, GE}; else `transition_metal_organometallic`.

### 4.2 Tier counts and tier × split

**Tier totals (measured):** A 252, B 396, C 10,664, D 5,187 — total 16,499. Matches the README.

**`tier` × `split`:**

| tier | excluded_similar_to_A | test | train | val | **All** |
|---|---|---|---|---|---|
| **A** | 0 | 226 | **0** | 26 | 252 |
| **B** | 46 | 3 | 343 | 4 | 396 |
| **C** | 1,062 | 1,186 | 8,222 | 194 | 10,664 |
| **D** | 91 | 558 | 4,423 | 115 | 5,187 |
| **All** | 1,199 | 1,973 | 12,988 | 339 | 16,499 |

**`tier` × `split_no_exclusion`:**

| tier | test | train | val | **All** |
|---|---|---|---|---|
| **A** | 226 | **0** | 26 | 252 |
| **B** | 3 | 389 | 4 | 396 |
| **C** | 1,186 | 9,284 | 194 | 10,664 |
| **D** | 558 | 4,514 | 115 | 5,187 |
| **All** | 1,973 | 14,187 | 339 | 16,499 |

**Tier A `a_subtype` × `split`:**

| a_subtype | test | val | All |
|---|---|---|---|
| `transition_metal_organometallic` | 168 | 15 | **183** |
| `organo_main_group_Hg_Sn_Pb` | 45 | 9 | 54 |
| `cobalamin` | 13 | 2 | 15 |
| **All** | 226 | 26 | 252 |

### 4.3 Chemical redundancy within tiers (measured)

Distinct `comp_id` / distinct PDB entries per tier: A 133 / 239, B 49 / 388, C 329 / 9,607,
D 167 / 3,897.

Each tier is dominated by a handful of components:

- **Tier C** — `HEM` 6,123 (**57.4% of the whole tier**), `HEC` 1,208, `CLA` 380, `BEF` 376,
  `ALF` 234, `BCL` 222, `HEA` 192, `B12` 148, `AF3` 146, `CHL` 110.
- **Tier D** — `SF4` 2,368 (45.7%), `FES` 1,414, `F3S` 358, `CUA` 211, `OEX` 124, `CLF` 97.
- **Tier B** — `FCO` 104, `ICS` 91, `CNC` 29, `402` 27, `FC6` 20, `NFV` 19.
- **Tier A** — much flatter: `HGB` 26, `PLL` 13, `COB` 11, `FE9` 11, `PMB` 8, `4IR` 6, `EMT` 5.

So "metal-ligand fine-tuning" on tiers C+D is, to a first approximation, **heme and Fe-S cluster
fine-tuning**. This is a chemistry-coverage limit that `sample_weight` does *not* fix —
`sample_weight` de-duplicates by *protein* cluster, not by ligand identity.

---

## 5. Usability flags

### 5.1 The flags

| Flag | Where | Meaning |
|---|---|---|
| `fits_512` | fine-tune, pdbbind | `n_tokens <= 512`. The paper drops complexes over 512 tokens *(README)*. |
| `lig_complete` | **fine-tune only** | `n_lig_heavy == n_lig_ccd_heavy`: every heavy atom the CCD says the component has was actually modelled in the entry. `False` means a partially modelled ligand, typically missing one atom *(README)*. |
| `resolution` | fine-tune, pdbbind | Å. **Fine-tune: `-1.0` is a sentinel for unknown, see §8.1. PDBbind: NaN for NMR entries (304 rows).** |
| `n_tokens` | fine-tune, pdbbind | `n_res + n_lig_heavy`. Verified exact for every row of both manifests. |
| `n_lig_heavy` | fine-tune, pdbbind | ligand heavy atoms modelled |
| `n_res` | all three | protein residues (contact chains only for fine-tune/PDBbind; the domain for SCOPe) |
| `sample_weight` | all three | `1 / cluster_size`; see §3.4 |
| `metal_protein_contacts` | fine-tune | metal→protein N/O/S pairs within 3.0 Å |
| `min_metal_protein_dist` | fine-tune | closest such distance, Å; **164 nulls** |
| `n_metal_atoms` | fine-tune, pdbbind | modelled metal atoms |
| `has_metal` | pdbbind only | ligand contains a metal — **only 63 of 19,037 PDBbind rows (0.33%)** |
| `in_pdbbind` / `in_finetune_pdb` | cross-reference | measured: 156 fine-tune rows are in PDBbind; 131 PDBbind rows are in the fine-tune set |

### 5.2 Distributions (measured)

**Fine-tune manifest (16,499 rows):**

| Flag | Value | Count |
|---|---|---|
| `fits_512` | True / False | **10,461** / 6,038 |
| `lig_complete` | True / False | **15,837** / 662 |
| `resolution` | ≤ 3.0 / > 3.0 | **13,792** / 2,707 |

`resolution`: mean 2.313, min **-1.0**, p25 1.793, median 2.150, p75 2.790, max **28.0**, 0 nulls.

**`lig_complete` by tier** — Tier A is by far the worst, confirming the README's "about 40%":

| tier | False | True | fraction incomplete |
|---|---|---|---|
| A | 98 | 154 | **38.89%** |
| B | 39 | 357 | 9.85% |
| C | 390 | 10,274 | 3.66% |
| D | 135 | 5,052 | 2.60% |

**`fits_512` by tier** — Tier D is the worst, because clusters sit in large multi-chain assemblies:

| tier | False | True | fraction fitting |
|---|---|---|---|
| A | 34 | 218 | **86.51%** |
| B | 178 | 218 | 55.05% |
| C | 3,034 | 7,630 | 71.55% |
| D | 2,792 | 2,395 | **46.17%** |

**Stepwise attrition of the clean filter (fine-tune):**

```
all                             16,499   (100.0%)
  fits_512 == True              10,461   ( 63.4%)
  + lig_complete == True         9,984   ( 60.5%)
  + resolution <= 3.0            8,906   ( 54.0%)
```

**Usable (`fits_512 & lig_complete & resolution <= 3.0`) — `tier` × `split`:**

| tier | excluded_similar_to_A | test | train | val | **All** |
|---|---|---|---|---|---|
| **A** | 0 | **111** | 0 | **11** | 122 |
| **B** | 24 | 3 | **155** | 3 | 185 |
| **C** | 935 | 903 | **4,895** | 69 | 6,802 |
| **D** | 67 | 265 | **1,394** | 71 | 1,797 |
| **All** | 1,026 | 1,282 | **6,444** | 154 | 8,906 |

This reproduces `splits_summary.txt` and the README table exactly.

**Usable — `tier` × `split_no_exclusion`:**

| tier | test | train | val | All |
|---|---|---|---|---|
| A | 111 | 0 | 11 | 122 |
| B | 3 | 179 | 3 | 185 |
| C | 903 | 5,830 | 69 | 6,802 |
| D | 265 | 1,461 | 71 | 1,797 |
| **All** | 1,282 | **7,470** | 154 | 8,906 |

**Usable — Tier A `a_subtype` × `split`:**

| a_subtype | test | val | All |
|---|---|---|---|
| `transition_metal_organometallic` | **99** | 10 | 109 |
| `cobalamin` | 7 | 0 | 7 |
| `organo_main_group_Hg_Sn_Pb` | 5 | 1 | 6 |
| **All** | 111 | 11 | 122 |

**Usable — independent clusters per tier × split** (the number that actually bounds statistical
power):

| tier | train | val | test | excluded_similar_to_A |
|---|---|---|---|---|
| A | — | **5** | **25** | — |
| B | 14 | 1 | 2 | 7 |
| C | 436 | 18 | 21 | 19 |
| D | 217 | 17 | 18 | 6 |

**PDBbind (19,037 rows):** `fits_512` True 14,617 / False 4,420. `resolution`: 304 NaN, mean 2.087,
min 0.750, median 2.000, max 4.600; 18,105 rows ≤ 3.0. `has_metal` True 63. `in_finetune_pdb` True
131. `fits_512 & resolution <= 3.0` = **14,019**. `year` 1982–2019, median 2013.

**Metal coordination (fine-tune):** `metal_protein_contacts` mean 2.122, median 1, max 24;
**1,767 sites (10.7%) have zero contacts**. `min_metal_protein_dist` mean 2.420 Å, min 0.780 Å,
median 2.250 Å, **max 81.48 Å**, 164 nulls. By tier, mean contacts: A **0.710** (median 0),
B 1.937, C 1.097, D 4.310. Sites with zero contacts: A **130 of 252 (51.6%)**, B 58, C 1,366,
D 213. `n_metal_atoms` sums: A 252 (always exactly 1), B 1,247 (max 8), C 10,664 (always 1),
D 18,331 (median 4, max 48).

### 5.3 What the training code actually keeps

`ComplexDataset.__init__` in `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/atomflow/data.py`
applies, in order: split filter → `tiers` filter → `usable_only` → **token-budget filter**. The last
step is easy to miss:

```python
if "n_tokens" in df and max_tokens:
    budget = df["n_tokens"] - (df["n_lig_heavy"].fillna(0) if protein_only else 0)
    df = df[budget <= max_tokens]
```

Three consequences, all measured:

1. `max_tokens` (default **512**) is applied **on top of** `usable_only`, so it is *not* redundant
   with `fits_512` whenever `max_tokens != 512`.
2. With `protein_only=True` the ligand atoms are subtracted, so **more** items survive than
   `fits_512` suggests (`n_tokens - n_lig_heavy == n_res`, verified exact for both manifests).
3. **For SCOPe the token filter is skipped entirely**, because `scope.csv` has no `n_tokens` column.
   This is harmless rather than a bug: SCOPe `n_res` is capped at 512 by construction (measured
   min 40, max 512, **0 rows above 512**). It also means `protein_only=True` on SCOPe does *not*
   raise a `KeyError`, since the whole branch is short-circuited by the `"n_tokens" in df` test.

**Exact item counts the loader yields** (`max_tokens=512`):

| source | split_col | split | protein_only | usable_only | **n** |
|---|---|---|---|---|---|
| pdbbind | `split` | train | False | – | **10,761** |
| pdbbind | `split` | train | True | – | **11,091** |
| pdbbind | `split` | val | False | – | 514 |
| pdbbind | `split` | val | True | – | 524 |
| pdbbind | `split` | test | False | – | 693 |
| pdbbind | `split` | test | True | – | 720 |
| pdbbind | `split` | excluded_similar_to_A | False | – | 2,649 |
| pdbbind | `split_no_exclusion` | train | False | – | **13,410** |
| pdbbind | `split_no_exclusion` | train | True | – | **13,836** |
| pdbbind | `split_no_exclusion` | val | False | – | 514 |
| pdbbind | `split_no_exclusion` | test | False | – | 693 |
| scope | `split` | train | n/a | – | **12,822** |
| scope | `split` | val | n/a | – | 716 |
| scope | `split` | test | n/a | – | 684 |
| scope | `split_no_exclusion` | train | n/a | – | **12,983** |
| finetune | `split` | train | False | False | 7,615 |
| finetune | `split` | train | False | **True** | **6,444** |
| finetune | `split` | val | False | True | 154 |
| finetune | `split` | test | False | True | **1,282** |
| finetune | `split_no_exclusion` | train | False | True | **7,470** |

Per tier, `usable_only=True`, `max_tokens=512`, `split_col='split'`:

| tier | train | val | test | excluded_similar_to_A |
|---|---|---|---|---|
| A | **0** | 11 | **111** | 0 |
| B | 155 | 3 | 3 | 24 |
| C | 4,895 | 69 | 903 | 935 |
| D | 1,394 | 71 | 265 | 67 |

Requesting `ComplexDataset('finetune', 'train', tiers=['A'])` **raises `ValueError`** — Tier A has
no training items by design.

---

## 6. Token size distributions

`n_tokens = n_res + n_lig_heavy` (verified exact). This drives batch sizing; attention cost scales
~`n_tokens²`.

### 6.1 Per source, all rows

| Source | n | mean | min | p5 | p25 | p50 | p75 | p90 | p95 | p99 | max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PDBbind `n_tokens` | 19,037 | 415.3 | 50 | 159 | 265 | 337 | 490 | 733 | 906 | 1,368 | 3,081 |
| Fine-tune `n_tokens` | 16,499 | 506.6 | 58 | 149 | 261 | 446 | 640 | 933 | 1,154 | 1,540 | 3,037 |
| SCOPe `n_res` (no `n_tokens`) | 14,383 | 179.3 | 40 | 63 | 103 | 150 | 241 | 323 | 378 | 470 | 512 |

**Fraction fitting a budget:**

| Source | ≤ 200 | ≤ 384 | ≤ 512 |
|---|---|---|---|
| PDBbind | 2,053 (**10.8%**) | 11,570 (**60.8%**) | 14,617 (**76.8%**) |
| Fine-tune | 2,761 (**16.7%**) | 6,478 (**39.3%**) | 10,461 (**63.4%**) |
| SCOPe | 9,455 (**65.7%**) | 13,718 (**95.4%**) | 14,383 (**100.0%**) |

The PDBbind 76.8% / 14,617 figure matches the README exactly.

### 6.2 Per tier, all rows

| tier | n | mean | min | p25 | p50 | p75 | p90 | p99 | max | ≤200 | ≤384 | ≤512 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 252 | 322.8 | 100 | 209 | 272 | 406 | 546 | 874 | 1,118 | 55 (21.8%) | 179 (71.0%) | 218 (**86.5%**) |
| B | 396 | 490.7 | 117 | 488 | 495 | 571 | 599 | 961 | 1,393 | 36 (9.1%) | 67 (**16.9%**) | 218 (55.1%) |
| C | 10,664 | 470.8 | 83 | 256 | 436 | 562 | 794 | 1,544 | 3,037 | 2,022 (19.0%) | 4,390 (41.2%) | 7,630 (71.5%) |
| D | 5,187 | 590.5 | 58 | 270 | 574 | 798 | 1,136 | 1,520 | 2,467 | 648 (12.5%) | 1,842 (35.5%) | 2,395 (**46.2%**) |

Tier B has an unusual, tightly peaked distribution (p25 488, p50 495, p75 571) — hydrogenases and
nitrogenases are a few stereotyped protein sizes. A 384-token budget keeps only **16.9%** of Tier B.

### 6.3 Per tier, usable subset only

By construction all usable items are ≤ 512, but the *shape* below that differs a lot:

| tier | n | mean | min | p25 | p50 | p75 | p90 | max | ≤200 | ≤384 |
|---|---|---|---|---|---|---|---|---|---|---|
| A usable | 122 | 278.2 | 100 | 176 | 278 | 308 | 493 | 511 | 42 (**34.4%**) | 97 (**79.5%**) |
| B usable | 185 | 419.8 | 117 | 404 | 490 | 495 | 495 | 503 | 19 (10.3%) | 46 (**24.9%**) |
| C usable | 6,802 | 330.3 | 107 | 197 | 336 | 446 | 476 | 512 | 1,845 (27.1%) | 3,908 (57.5%) |
| D usable | 1,797 | 268.3 | 58 | 170 | 254 | 362 | 441 | 511 | 534 (29.7%) | 1,396 (**77.7%**) |

### 6.4 Tier A by subtype

| a_subtype | n | mean | p50 | max | ≤200 | ≤384 | ≤512 |
|---|---|---|---|---|---|---|---|
| `transition_metal_organometallic` | 183 | 312.0 | 288 | 878 | 51 (27.9%) | 127 (69.4%) | 158 (86.3%) |
| `organo_main_group_Hg_Sn_Pb` | 54 | 269.9 | 267 | 865 | 4 (7.4%) | 50 (92.6%) | 52 (96.3%) |
| `cobalamin` | 15 | 644.1 | 511 | 1,118 | 0 (0.0%) | 2 (13.3%) | 8 (53.3%) |

Cobalamin sites are large (B12 is a big ligand in big proteins); nearly half do not fit 512.

### 6.5 Protein-only budgets and ligand sizes

Protein-only `n_res`: PDBbind mean 382.1, ≤512 **15,080 (79.2%)**; fine-tune mean 476.4, ≤512
**10,775 (65.3%)**.

`n_lig_heavy`: PDBbind mean 33.1, median 28, max 224. Fine-tune mean 30.2, median 43, max 240.
By tier: A mean 29.8 (max 109), B mean 18.7 (max 93), **C mean 41.5 with p25=p50=p75=43** (the heme
signature — HEM has 43 heavy atoms), D mean 7.9 (max 240).

### 6.6 Practical batch-sizing note

A 512-token budget costs ~1.8× the attention of 384 and ~6.6× that of 200. The trade:

- Dropping 512 → 384 costs **21% of usable Tier C**, **22% of usable Tier D**, but **75% of usable
  Tier B** and **20% of usable Tier A**.
- Dropping 512 → 200 is only viable for SCOPe (65.7% retained); it destroys Tier B (10.3%).
- For the **Tier A test set specifically**, measured counts at each budget (usable, `split=='test'`):
  `max_tokens=200` → **39**; `256` → **49**; `384` → **90**; `512` → **111**. Below 384 the test set
  stops being meaningful.

---

## 7. Elements and metals present

Metal elements come from the `metals` column (comma-separated; a multi-metal component is counted
once per distinct element, so row totals exceed site counts for tiers B and D).

### 7.1 Metal × tier, all sites

| metal | A | B | C | D | **All** |
|---|---|---|---|---|---|
| **FE** | 30 | 322 | 7,926 | 4,563 | **12,841** |
| MG | 0 | 0 | 990 | 0 | 990 |
| BE | 0 | 0 | 415 | 0 | 415 |
| AL | 0 | 0 | 381 | 1 | 382 |
| CO | 23 | 29 | 250 | 11 | 313 |
| CU | 0 | 0 | 29 | 228 | 257 |
| MO | 0 | 97 | 94 | 62 | 253 |
| MN | 0 | 5 | 37 | 166 | 208 |
| V | 0 | 5 | 157 | 33 | 195 |
| NI | 0 | 40 | 61 | 75 | 176 |
| CA | 0 | 0 | 0 | 161 | 161 |
| W | 0 | 0 | 71 | 75 | 146 |
| RU | **59** | 14 | 35 | 27 | 135 |
| PT | 11 | 1 | 68 | 2 | 82 |
| OS | 5 | 0 | 43 | 0 | 48 |
| HG | 42 | 0 | 3 | 0 | 45 |
| IR | **39** | 5 | 0 | 0 | 44 |
| ZN | 0 | 0 | 40 | 1 | 41 |
| RH | 10 | 0 | 5 | 20 | 35 |
| RE | 1 | 19 | 6 | 1 | 27 |
| TA | 0 | 0 | 0 | 22 | 22 |
| PD | 17 | 0 | 3 | 0 | 20 |
| TB | 0 | 0 | 18 | 0 | 18 |
| SN | 10 | 0 | 0 | 0 | 10 |
| AU | 3 | 1 | 5 | 0 | 9 |
| CR, GA | 0 | 0 | 5, 3 | 0, 2 | 5, 5 |
| HF, ZR, Y, PR | 0 | 0 | 0,0,4,4 | 4,4,0,0 | 4 each |
| U, TI | 0 | 0 | 3, 3 | 0 | 3 each |
| IN, PB | 0, 2 | 0 | 2, 0 | 0 | 2 each |
| CE, AG, LU, SC, SR, YB | 0 | 0 | 1 (LU, SC, YB) | 1 (CE, AG, SR) | 1 each |
| **All** | **252** | **538** | **10,664** | **5,461** | **16,915** |

**Fe dominates everything**: 12,841 of 16,915 element-site rows (75.9%). 52 distinct metal elements
appear in the fine-tune manifest.

### 7.2 Metal × tier, usable subset

| metal | A | B | C | D | All |
|---|---|---|---|---|---|
| FE | 18 | 145 | 5,900 | 1,624 | **7,687** |
| MG | 0 | 0 | 214 | 0 | 214 |
| MO | 0 | 82 | 49 | 23 | 154 |
| BE | 0 | 0 | 130 | 0 | 130 |
| AL | 0 | 0 | 121 | 0 | 121 |
| CO | 14 | 13 | 77 | 10 | 114 |
| W | 0 | 0 | 57 | 52 | 109 |
| V | 0 | 2 | 78 | 18 | 98 |
| CU | 0 | 0 | 19 | 50 | 69 |
| RU | **32** | 5 | 17 | 14 | 68 |
| MN | 0 | 1 | 27 | 4 | 32 |
| ZN | 0 | 0 | 30 | 1 | 31 |
| IR | **28** | 2 | 0 | 0 | 30 |
| NI | 0 | 0 | 23 | 3 | 26 |
| RH | 3 | 0 | 5 | 17 | 25 |
| RE | 1 | 17 | 5 | 1 | 24 |
| OS | 2 | 0 | 13 | 0 | 15 |
| PD | 14 | 0 | 1 | 0 | 15 |
| TB | 0 | 0 | 10 | 0 | 10 |
| PT, HG | 3, 6 | 1, 0 | 4, 2 | 0, 0 | 8, 8 |
| TA | 0 | 0 | 0 | 7 | 7 |
| AU, CR, Y, GA | 1,0,0,0 | 1,0,0,0 | 2,4,4,2 | 0,0,0,2 | 4 each |
| ZR, PR, HF | 0 | 0 | 0,3,0 | 3,0,3 | 3 each |
| AG, CE, IN, LU, SC, U, YB | 0 | 0 | IN,LU,SC,U,YB = 1 | AG, CE = 1 | 1 each |
| **All** | **122** | **269** | **6,802** | **1,834** | **9,027** |

### 7.3 Tier A metals by split and subtype

| metal | test | val | **All** | cobalamin | organo-main-group | transition-metal-organometallic |
|---|---|---|---|---|---|---|
| **RU** | 55 | 4 | **59** | 0 | 0 | **59** |
| **HG** | 36 | 6 | **42** | 0 | **42** | 0 |
| **IR** | 39 | 0 | **39** | 0 | 0 | **39** |
| **FE** | 26 | 4 | **30** | 0 | 0 | **30** |
| **CO** | 19 | 4 | **23** | **15** | 0 | 8 |
| PD | 16 | 1 | 17 | 0 | 0 | 17 |
| PT | 7 | 4 | 11 | 0 | 0 | 11 |
| RH | 10 | 0 | 10 | 0 | 0 | 10 |
| SN | 7 | 3 | 10 | 0 | **10** | 0 |
| OS | 5 | 0 | 5 | 0 | 0 | 5 |
| AU | 3 | 0 | 3 | 0 | 0 | 3 |
| PB | 2 | 0 | 2 | 0 | **2** | 0 |
| RE | 1 | 0 | 1 | 0 | 0 | 1 |
| **All** | 226 | 26 | **252** | 15 | 54 | 183 |

Note **IR has 39 Tier A sites and all 39 are in `test` — none in `val`.** Any val-based early
stopping is blind to iridium. Similarly RH, OS, AU, PB and RE have zero val sites. Conversely, the
3 Tier A metals with meaningful val presence are HG (6), FE (4), RU (4), CO (4), PT (4).

The README's warning holds up numerically: **HG + SN + PB = 54 of 252 Tier A sites (21.4%)** are the
"easy" organo-main-group kind, and HG alone is the second most common Tier A metal.

---

## 8. Known gaps and data-quality traps

### 8.1 `resolution = -1.0` is an undocumented sentinel (measured; NOT in the README)

`finetune/manifest.csv` has **0 nulls** in `resolution`, but **183 rows carry `resolution == -1.0`**
— the only non-positive value present. These are entries with no crystallographic resolution
(NMR / unknown) encoded as `-1` rather than `NaN`.

Because `-1.0 <= 3.0` is `True`, **these rows silently pass the "clean" filter**:

- Of the 8,906 usable rows, **179 have `resolution == -1.0`** (tier C 131, D 47, B 1).
- Tightening the filter to `0 < resolution <= 3.0` gives **8,727** usable rows instead of 8,906:

| tier | excluded_similar_to_A | test | train | val | **All** |
|---|---|---|---|---|---|
| A | 0 | 111 | 0 | 11 | **122** (unchanged) |
| B | 24 | 3 | 154 | 3 | 184 (−1) |
| C | 931 | 902 | 4,769 | 69 | 6,671 (−131) |
| D | 67 | 264 | 1,348 | 71 | 1,750 (−47) |
| **All** | 1,022 | 1,280 | **6,271** | 154 | **8,727** |

**Tier A is completely unaffected** (0 sentinel rows), so published Tier A numbers are safe. The
effect on the training pool is ~2.8% of Tier C train and 3.3% of Tier D train. Decide deliberately
whether to keep NMR structures; do not let the sentinel decide for you.

The other tail is real but extreme: 2,707 rows have `resolution > 3.0` and **18 rows exceed 10 Å**
(largest values: 11.16, 14.06, 17.0, 17.4, 19.0, 26.5, 26.8, **28.0** Å). These are excluded by the
clean filter anyway.

By contrast `pdbbind.csv` encodes the same situation correctly as **NaN (304 rows**, all NMR; all
304 have `fits_512 == True`; by split: train 257, test 24, val 14, excluded 9). Since `NaN <= 3.0`
is `False`, a `resolution <= 3.0` filter would *drop* these — **the opposite behaviour from the
fine-tune manifest**. The two manifests are inconsistent here. The current loader never applies
`usable_only` to PDBbind, so this does not bite today, but it will if someone adds it.

### 8.2 Site extraction losses — `finetune/sites_raw.csv` (16,670 rows)

| `status` | Rows |
|---|---|
| `ok` | **16,511** |
| `ligand_not_found` (ligand residue absent from the mmCIF) | **148** |
| `error: FileNotFoundError … 6ttl.cif.gz` | 2 |
| `error: FileNotFoundError … 8ru7.cif.gz` | 2 |
| `error: FileNotFoundError … 9ktl.cif.gz` | 2 |
| `error: FileNotFoundError … 9ktr.cif.gz` | 2 |
| `error: FileNotFoundError … 8t0q.cif.gz` | 1 |
| `error: FileNotFoundError … 9dzu.cif.gz` | 1 |
| `error: RuntimeError: Grids work only with the standard orientation of crystal frame (SCALEn)` | 1 |
| **total** | **16,670** |

So **159 sites (0.95%) were lost at extraction**: 148 ligand-not-found + 10 file-not-found + 1 parse
error. The file-not-found cases come from **6 distinct mmCIFs missing from the local mirror**:
`6ttl`, `8ru7`, `9ktl`, `9ktr`, `8t0q`, `9dzu` — all recent (6–9 series) entries, i.e. the mirror is
slightly stale relative to BioLiP. These are confirmed absent:
`/nemo/project/proj-datachallenge/2026/proj5-yip/data/pdb_mmcif/{tt/6ttl,ru/8ru7,kt/9ktl,kt/9ktr,t0/8t0q,dz/9dzu}.cif.gz`.

Losses by tier (measured): Tier A lost 6 (all `ligand_not_found`), B lost 26 (24 + 2), C lost 77
(74 + 2 + 1), D lost 50 (44 + 6).

A further **12 `ok` sites were dropped by `40_splits.py`** because the deposited ligand has no
modelled metal atom (`n_metal_atoms < 1`) — a metal-ligand example needs its metal. The complete
list (measured):

| site_id | tier | comp_id | metals | n_lig_heavy |
|---|---|---|---|---|
| `1czm_AAS` | A | AAS | HG | 11 |
| `2foq_B15` | C | B15 | CU | 15 |
| `2fos_B17` | C | B17 | CU | 20 |
| `2fou_B22` | C | B22 | CU | 22 |
| `3fdc_BTF` | B | BTF | FE | 23 |
| `3fvb_HEM` | C | HEM | FE | 42 |
| `5olx_MGF` | C | MGF | MG | 1 |
| `6fro_7MT` | C | 7MT | TB | 29 |
| `6y33_O7Q` | C | O7Q | FE | 17 |
| `6y34_O7Q` | C | O7Q | FE | 17 |
| `6y3q_O7Q` | C | O7Q | FE | 17 |
| `8owc_7MT` | C | 7MT | TB | 29 |

`16,511 − 12 = 16,499` = the manifest. Fully reconciled. This matches the README's "148 / 11 / 12".

### 8.3 SCOPe losses — `pretrain/scope_manifest.csv` (15,129 rows)

| `status` | Rows |
|---|---|
| `ok` | **14,383** |
| `length_filtered` (outside the 40–512 residue window) | **471** |
| `read_error: … No such file or directory` (188 distinct messages) | **275** |
| **total** | **15,129** |

The **275** read errors come from **188 distinct missing PDB entries** — since-obsoleted entries
that ASTRAL 2.08 still references but the current mirror no longer carries (confirming the README).
The worst offenders contribute many domains each: `2j01` (17 domains), `3cu7` (12), `2qam` (8),
`2qal` (5), `1rll`/`1ti6` (4 each). 471 domains were length-filtered, which is a deliberate design
choice, not a failure.

Net SCOPe yield: **14,383 of 15,129 = 95.1%**.

### 8.4 PDBbind — no losses

`pretrain/pdbbind_manifest.csv` has `status == 'ok'` for **all 19,037 rows**, and `pdbbind.csv` also
has 19,037 rows. Nothing was lost.

### 8.5 Metals that are not coordinated by the protein (measured; NOT in the README's tier tables)

`metal_protein_contacts == 0` for **1,767 of 16,499 sites (10.7%)** — the metal has no protein
N/O/S within 3.0 Å. Critically, this is **51.6% of Tier A (130 of 252 sites)**, whose mean contact
count is **0.710** and whose **median is 0**.

This is chemically expected — an organometallic metal is usually saturated by its own Cp\*/arene/CO
ligands and binds the protein through the organic scaffold, not the metal. But it means that **a
training signal or evaluation metric defined on metal-protein coordination geometry is undefined or
degenerate for half the Tier A test set.** The README recommends `metal_protein_contacts` /
`min_metal_protein_dist` to "separate directly coordinated metals from ones that only sit near the
protein" but does not quantify how large that second group is in Tier A. If the stage-2 objective is
metal coordination (as `data.py`'s `metal_res_dist` target suggests), Tier A is partly the wrong
test for it — report coordinated and non-coordinated Tier A sites separately.

`min_metal_protein_dist` has **164 nulls** and a **maximum of 81.48 Å**. An 81 Å metal-to-protein
distance is not a binding site in any useful sense; it indicates the ligand instance chosen from
BioLiP sits in a different part of a large assembly from the receptor chains selected. The number of
rows with implausibly large values was not quantified beyond the maximum — **worth checking before
using this column as a filter.**

### 8.6 No missing files among manifest rows

Every `protein_path`, `pocket_path`, `ligand_path`, `path` and `sdf` in all four path-bearing tables
resolves to an existing file — 16,499 + 16,499 + 14,383 + 19,037×3 + 1,066 checks, **0 missing**
(§2.5). The gaps in §8.2–8.3 were all filtered out before the manifests were written, so a training
run will not hit a `FileNotFoundError` from the manifests.

### 8.7 Things that remain ambiguous or unmeasured

- **The fraction of null `smiles` in `tmqm.parquet`** was not measured (the first row sampled has
  `smiles: None`). Check before relying on tmQM SMILES.
- **`metals` is null for 8 of 1,066 rows** in `ccd_metal_ligands.csv`, and `formula` for 1. The
  cause was not investigated. No fine-tune manifest row has a null `metals`.
- **`affinity` in `pdbbind.csv` is an unparsed string** (`Kd=49uM`, `IC50>100mM`, …) with 6,796
  distinct values and mixed measurement types and operators. It is **not** usable as a numeric
  target without writing a parser that handles `=`/`>`/`<`/`~` and unit conversion.
- **The 1 `RuntimeError` (SCALEn)** site was not identified by name — `sites_raw.csv` records the
  message but the job did not extract the corresponding `site_id`.
- **How many rows have implausible `min_metal_protein_dist`** (see §8.5) was not quantified.
- **Whether the 183 `resolution == -1.0` rows are NMR, cryo-EM or simply unparsed** was not
  determined; only that `-1.0` is the sole non-positive value.

---

## 9. Practical guidance per planned use

All counts below are *measured* via the exact `ComplexDataset` filter chain (§5.3).

### Stage 1 — pre-training, protein-only

Paper samples SCOPe and PDBbind equally *(README)*.

| Goal | Source + split | Filter | **Items** |
|---|---|---|---|
| Reproduce the paper | `scope`, `split_no_exclusion == 'train'` | none applicable | **12,983** |
| Reproduce the paper | `pdbbind`, `split_no_exclusion == 'train'`, `protein_only=True` | `max_tokens=512` | **13,836** |
| Honest (Tier-A-safe) | `scope`, `split == 'train'` | none applicable | **12,822** |
| Honest (Tier-A-safe) | `pdbbind`, `split == 'train'`, `protein_only=True` | `max_tokens=512` | **11,091** |

Validation: `scope` val 716, `pdbbind` val `protein_only` 524 (identical under both split columns).

Choosing honest over paper-faithful costs **161 SCOPe domains (1.3%)** and **2,745 PDBbind proteins
(19.8%)**. SCOPe is nearly free to protect; PDBbind is not.

With `sample_weight`, the effective sizes are much smaller: SCOPe train ≈ 8,249 clusters, PDBbind
train ≈ 1,813 clusters. **Use the weighted sampler, and size epochs by clusters, not rows.**

### Stage 2 — pre-training on complexes (protein + ligand)

| Goal | Source + split | Filter | **Items** |
|---|---|---|---|
| Reproduce the paper | `pdbbind`, `split_no_exclusion == 'train'` | `max_tokens=512` | **13,410** |
| Honest (Tier-A-safe) | `pdbbind`, `split == 'train'` | `max_tokens=512` | **10,761** |

Val 514, test 693 (identical under both columns). Only 63 PDBbind ligands contain a metal, so stage 2
teaches general protein-ligand geometry, not metal chemistry.

The README's recommended route is: **stage 1 with `split_no_exclusion` to reproduce, then switch to
`split` for the stage-2 evaluation.** Be aware that *switching the column later does not undo
anything* — if the stage-1 weights were trained on `split_no_exclusion`, the model has already seen
the Tier A homologs and every downstream Tier A number inherits that contamination. **If the goal is
an honest Tier A result, use `split` from stage 1 onwards.** Train two base models if both the
paper reproduction and an honest Tier A number are wanted.

### Stage 3 — metal fine-tuning (tiers B, C, D only)

`ComplexDataset('finetune', 'train', tiers=['B','C','D'], usable_only=True, max_tokens=512)`:

| Source + split | Tier filter | **Items** | Independent clusters |
|---|---|---|---|
| `split == 'train'`, usable | B+C+D | **6,444** (B 155, C 4,895, D 1,394) | 667 (B 14, C 436, D 217) |
| `split_no_exclusion == 'train'`, usable | B+C+D | **7,470** (B 179, C 5,830, D 1,461) | — |
| `split == 'train'`, usable, strict `0 < res ≤ 3` | B+C+D | **6,271** (B 154, C 4,769, D 1,348) | — |

Validation: `split == 'val'`, usable, B+C+D = **143** (B 3, C 69, D 71) across 36 clusters.

Notes:
- **Tier B is effectively unusable as a separate curriculum stage**: 155 usable train sites in only
  **14 clusters**, and val/test of 3 sites each. Treat Tier B as a flavour of the training mix, not
  as something whose performance can be measured.
- The README suggests a **tier curriculum** (B → C → D or similar). With 436 C clusters and 217 D
  clusters this is feasible for C and D; a B-only phase would overfit 14 clusters immediately.
- **Use `sample_weight`.** 6,444 train rows represent only 667 independent clusters — a 9.7×
  redundancy — and 57% of Tier C is HEM.
- Consider also de-duplicating by `comp_id`: `sample_weight` controls protein redundancy, not
  ligand redundancy, and the two are not the same problem.

### Tier A testing

| Metric | Value |
|---|---|
| Tier A usable test sites | **111** |
| …independent clusters | **25** |
| …distinct PDB entries | 109 |
| …distinct ligand components | 79 |
| Tier A usable test, `transition_metal_organometallic` only | **99** |
| …independent clusters | **19** |
| …distinct ligand components | 72 |
| Tier A usable val sites | **11** (5 clusters, 10 components) |
| Tier A usable total (val + test) | 122 (30 clusters) |

- `tiers=['A']` with `split='train'` **raises `ValueError`** — correct, by design.
- Report on **`transition_metal_organometallic`** separately (99 sites / 19 clusters). The other 12
  usable test sites are 7 cobalamin + 5 organo-Hg/Sn, which the README calls easy and
  over-represented. Measured, they are no longer over-represented *after* the usability filter
  (organo-main-group drops from 45 to 5 test sites, because 38.9% of Tier A is `lig_complete=False`)
  — but they remain chemically unrepresentative.
- **The real sample size is 19–25 independent clusters, not 111 sites.** Any confidence interval
  must be computed over clusters. A difference of a few successes is noise.
- Tier A val is **11 sites in 5 clusters** — far too small for model selection. Select on tiers
  B/C/D val (143 items) and treat Tier A val as a smoke test only.
- If organometallic *training* data is wanted, the README's suggestion is to take it from the Tier A
  **val** clusters and keep Tier A test strict — that is 11 usable sites in 5 clusters, which is very
  little. Re-splitting via the `cluster` column is the alternative, at the cost of shrinking the
  already small test set.
- Coverage caveat: of the usable Tier A test set, IR (28 usable sites) has **no val counterpart at
  all**, and the dominant metals are RU 32, IR 28, FE 18, PD 14, CO 14 (§7.2).
- **Half of Tier A has no metal-protein coordination contact** (§8.5) — split the report by
  `metal_protein_contacts > 0` if the metric is coordination geometry.

### Cross-cutting recommendations

1. **Pick the split column once, at stage 1, and record it in the run config.** The distinction is
   invisible downstream and silently invalidates Tier A claims.
2. **Always pass `sample_weight` to the sampler**, especially for the fine-tune set (12.9×
   redundancy).
3. **Decide the `-1.0` resolution question explicitly** (§8.1) — it is 179 of the 8,906 usable rows.
4. **Budget 512 tokens if at all possible.** 384 is survivable for C and D but removes 75% of
   usable Tier B and cuts the Tier A test set from 111 to 90.
5. **Quote Tier A results with cluster counts, not site counts.**
