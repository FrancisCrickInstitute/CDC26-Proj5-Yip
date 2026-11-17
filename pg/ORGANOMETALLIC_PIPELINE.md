# Organometallic AtomFlow — architecture and two-stage training procedure

Scope: the organometallic extension of AtomFlow (`CDC26-Proj5-Yip-organometallic.zip`,
extracted at `pg/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow`), and the
two-stage procedure built around it. This is **not** `pg/atomflow/`, which is the
from-the-paper reimplementation documented in `pg/ARCHITECTURE.md`.

Everything labelled *measured* was run on NEMO and is reproducible with the commands in
§8. Everything still open is in §7, stated as open rather than glossed.

---

## 1. Why two stages

The goal is a model that designs protein pockets around **organometallic** ligands —
η⁵-Cp, η⁶-arene, M-aryl, M-alkyl. The obstacle is data:

| | organyl M–C | M–CO | M–CN | carbide | rows |
|---|---|---|---|---|---|
| **Tier A** organometallic | **944** | 38 | 0 | 0 | 252 |
| **Tier B** carbonyl/cyanide/carbide | **0** | 447 | 511 | 108 | 396 |
| **Tier C** coordination complex | 0 | — | — | — | 10,664 |
| **Tier D** inorganic cluster | 0 | — | — | — | 5,187 |

*Measured over the CCD bond graph; verified independently against the manifest.*

**Tier A is the only organometallic data in the package, and it is the test set.** The
tiers are disjoint chemistries assigned per CCD component by `classify()` in
`scripts/scan_ccd_metal_ligands.py` (`organyl > 0` → A, else CO/CN/carbide → B), not
strong/weak versions of one another. There is no reserve pool: BioLiP holds 246 PDB entries
with an organometallic ligand and Tier A already uses 239.

So the design splits the problem:

- **Stage 1** learns organometallic chemistry from **tmQM** — 108k isolated
  transition-metal complexes with no protein, so Tier A cannot leak. Only the *new*
  organometallic input columns train; everything the protein pre-training produced is
  frozen bit-exactly.
- **Stage 2** learns pocket + ligand co-diffusion from **tiers B/C/D**, which is a
  metal-*generic* fine-tune. A tmQM co-mix keeps a gradient on the Stage 1 chemistry,
  which Stage 2's own data does not contain.
- **Tier A is reported as zero-shot transfer**, over 19–25 independent clusters. Never as
  a fine-tuned result.

---

## 2. Architecture: what the surgery actually does

`atomflow/model/weight_surgery.py::upgrade_state_dict_for_organometallics` does **not add
modules**. It widens existing weight matrices and zero-fills the new columns, so the
upgraded model reproduces upstream `atomflow.pt` bit-exactly on day 0.

| tensor | before → after | where the new columns go |
|---|---|---|
| `linear_seq_s.weight` | 80 → 100 `extra_feat` | **spliced mid-matrix**, immediately before the trailing `[entity_type(2), fixed_mask(1)]` |
| `linear_seq_z_i.weight` | same | same |
| `linear_seq_z_j.weight` | same | same |
| `linear_pair_z.weight` | 5 → 9 `pair_feat` | **appended** at the end |

The splice position is forced by `FeatureEmbedder.forward`, which builds
`seq_feat = concat([t_emb(64), extra_feat, entity_type(2), fixed_mask(1)])`. Appending at
the very end would misalign the last three columns.

**Day-0 parity is verified**, not assumed: `test_05_weight_surgery_bit_exact_day0_parity`
passes (`< 1e-6` max difference on organic ligands). Because the new columns start at zero,
a Stage 1 model is exactly *upstream AtomFlow + a learned organometallic correction*, and
parity stays checkable at any point by zeroing those columns again.

### 2.1 Consequence for freezing — the part that is easy to get wrong

"Train only the new projections" **cannot** be expressed as `requires_grad` on a module:

- Freezing the `Linear` freezes the new columns too → nothing learns.
- Leaving it unfrozen trains the 80 protein-learned columns alongside the 20 new ones →
  precisely the corruption Stage 1 exists to prevent.
- `--freeze_pair_stack` in `train_organometallic.py` is module-level and does neither.

`pg/train_tmqm_stage1.py` implements **column-slice gradient masking**: every parameter
frozen, then a `register_hook` on those four weights that zeroes every gradient column
outside the new slice. The ranges are derived from the surgery's own change log
(`new_column_slice()` mirrors it branch for branch) rather than hard-coded, because masking
the wrong columns fails silently in both directions.

Resolved at runtime (measured): slices `[144:164]` on the three seq projections and `[5:9]`
on the pair projection. The four widened tensors hold 86,656 parameters in total, but the
backward hook zeroes every gradient column outside the new slice, so the **effective
trainable count is 10,752 of 5,736,024 (0.187 %)** -- 20*(256+128+128) + 4*128 -- and
`verify_only_new_columns_moved()` asserts the other 75,904 stay bit-identical. Do not quote
86.7 K / 1.5 % as the trainable count: that is tensor numel, not maskable parameters.

### 2.2 Feature population — checked, not assumed

If the data pipeline never populated the new columns, Stage 1 would be a silent no-op.
Measured on Fe/Ru/Mn tmQM complexes: **12–15 of the 20 new `extra_feat` columns** and 1–3
of the 4 new `pair_feat` channels carry signal on every complex. On Stage 2 ligands:
HEM → 14 new columns, ICS (Fe+Mo) → 13 plus pair channels 5 and 6.

---

## 3. Patches to the vendored archive

Five, all in `pg/organometallic/patches/` with a per-patch rationale, each with a `.bak`
beside the original file. The archive is not committed: it carries a 23 MB checkpoint, the
repo already tracks AtomFlow at `AtomFlow_ICLR2026/`, and diffs avoid colliding with the
parallel metal work on `ruan-infrastructure` (62947e7) and `lectria-metal-extension`.

**Environment (restore intended behaviour):**

- `attention_core`, `structure_module` — two unguarded module-scope imports of the OpenFold
  CUDA extension `attn_core_inplace_cuda`, each used at one call site behind a flag that is
  off by default, each with a pure-torch fallback. Unpatched, the package will not import.
- `conformer_engine` — RDKit 2026.09 moved `DoTriangleSmoothing` from
  `rdkit.Chem.rdDistGeom` to `rdkit.DistanceGeometry`; unpatched, the whole SMILES → 3D
  path raises `AttributeError`.

**Numerics (these change loss computation):**

Both fix one defect: **the loss VALUE was finite while its GRADIENT was NaN**, so
`train_organometallic.py` could not take a single training step and nothing warned about
it. Measured: 1098 of 1100 parameters received non-finite gradients, on *both* ligand-only
tmQM and a real protein+ligand record through the shipped `OrganometallicComplexDataset` —
so this blocked the script's own documented use case, not only ours.

- `flow` — **root cause.** `smoothlddt_loss` was fed
  `Rigid.from_tensor_4x4(...).to_tensor_7()`; the rotation→quaternion conversion
  (`rot_to_quat`) has non-finite gradients for some rotations. `smoothlddt` is the only
  loss term taking the quaternion form — `fape` consumes the 4×4 directly, which is exactly
  why only this term failed. The loss reads only `[..., 4:]` (translations), so the
  round-trip was never needed.
- `utils` — secondary. `torch.linalg.norm` has a 0/0 gradient at zero input and the
  diagonal of that difference matrix is identically zero. The diagonal *is* masked, but
  masking the forward value does not help: in backward, `0 × NaN = NaN`.

Note the base config (`app.build_default_config`) ships **every** loss weight at 0.0
including `smoothlddt`; `build_base_config()` in `train_organometallic.py` enables it at
0.5, so the defect was only ever reachable through the fine-tuning script.

### 3.1 Parity suite

`python -m unittest tests/test_organometallic_pipeline.py -v` → **5 of 6 pass**, including
`test_05` (weight surgery day-0 parity), `test_02` (ferrocene η⁵, 10 HAPTIC_PI edges),
`test_04` and `test_06`.

`test_03` fails **on its own assertion, not on the code it tests**: it checks `det(R) == 1`
across *all* tokens including the 16 masked-out dummy protein tokens that `make_mol_rigid`
correctly leaves as zero matrices. Measured — every failing case shows exactly 16 zeros and
det = 1.0 for every real molecule token (Cisplatin 5, Cymantrene 12, NHC_Au_Cl 9, ZN 1).
Left unfixed: narrowing a test assertion is a judgement call, not a compatibility fix. The
one-line fix is to index `dets` by `is_mol` before comparing.

---

## 4. Data

### 4.1 Stage 1 — tmQM (`pg/tmqm_export.py`)

| | |
|---|---|
| source | `data/processed/ligands/tmqm.parquet`, 108,541 CSD complexes, GFN2-xTB geometries |
| kept | 4–160 atoms (median 63) → 107,991 eligible; 550 skipped on size |
| written | **102,557 train / 5,434 val**, 334 MB |
| metals | 30 distinct — Ni 10,848, Pd 10,624, Ru 9,766, Pt 8,221, Zn 7,421, Fe 5,651 … |
| format | `.xyz` per complex, sharded two deep (`structures/WE/WELROW.xyz`) |
| split | grouped by `stoichiometry`, so one composition never straddles train/val |

**Trap:** the parquet is **sorted by metal**. A bare `--limit` returns only Y/Sc/La. Use
`--sample` for any partial export.

### 4.2 Stage 2 — tiers B/C/D (`pg/stage2_build_index.py`)

| | |
|---|---|
| selection | tiers B,C,D · `split == train/val` · `fits_512` · `lig_complete` · `0 < resolution ≤ 3.0` · `n_tokens ≤ 512` |
| selected | 6,271 train (C 4,769 / D 1,348 / B 154) · 143 val |
| **written** | **6,271 train · 143 val — no failures** |
| clusters | 641 train · 35 val · **0 overlap** |
| size | 1.6 GB |

Two non-obvious requirements, both verified:

- **`split`, never `split_no_exclusion`.** 23 PDBbind rows carry organometallic ligands;
  all 23 are `excluded_similar_to_A` under `split` but `train` under `split_no_exclusion` —
  and all 23 PDB ids **are themselves Tier A sites** (19 test, 4 val). A paper-faithful run
  using `split_no_exclusion` trains directly on Tier A test crystals.
- **`0 < resolution ≤ 3.0`.** `resolution == -1.0` is an undocumented sentinel (183 rows).
  Since `-1.0 <= 3.0` is true it passes the loader's own filter; the strict form removes
  179 such rows from the B/C/D pool.

**Chain ids are renamed, and must be.** PDB stores the chain id in a single column (22);
mmCIF `auth_asym_id` may be longer — `3g`, `1A`, `10`, `c3`. gemmi truncates on write, so
the index kept asking for `3g` in a file that now said `g`, giving an empty protein entity
and an `IndexError` deep inside `process_data`. **101 of 6,414 sites (1.57 %)** hit this.
Worse, for **12 of them two kept chains truncate onto the same letter**, merging two
distinct chains into one *with no error at all* — a corrupt structure that trains happily.
`cif_gz_to_pdb` now renames chains to enumerated single characters (`3g → A`;
`1E,1F,1Y → A,B,C`) and returns the mapping; the index stores `chain_id` **as written** and
keeps the manifest spelling in `chain_id_original`. Collisions are impossible by
construction. Verified on 7 known-bad sites, all fixed.

The same fix also removed a failure class that looked unrelated. An earlier build lost 23
train sites to a `cif2pdb` RuntimeError, logged as an open item with the cause undiagnosed.
It was the same root cause from the other side: gemmi refused to *write* structures whose
chain ids it could not represent in one column. After renaming, the rebuild wrote **6,271
of 6,271** train sites with zero failures. One fix, two failure classes — a build-time
error and a silent load-time corruption.

**Protein conversion is metal-safe** — checked rather than argued. `process_pdb` does a
plain-text `open()` and cannot read `.cif.gz`, so every protein is converted with gemmi.
Measured over 300 random Stage-2 train sites: **0 contain any metal atom**, and
`remove_ligands_and_waters()` removes **0 residues**. Every metal lives in the `ligand.sdf`,
which is copied byte-for-byte. No mmCIF/mol2 route is needed. *If the layout ever changes
so a metal sits in the protein file, this stops being true* — PDB mangles 2-letter metal
names (`CA` calcium vs `CA` α-carbon) and `pg/vendor/preserve_pdb_metals.py` becomes
relevant. Re-running the check is cheap.

---

## 5. Stage 1 — tmQM ligand-only warm-up

**Objective.** Teach the 20 new `extra_feat` columns and 4 new `pair_feat` channels
organometallic 3-D chemistry, without touching a single protein-learned weight.

**Why tmQM works despite having no protein.** The trainer's own
`OrganometallicComplexDataset` hard-requires `rec["protein_pdb"]`, so Stage 1 needs its own
dataset. Verified end to end: `make_complex_feature` is entity-agnostic and a molecule-only
entity list yields `extra_feat (N,100)`, `pair_feat (N,N,9)` with 100 % valid
`fape_frame_idx` and finite `pseudo_beta`.

```bash
sbatch pg/stage1_tmqm.sbatch     # ga100, 12 h, 10000 optimizer steps
```

Key settings and why:

- `--batch-size 1` — **forced.** `FeatureEmbedder.forward` tiles the time embedding with
  `torch.tile(t_emb, (1,) + seq_idx.shape[1:] + (1,))`, a 3-element spec against a 2-D
  `t_emb`, which torch reads as `(1, B, D)` → `(1, B*N, D)`. That matches `extra_feat`
  `(B, N, D)` only at `B == 1`; at `B == 2` it raises *"Expected size 1 but got size 2"*.
  The shipped padding collate implies otherwise, and the documented `--batch_size` is
  misleading. Effective batch comes from `--accum`.
- `--accum 8`, `--lr 1e-4`, `gradient_clip_val=1.0`.
- `--ckpt-every 250` — **required.** One epoch over 102,557 complexes at batch size 1 never
  completes in any realistic budget, so Lightning's default epoch-end checkpointing would
  save nothing and a time-out would lose the whole run.
- `--max-steps 10000` — `max_steps` counts **optimizer** steps, so each is 8 forward/
  backward passes. Measured ~0.33 optimizer steps/s ⇒ ~14 k in 12 h; 10 k leaves margin.
- `--val-every 250` — **required, and the reason is not obvious.** Lightning validates at
  epoch end, and one epoch here never completes, so the default schedule means a 12 h run
  finishes having produced *no validation signal at all*. That matters more than it sounds:
  training loss is logged as a **single-batch** value at batch size 1, over complexes
  spanning 19–160 atoms, so it is dominated by which molecule landed on that step. Measured
  over 750 steps of an exploratory run, mean loss went 1.982 → 2.075 and mean fape
  0.408 → 0.440 — i.e. *no signal either way*, not evidence of failure. The fixed val
  subset is the only thing that can answer whether the new columns are learning. Do not
  tune the learning rate off the training curve.

**Self-check.** The run ends by verifying that every frozen tensor is bitwise unchanged,
that the old columns of the four expanded tensors are bitwise unchanged, and that the new
columns *did* move (if they did not, no gradient reached them). Measured on the smoke run:

```
linear_seq_z_i.weight: new columns moved by max 7.520e-04
linear_seq_z_j.weight: new columns moved by max 7.167e-04
linear_seq_s.weight:   new columns moved by max 6.904e-04
linear_pair_z.weight:  new columns moved by max 5.484e-04
PASS: only the new organometallic columns changed; every protein-learned weight is bit-identical.
```

Output: `pg/runs/stage1_tmqm/atomflow_stage1_tmqm.pt` plus step checkpoints.

---

## 6. Stage 2 — pocket + ligand co-diffusion, co-mixed

**Objective.** Full co-diffusion on protein–metal complexes. Nothing is frozen (pass
`--freeze-pair-stack` only for a low-data adapter variant).

**Why the co-mix exists.** Stage 2's data has **zero organyl M–C bonds**, and Stage 2
unfreezes the columns Stage 1 trained. Training them where the signal is absent lets them
drift back toward their zero initialisation — *silently undoing Stage 1 while every loss
curve looks healthy*. Mixing ligand-only tmQM back in keeps a gradient on that chemistry.

```bash
python pg/train_stage2.py \
    --atomflow-root pg/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow \
    --stage2-dir pg/organometallic/stage2 \
    --tmqm-dir   pg/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  pg/runs/stage1_tmqm/atomflow_stage1_tmqm.pt \
    --out-dir    pg/runs/stage2
```

Design points:

- The mix is a **deterministic schedule**, not a per-draw coin flip: each Stage 2 record
  appears exactly once per epoch and tmQM records are added to hit the fraction exactly, so
  proportions are exact and reproducible across workers and restarts.
- **Validation stays pure Stage 2** — mixing ligand-only items into val would blur the
  question Stage 2 must answer.
- `--init-ckpt` is **auto-detected** from tensor shapes: a Stage 1 export is already widened
  and loads directly; raw `atomflow.pt` goes through the surgery.
- `--tmqm-frac 0` is the control to compare against, and the comparison is the point: it
  tells you whether the co-mix is doing anything.
- **Bad records are skipped, not fatal.** The shipped `OrganometallicComplexDataset` raises
  `RuntimeError` when a record fails to load, which is exactly how an overnight run dies at
  hour three on one unreadable file. `MixedDataset` logs the record and substitutes the
  next usable one, aborting only if 25 consecutive records fail. Every skip is appended to
  `skipped_records.tsv` in the output directory — worker processes keep their own counters,
  so the file is the only honest aggregate — and the run ends with a count, a breakdown by
  error type and the percentage of planned samples. This is how the chain-id bug above was
  found: the skip report named `9fq7_HEM`, and that one name led to all 101 affected sites.

Smoke-tested: 8 steps, loss 2.369 / fape 0.674 / coord_fape 0.841, all finite, 5.7 M
trainable (nothing frozen).

---

## 7. Open items

1. **Stage 1 has not converged, and has produced no validation signal yet.** Over 750 steps
   of an exploratory run, mean loss went 1.982 → 2.075 and mean fape 0.408 → 0.440: no
   signal in either direction, on a single-batch metric that cannot carry one. The budgeted
   run now validates every 250 steps; judge from that curve, not this one.
2. ~~The co-mix is untested.~~ Smoke-tested and passing; see §6.
3. **Metal–metal perception unused.** Geometry finds M–M bonds in 49.5 % of Tier B and
   95.8 % of Tier D ligands, absent from every `.sdf`. Whether that is genuine cluster
   chemistry or over-perception at the ~3.09 Å Fe–Fe threshold is **unverified** — do not
   enable it without checking.
4. ~~23 Stage 2 sites lost to `cif2pdb` RuntimeError.~~ Same root cause as the chain-id
   bug; the rebuild writes 6,271 of 6,271 with no failures. See §4.2.

   The sampling warning that came out of it stands, because this project has now been
   bitten by it twice: **do not validate by taking the head of these files.**
   `tmqm_*.json` inherits the parquet's metal ordering (its first 400 records are all
   Y/Sc/La, the simplest chemistry present) and `stage2_*.json` is in site-id order. A
   400+400 head-scan reported zero failures while a 16-record *random* draw hit a bad
   record immediately. Sample randomly.
5. **`test_03` assertion** — see §3.1.
6. **Tier A is small.** 111 usable test sites but only **25 MMseqs2 clusters** (19 for the
   organometallic subset); val is 11 sites in 5 clusters, unusable for model selection.
   Several metals (Ir, Rh, Os, Au, Pb, Re) appear only in test. Report cluster counts, not
   site counts.
7. **Evaluation protocol not written.** Tier A zero-shot needs a defined metric set and a
   statement of what "success" is, agreed before the numbers exist.

---

## 8. Reproduce

```bash
# environment: pg/atomflow-ref has every AtomFlow dependency; pg/.pixi does not
REF=pg/atomflow-ref/.pixi/envs/default/bin/python
AF=pg/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow

# parity suite (expect 5/6; test_03 is a test bug, §3.1)
cd $AF && $REF -m unittest tests/test_organometallic_pipeline.py -v

# data
sbatch pg/tmqm_export.sbatch       # -> organometallic/tmqm_full   (102,557 + 5,434)
sbatch pg/stage2_build.sbatch      # -> organometallic/stage2      (6,248 + 143)

# does the ligand-only path work, and do the NEW columns populate?
$REF pg/probe_tmqm_ligand_only.py --atomflow-root $AF \
     --index pg/organometallic/tmqm_full/tmqm_train.json --n 5

# if a NaN ever reappears: names the first stage and loss term to go non-finite
$REF pg/diag_stage1_nan.py --atomflow-root $AF \
     --index pg/organometallic/tmqm_full/tmqm_train.json \
     --data-dir pg/organometallic/tmqm_full --init-ckpt $AF/checkpoint/atomflow.pt

# training
sbatch pg/stage1_tmqm.sbatch
$REF pg/train_stage2.py --smoke ...        # smoke first — see §7.2
```

Related documents: `pg/DATA_INVENTORY.md` (full data audit),
`pg/STAGE2_DATA_OPTIONS.md` (why B/C/D and nothing else),
`pg/ARCHITECTURE.md` (the separate from-the-paper reimplementation).
