# Preprint: Coordination-Aware Featurisation for Atomic Flow Matching

LaTeX source and figures for the organometallic AtomFlow preprint.

## Files

| file | what it is |
|---|---|
| `main.tex` | the paper |
| `refs.bib` | bibliography; every entry verified against a retrieved DOI/arXiv record |
| `figures/fig*.pdf` | figures for LaTeX (vector) |
| `figures/fig*.png` | the same figures for the web version |
| `make_figures.py` | builds all six figures from `paper_data.json` + `column_growth.txt` |
| `make_figures.sbatch` | runs the above on a compute node |
| `paper_data.json` | every number the figures use, collected from `runs/` and `reports/` |
| `paper_data.py` | regenerates `paper_data.json` |
| `column_growth.txt` | Stage 1 weight-surgery evidence (job 64087204) |
| `column_growth.sbatch` | regenerates the above from the Stage 1 checkpoints |
| `split_audit.py` | audits the Stage 2 / Tier A indices against the shared split manifest |
| `build_paper.sbatch` | compiles `main.pdf` |
| `fix_counts.py`, `fix_counts2.py` | one-off corrections to the trainable count outside `paper/` |

Web version of the same paper: <https://claude.ai/artifact/6XhdG4bBcBFnFNu4Kt4Mxy>

## Rebuilding

There is no system `pdflatex` on NEMO; texlive is a module, and its tree lives on `/camp`, so
**the first pdflatex pass takes roughly 35 minutes of NFS reads**. The sbatch asks for 2 hours.

```bash
cd /nemo/project/proj-datachallenge/2026/proj5-yip/pg
sbatch paper/column_growth.sbatch     # only if Stage 1 checkpoints changed
sbatch paper/make_figures.sbatch      # figures  (~40 s)
sbatch paper/build_paper.sbatch       # main.pdf (slow, see above)
```

Refresh the figure data first if any run changed:

```bash
$PG/.pixi/envs/default/bin/python -I paper/paper_data.py
```

**Do not overwrite `main.tex` while a build job is running.** Job 64091106 failed with a
`Runaway argument?` error on corrupted input (`nichol202anking flips`) because an upload raced
the job's read of the file. The file was intact; the reader was not. Wait for the job, or chain
with `--dependency=afterany:<jobid>`.

## BEFORE SUBMITTING — things a human must check

### 1. The author line

`main.tex` carries a collective byline:

> Prajwal Ghimire\* and the Crick Data Challenge 2026 Project 5 Team

with a marked `TODO` above `\author{}`. Replace with the individual author list and affiliations,
keeping P.G. first and corresponding. The *Author contributions* section needs the same treatment.

### 2. Bibliography entries marked `CHECK:` in refs.bib

- **`kim2026metallohydrolases`** — Nature online-first 2025-12-03 but issued in volume 649 (2026).
  We use `year = 2026` to match the volume/pages. The DOI is unambiguous either way.
- **`falcon2019lightning`** — the DOI is the *version* DOI for release 0.7.6. Replace with the
  Zenodo DOI of the Lightning version actually used.
- **`rdkit`** — no canonical paper. Add the Zenodo DOI of the release used.
- **`kneiding2023tmqmg`** — its title string was never printed verbatim by any source consulted.
  **It is currently uncited, so it does not render.** Verify the title at
  <https://doi.org/10.1039/D2DD00129B> before citing it.

Full author lists for the large multi-author papers were filled from standard form after verifying
title, journal, volume, pages, year, DOI and first/last author. Pull BibTeX from each DOI via
Crossref if you want them bulletproof.

### 3. Three attribution traps, already handled — do not "fix" them

- **Skalse et al.** is *"Defining and Characterizing Reward **Gaming**"* in the NeurIPS 2022
  proceedings and *"...Reward **Hacking**"* on arXiv. We cite the proceedings title.
- **Ho & Salimans** classifier-free guidance was never a NeurIPS conference paper; only a short
  version appeared at a 2021 workshop. Cited as an arXiv 2022 preprint.
- **Genie**: the model name does not appear in the title of Lin & AlQuraishi's ICML 2023 paper.

## Findings that shaped the paper

### The coordination metric has a ceiling — this reversed a conclusion

The generator fills 5 of 37 atom slots per protein token (N, CA, C, O, CB), leaves 32 exactly
zero, and defaults the residue type to zero, so **every residue is emitted as ALA**. The
side-chain angle head is commented out and psi is hardcoded. Verified across all 52 generated
structures in this project, in 12 run directories:

```
union of ATOM names    = {C, CA, CB, N, O}
union of residue names = {ALA}
```

`evaluate_generated_complex` counts 12 donor atom names; **10 of them are unreachable** (His
ND1/NE2, Cys SG, Asp OD1/OD2, Glu OE1/OE2, Met SD, Ser/Thr OG/OG1). The two that remain —
backbone O and N — reach 2.65 Å of a metal only under collapse:

| donors | severe clashes | sampler violation | arm |
|---|---|---|---|
| 9–10 | 58–85 | 18.3–51.4 | original fine-tune |
| 3–4 | 135–278 | 29.1–54.0 | original fine-tune |
| 0–2 | 0–39 | 1.2–3.7 | corrected arms |
| 0–1 | 0–3 | 2.8–3.7 | base |

So an earlier draft's "the objective remains unmet" was wrong: it is **unmeasurable**, and the
metric is anti-correlated with success over most of its range. The step-10000 "donor uptick" that
an earlier draft read as encouraging is a backbone atom approaching the metal — a mild warning.

Fixing this needs a sequence-design step (`$AF/atomflow/design/ligandmpnn_wrapper.py` exists and
is never imported by `generate_structures.py`) and a side-chain-donor metric.

Related: any row with `sampler_violation > 20` is a structure the rejection loop failed three
times and emitted anyway (`flow.py:256-259`).

### The split audit came back clean

`split_audit.py` joins our indices onto `data/processed/finetune/manifest.csv` (100 % match by
`name` ↔ `site_id`):

```
stage2 train 6,271 items -> split = train under BOTH columns; 641 clusters
stage2 val     143 items -> 35 clusters; shared with train: 0
tierA test     111 items -> all split = test; 25 clusters
train items sharing an MMseqs2 cluster with a Tier A site: 0
```

The manifest's two split columns are not interchangeable and training under the wrong one cannot
be repaired afterwards. We are on the stricter one, so Tier A zero-shot is genuine.

### Attribution corrections

- The premise of §2.4 — AtomFlow's network never sees which element a ligand atom is — was stated
  in the project's planning document before this work. We verify it; we did not discover it. The
  2.65 Å donor criterion was proposed there too.
- **Zero-initialised weight surgery was implemented independently and contemporaneously** by a
  colleague (147→165, +9,216 params). The novelty claim for the surgery itself is dropped.
- A colleague's diagnosis of the **base** clash term (radius keyed on the first letter of the atom
  name; uniform 1.5 Å for `*MolAtom`; penalises coordination below 2.55 Å) is credited. It does
  **not** confound our 30:1 figure: `calculate_loss` (`flow.py:365-461`), which is what the sampler
  calls at `:355`, carries the metal branch at `:410-444` with per-element vdW radii and a 1.80 Å
  metal floor, and `calculate_training_loss` merely delegates to it.

### Facts corrected against the code while writing methods

- The Evoformer is configured but **never instantiated**; the core is a 16-block
  `TemplatePairStack`. Do not write "14 Evoformer blocks".
- The 4 structure-module blocks are **4 iterations of one shared module**.
- `coord_fape` is weighted `w_fape * 0.5` **inside** the FAPE term, not via `coord_weight`.
- Loss-weight lookups use an `or`-fallback, so a configured `0.0` becomes the hard-coded default.
  The shipped and fine-tuning configs differ in exactly one *effective* weight (violation,
  0.1 vs 0.05).
- The flow-time convention is **t = 1 noise, t = 0 data**, the reverse of most of the literature.
- The Stage 1 trainable count is **10,752 of 5,736,024 (0.187 %)**, not 86.7 K / 1.5 %. The larger
  figure is the numel of the four tensors carrying `requires_grad`; the gradient mask holds all
  but 10,752 bit-identical. `ORGANOMETALLIC_PIPELINE.md` and `stage1_column_growth.py` were
  corrected to match.

## Figure provenance

Every figure is generated from `paper_data.json`, collected directly from the run directories. No
number in any figure is typed by hand.

| figure | data source | job |
|---|---|---|
| 1 architecture | hand-drawn schematic; numbers from the code | — |
| 2 weight surgery | `column_growth.txt`, `runs/stage1_tmqm/lightning_logs` | 64087204 |
| 3 anti-correlation | `runs/stage2/lightning_logs`, `reports/binder_designs_2026-11-13` | 63971728, 63974602 |
| 4 diagnosis | `reports/diagnosis_2026-11-13/{t_sweep,onset}` | 63990xxx series |
| 5 ablation | all five arms' metrics + three runs' validation curves | 64040490, 64041621, 64079527 |
| 6 structures | the generated PDBs, one shared camera per site | as above |

Figure 3c pairs **2 Tier A sites × 2 draws** rather than 4 sites: the step-2000 generation run
covers only those two, so a 4-site mean would compare different site sets across checkpoints.

Figure 6 renders all five models of a site in **one pass** — the camera box is shared per site, so
re-rendering a subset silently rescales a column.

Figure 4c uses the *effective* loss weights (`coord_fape` 0.5 inside FAPE, `distogram` 0.3), not
the config values.
