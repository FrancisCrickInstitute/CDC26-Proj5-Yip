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
| `build_paper.sbatch` | compiles `main.pdf` |

## Rebuilding

There is no system `pdflatex` on NEMO; texlive is a module.

```bash
cd /nemo/project/proj-datachallenge/2026/proj5-yip/pg
sbatch paper/column_growth.sbatch     # only if Stage 1 checkpoints changed
sbatch paper/make_figures.sbatch      # figures  (~40 s)
sbatch paper/build_paper.sbatch       # main.pdf (~2 min, texlive module)
```

`make_figures.py` reads `paper_data.json`, so refresh that first if any run changed:

```bash
$PG/.pixi/envs/default/bin/python -I paper/paper_data.py
```

## BEFORE SUBMITTING — things a human must check

### 1. The author line

`main.tex` currently carries a collective byline:

> Prajwal Ghimire\* and the Crick Data Challenge 2026 Project 5 Team

There is a marked `TODO` comment above `\author{}`. Replace with the individual author list and
affiliations, keeping P.G. first and corresponding. The *Author contributions* section also needs
updating once names are in.

### 2. Four bibliography entries marked `CHECK:` in refs.bib

- **`kneiding2023tmqmg`** — the weakest string in the bibliography. DOI, authors, journal, volume
  and pages are confirmed; the *title* was never printed verbatim by any source consulted.
  Confirm at <https://doi.org/10.1039/D2DD00129B> before submitting.
- **`kim2026metallohydrolases`** — Nature online-first 2025-12-03 but issued in volume 649 (2026).
  We use `year = 2026` to match the volume/pages. Switch to 2025 if the venue prefers the online
  year. The DOI is unambiguous either way.
- **`falcon2019lightning`** — the DOI given is the *version* DOI for release 0.7.6. Replace with
  the Zenodo DOI of the Lightning version actually used.
- **`rdkit`** — RDKit has no canonical paper. Add the Zenodo DOI of the release used.

Full author lists for the large multi-author papers (AlphaFold2/3, OpenFold, RFdiffusion, Chroma,
RFAA, ProteinMPNN, NumPy, PyTorch, Kirkpatrick, Williams) were filled from standard form after
verifying title, journal, volume, pages, year, DOI and first/last author. If you want them
bulletproof, pull BibTeX from each DOI via Crossref.

### 3. Three attribution traps, already handled — do not "fix" them

- **Skalse et al.** is *"Defining and Characterizing Reward **Gaming**"* in the NeurIPS 2022
  proceedings, and *"...Reward **Hacking**"* on arXiv. We cite the proceedings title.
- **Ho & Salimans** classifier-free guidance was **never** a NeurIPS conference paper; only a short
  version appeared at a 2021 workshop. Cited as an arXiv 2022 preprint.
- **Genie**: the model name does not appear in the title of Lin & AlQuraishi's ICML 2023 paper.

## Discrepancies found while writing (all resolved in the paper's favour)

### AtomFlow is not an ICLR 2026 paper

The vendored archive directory is named `AtomFlow_ICLR2026`. The actual publication is:

> Liu J, Li S, Shi C, Yang Z, Tang J. *Design of Ligand-Binding Proteins with Atomic Flow
> Matching.* arXiv:2409.12080 (18 Sep 2024), v1 only. Presented at the **ICLR 2025 GEM workshop**.

A search of OpenReview found no ICLR 2026 AtomFlow submission (ICLR 2026 submissions may be
embargoed or unindexed, so this is not proof of absence). The paper cites the arXiv record. If an
OpenReview forum ID for an ICLR 2026 version exists, update `liu2024atomflow`.

### The committed pipeline doc overstates the Stage 1 trainable count

`pg/ORGANOMETALLIC_PIPELINE.md:85` says **86.7 K trainable of 5.7 M (1.5 %)**, and
`pg/stage1_column_growth.py:5` repeats it. That figure is the total `numel` of the four tensors
carrying `requires_grad`. The gradient mask zeroes all but **10,752** of them, and the freeze
verification confirms the other 75,904 stay bit-identical.

**The paper uses 10,752 (0.187 % of 5,736,024)**, which is what the run logs print as
`EFFECTIVE trainable (masked columns only)`. The doc should be corrected.

### The steric term is NOT missing an exclusion component

Earlier working notes in this project described the collapse as a consequence of
`coord_weight=1.5` "with no exclusion term". That is wrong, and the paper says so explicitly.

`between_residue_clash_loss` runs over a single atom tensor holding protein and cofactor atoms
with no entity-type mask, so **every protein-atom/cofactor-atom pair is penalised by
construction**, with threshold `r_i + r_j - 0.5 Å` and a 1.80 Å floor for metal-containing pairs
so real coordination is not scored as a clash.

The real mechanism is the **weighting**: restraint 1.5 against steric 0.05, a 30:1 ratio, combined
with the steric term inverting with noise level. This is a better and more transferable result than
a missing-term bug, and it is what makes the measured flip weight `w* ≈ 0.52` meaningful.

### Other facts corrected against the code while writing methods

- The Evoformer is configured but **never instantiated** (`core_stack_sel='original'`). The core is
  a 16-block `TemplatePairStack`. Do not write "14 Evoformer blocks".
- The 4 structure-module blocks are **4 iterations of one shared module** (`shared_weight=True`).
- `coord_fape` is weighted `w_fape * 0.5` **inside** the FAPE term, not via `coord_weight`.
- Loss weight lookups use an `or`-fallback, so a configured `0.0` silently becomes the hard-coded
  default. The shipped and fine-tuning configs differ in exactly one *effective* weight
  (violation, 0.1 vs 0.05).
- The flow-time convention is **t = 1 noise, t = 0 data**, the reverse of most of the literature.
- Two different clash definitions exist (training `violation` vs evaluation
  `severe_intermolecular_clashes`); the paper names them distinctly.
- Two different donor atom lists exist (training hint perception vs evaluation donor count); they
  differ by backbone O/N and by Tyr OH / Lys NZ.

## Figure provenance

Every figure is generated from `paper_data.json`, which is collected directly from the run
directories. No number in any figure is typed by hand.

| figure | data source | job |
|---|---|---|
| 1 architecture | hand-drawn schematic; numbers from the code | — |
| 2 weight surgery | `column_growth.txt`, `runs/stage1_tmqm/lightning_logs` | 64087204 |
| 3 anti-correlation | `runs/stage2/lightning_logs`, `reports/binder_designs_2026-11-13` | 63971728, 63974602 |
| 4 diagnosis | `reports/diagnosis_2026-11-13/{t_sweep,onset}` | 63990xxx series |
| 5 ablation | all five arms' metrics + three runs' validation curves | 64040490, 64041621, 64079527 |
| 6 structures | the generated PDBs, one shared camera per site | as above |

Figure 3c pairs **2 Tier A sites × 2 draws** rather than 4 sites: the step-2000 generation run
covers only those two sites, so a 4-site mean would compare different site sets across checkpoints.

Figure 6 renders all five models of a site in **one pass** — the camera box is shared per site, so
re-rendering a subset silently rescales a column.
