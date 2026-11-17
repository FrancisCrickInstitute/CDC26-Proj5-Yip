# pg/ — AtomFlow training setup

My (`ghimirp`) working area inside the shared `proj5-yip` project. Nothing outside this
folder is written to; the team's `../pixi.toml` and `../.pixi` env are untouched.

## Environment

A private pixi env lives here because the team env has no ML dependencies.

```
bin/pixi          pixi 0.84.2 (there is no pixi on NEMO, so it ships here)
pixi.toml         team deps + pytorch-gpu, einops, tensorboard, pyyaml
.pixi/            the solved env (~11 GB)   -- not in git
.pixi-cache/      package cache (~0.4 GB)   -- not in git
run.sh            run anything in that env from the project root
```

`torch 2.14.1`, CUDA 12.9 build. The manifest declares `[system-requirements] cuda = "12.0"`
so it also solves on a CPU node, where `CONDA_OVERRIDE_CUDA=12.0` is needed to install
(`run.sh` sets it).

```bash
pg/run.sh python -c "import torch; print(torch.cuda.is_available())"
```

## What is here

```
check_processed.py   independent audit of data/processed (see logs/pg_check_data_*.out)
atomflow/
  geometry.py        frames, Kabsch alignment, centring
  features.py        biotoken features (paper App. A.2)
  data.py            manifest datasets, parsing, caching, collate
  model.py           x_hat_1: distance map -> embedder -> Evoformer -> IPA -> frames
  flow.py            interpolation, FAPE + distogram losses, Euler sampler
  train.py           training loop
configs/             smoke, stage1_protein, stage2_complex, stage3_metal
test_pipeline.py     self-test: invariances, gradients, real items
*.sbatch             cluster jobs
cache/               parsed items as .npz (safe to delete, it is rebuilt)
runs/                checkpoints + train_log.jsonl per run
```

## Running

```bash
# correctness checks (CPU node, ~minutes)
sbatch pg/test_pipeline.sbatch

# tiny end-to-end run on a GPU, no checkpoints
sbatch pg/smoke.sbatch

# the real stages (A100, 1 GPU each)
sbatch pg/train.sbatch pg/configs/stage1_protein.yaml
sbatch pg/train.sbatch pg/configs/stage2_complex.yaml
sbatch pg/train.sbatch pg/configs/stage3_metal.yaml

# resume after a time limit
sbatch pg/train.sbatch pg/configs/stage1_protein.yaml --resume pg/runs/stage1_protein/latest.pt
```

Progress goes to `logs/pg_train_<jobid>.out` and `runs/<name>/train_log.jsonl`
(one JSON object per log step).

## The model

A compact reimplementation of AtomFlow, written before the released code (`AtomFlow_ICLR2026/`, inference only, no training loop) was in use here. Protein residues and
ligand atoms become one sequence of **biotokens**; a rectified flow on token positions is
learned, conditioned on the ligand chemical graph.

| paper | here |
|---|---|
| token = residue (CA) or ligand atom | same |
| residue frame from N, CA, C | same |
| ligand atom frame from a canonical atom triplet | same (RDKit canonical ranks) |
| prior N(0, sigma=10 A), logit-normal t | same |
| x_t = t·x1 + (1−t)·align_{x1}(x0) | same |
| FAPE split pp / pl / ll + distogram aux | same, alphas per stage from App. A.4 |
| 14 Evoformer layers, 4 shared IPA blocks | 8 and 4 by default (config) |
| 10× RTX 4090, batch 10 | 1× A100, batch 1 × grad_accum 10 |

**Deliberate differences**, all of which could cost accuracy:

- **No triangular attention.** The triangular *multiplicative* update is in; triangular
  attention is the memory hog and is left out. Pair reasoning is therefore weaker.
- **Smaller trunk** (8 layers, c_s=256) to fit one GPU and a few days.
- **Gradient accumulation** stands in for 10 GPUs. Equivalent in batch size, 10× slower.
- **No ligand hydrogens**; the data package is mostly heavy-atom only.
- **FAPE is off; L_CFM is the objective.** The paper's eq. 10 weights the FAPE terms
  (pp/pl/ll = 0.5). Measured on 10 real complexes, those weights collapse training: the
  error goes flat at ~10-12 A at every timestep, worse than copying the input. The paper's
  own primary objective L_CFM (eq. 5, position MSE after global alignment) reaches 1.43 A
  at t = 0.9 on the same items. FAPE is evaluated in the PREDICTED frames, whose rotations
  start at identity, and with identity rotations even perfect positions score ~29 A -- so
  the optimiser distorts positions to compensate rather than fixing rotations. Re-enable
  with `alphas.pp/pl/ll` once positions train well, and re-run `pg/overfit.py` to check.
- Residues with an incomplete N/CA/C backbone are dropped (their frame is undefined).

## Splits — which column to use

- `split_no_exclusion` for stages 1 and 2 (reproducing the paper).
- `split` for stage 3 and for anything evaluated on Tier A. It holds out every protein
  homologous to a Tier A site, which `split_no_exclusion` deliberately does not.

Tier A never appears in training under either column. Sampling is weighted by
`sample_weight` (1/cluster size) because the fine-tune set is heavily redundant.

Note `cluster_size` is counted **within** each manifest, so weights are not comparable
across datasets; the mixture dataset renormalises per source before applying the
configured proportions.

## Evidence so far

`pg/overfit.py` trains on 10 fixed real complexes and reports aligned RMSD (A) against a
null baseline (predict the noisy input unchanged). Same seed, same fixed eval draws.

| objective | t=0.1 | t=0.3 | t=0.5 | t=0.7 | t=0.9 |
|---|---|---|---|---|---|
| null baseline      | 17.95 | 14.01 | 10.12 |  5.90 |  2.00 |
| FAPE only (paper)  | 12.00 | 11.93 | 11.78 | 11.70 | 11.58 |
| **L_CFM only**     | 10.74 |  7.65 |  5.10 |  3.01 | **1.43** |
| L_CFM + FAPE 0.5   | 11.63 | 11.24 | 10.52 | 10.23 |  9.81 |

A flat row across t is the collapse signature: the model ignores its input and emits a
constant structure. Only L_CFM gives the ordered, monotonically falling row that a working
denoiser should produce. Low t (near-pure noise, i.e. real generation) is still ~10 A and
is the main open question.

### How much of this test is noise

**Read nothing into a gap smaller than about 1 A between two single runs.** Measured
2026-11-12: four seeds of one identical config (10 Tier C heme sites, 4000 steps, capped
coordination loss) gave t=0.9 RMSD of **1.61, 1.69, 1.91 and 3.34 A** — a 1.73 A spread from
initialisation alone. Three of the four cluster at 1.6-1.9; the fourth simply fails to
converge as well. `overfit.py --seed` varies model init and batch order while leaving the
evaluation draws pinned, so the null baseline is identical across seeds and runs stay
directly comparable.

Use **three or more seeds** and compare ranges, not single numbers. The differences in the
table above (9-10 A between objectives) are far larger than this spread and are safe. Several
smaller comparisons made earlier in the project are not: in particular, capping the
coordination `pos_weight` was reported as improving t=0.9 from 1.78 to 1.62 A, which is well
inside the noise. That cap is justified by the **classifier** behaviour it fixes (precision
0.06 -> 0.14 as the weight drops from ~88 to 15), not by structure RMSD.

## Caveats

- Nothing here has been trained to convergence yet. The smoke run only shows the loss falls.
- The audit in `check_processed.py` found no data problems, but file paths in the manifests
  use two different roots — `data.resolve_path` handles both.
- The fine-tune Tier B train set is tiny (155 usable sites), so stage 3 leans on tiers C/D.
