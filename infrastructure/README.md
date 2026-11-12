# infrastructure/ — AtomFlow pipeline on NEMO

Headless, `sbatch`-driven execution of the AtomFlow release in `../AtomFlow_ICLR2026/AtomFlow/`,
split into four independent modules so representation and parameter choices can be swept
iteratively.

## Modules

| Module | Reads | Writes | Decides |
|---|---|---|---|
| `m1_preprocess` | `data/processed/` manifests | `runs/<id>/m1/items/*.json` | which examples, and the **interchange format** |
| `m2_encode` | m1 items | `runs/<id>/m2/` | the **metal representation** (feature channels) |
| `m3_train` | m2 features | checkpoint | training backend and hyperparameters |
| `m4_test` | designs | `runs/<id>/m4/critiques/*.json` | the **checks** a design must pass |

Modules talk only through the records in `pipeline/contracts.py` (`Item`, `Encoded`,
`Critique`) and the files they name. Re-running one does not invalidate the others, which is
what makes sweeps iterative rather than all-or-nothing.

## Run it

```bash
cd /nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar

# whole pipeline, or any subset of modules
sbatch --export=ALL,CONFIG=configs/pipeline_default.yaml,RUN_ID=exp01,MODULES=m1+m2+m3+m4 \
       CDC26-Proj5-Yip/infrastructure/run_pipeline.sbatch

# one design on a GPU (generation is a separate job)
sbatch --export=ALL,NAME=OQO,LENGTH=100,SEED=2026,RUNDIR=exp01 \
       CDC26-Proj5-Yip/infrastructure/11_generate.sbatch
```

Separate modules with `+`, not `,` — `sbatch --export` uses commas as its own separator and
silently truncates a comma-separated list to its first element.

Per-module summaries land in `runs/<id>/status.json`; the exact config used is copied to
`runs/<id>/config_used.json`.

### Fresh clone

```bash
sbatch CDC26-Proj5-Yip/infrastructure/01_setup_env.sbatch     # builds ../venv
python CDC26-Proj5-Yip/infrastructure/02_patch_openfold.py \
       CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow             # idempotent
sbatch CDC26-Proj5-Yip/infrastructure/03_fix_deps_verify.sbatch
sbatch CDC26-Proj5-Yip/infrastructure/00_minimal_gpu_check.sbatch
```

## Configuration

One YAML drives a run. See `configs/pipeline_default.yaml`.

| Key | Meaning |
|---|---|
| `m1.sources` | `finetune` \| `pdbbind` \| `scope` \| `ligands` |
| `m1.split_col` | `split` holds out Tier A homologues; `split_no_exclusion` keeps them in — paper reproduction only |
| `m1.tiers`, `m1.a_subtypes` | Tier A is val/test only. Prefer `transition_metal_organometallic`; `organo_main_group_Hg_Sn_Pb` is easy and over-represented |
| `m1.format` | interchange format — see below |
| `m2.encoder` | feature variant; `baseline` is the control arm |
| `m3.backend` | `none` \| `pg` |
| `m4.length`, `m4.seed` | design length and seed |

## Two constraints that shape everything

1. **The released checkpoint fixes `seq_dim = 147` and `pair_dim = 5`.** Any encoder adding a
   feature channel changes an input width and is incompatible with the released weights unless
   the affected matrices are expanded with zero-initialised input columns, leaving day-0
   outputs unchanged. `m2_encode.checkpoint_compatible()` reports this per encoder.
2. **The release cannot train** — no training loop, all loss weights `0.0`,
   `learning_rate: 0.0`. Training runs through `../../pg/`, a separate reimplementation with
   separate weights. Do not mix the two sets of weights.

## File formats

The provided training data is PDB/mmCIF. Formats differ in what metal-relevant information
they can carry at all, so `m1.format` is a swept axis rather than a fixed choice:

| Format | element | formal charge | bond orders | dative/coordination | partial charges |
|---|---|---|---|---|---|
| `mmcif` | yes | yes | via CCD | via CCD | no |
| `pdb` | yes | yes | `CONECT` only | no | no |
| `sdf` | yes | yes | yes | no native type | no |
| `mol2` | yes | yes | yes | no native type | yes |
| `xyz` | yes | no | no | no | no |
| `smiles` | yes | yes | yes | RDKit `DATIVE` | no |

Retention is recorded per item so loss is visible rather than silent.

## Checks emitted by `m4_test`

Each design gets a `Critique` — named checks with `pass`/`warn`/`fail`, the measured value and
the expected range:

- backbone: residue count, consecutive Cα–Cα distance (3.80 Å), outliers, chain breaks,
  radius of gyration against `2.2·N^0.38`
- ligand: minimum interatomic distance
- interface: minimum protein–ligand distance, contacts within 4.5 Å
- metal, per metal atom: nearest protein N/O/S donor (expected **1.9–2.3 Å**) and coordination
  number within 2.6 Å

The metal range matters: AtomFlow gives every ligand atom a uniform 1.5 Å van der Waals radius,
so its clash term pushes protein donors out to ~2.52 Å. A metal site can look clash-free and
still be too far out to be coordinated.

## Outputs

- `<name>_L<length>_s<seed>.pdb` — chain A `ATOM` poly-alanine backbone (5 atoms/residue);
  chain B `HETATM` resname `LIG`; `CONECT` records.
- `<name>_..._manifest.json` — per-stage status and timings, SLURM job id, host, torch version,
  git revision, checkpoint path, seed, token and parameter counts. Written even on failure.
- `runs/<id>/m4/critiques/*_critique.json` — the checks above.

## Environment

`../venv` layers AtomFlow's pure-python dependencies on top of `../../pg/`'s pixi env via
`--system-site-packages`, reusing its torch and RDKit. `/nemo/project` is 91 % full — reuse
environments, do not duplicate them.

The login node's `python3` is 3.6; use `../../venv/bin/python`. Interactive SSH commands time
out at 60 s, so anything slower must go through `sbatch`.

## Measured

| | |
|---|---|
| Parameters / checkpoint tensors | 5,725,272 / 1,101 |
| Tokens, OQO @ 100 residues | 138 = 100 protein + 38 ligand |
| Sampling, 1× A100-80GB | 18.1 s (1 m 12 s whole job) |
| Reproducibility | byte-identical across runs at fixed seed |

## Not done yet

`m2` and `m3` are interfaces only. `m4` has no self-consistency (LigandMPNN → ESMFold) or
docking. No metal-input characterisation yet.
