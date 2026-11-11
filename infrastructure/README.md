# infrastructure/ — running AtomFlow on the Crick NEMO cluster

Headless, `sbatch`-driven execution of the AtomFlow release in `../AtomFlow_ICLR2026/AtomFlow/`.

The upstream entry point is a Gradio web app, which cannot be driven by a scheduler.
`10_atomflow_generate.py` reproduces its exact code path from the command line.

## Quick start

```bash
cd /nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
sbatch --export=ALL,NAME=OQO,LENGTH=100,SEED=2026,RUNDIR=myrun \
       CDC26-Proj5-Yip/infrastructure/11_generate.sbatch
```

`NAME` is looked up in `AtomFlow/example_smiles.txt` (OQO, IAI, SAM, FAD, 2GJ, ATP, GTP).
Pass `SMILES=...` explicitly to override. Outputs land in `../../outputs/$RUNDIR/`.

Verified: OQO at 100 residues, seed 2026 → 1 min 12 s on one A100-80GB, byte-reproducible
(`md5 913c18b3f302dc9069eafd9a4df7ab0b`).

## Layout

Everything here is committed. Everything it *writes* lives outside the repo, under
`proj5-yip/ruan_mar/`: `venv/`, `outputs/`, `logs/`, `runs/`.

| Script | Partition | Purpose |
|---|---|---|
| `00_minimal_gpu_check.sbatch` | ga100 | Smallest possible GPU job: submission rights, GPU visibility, imports |
| `01_setup_env.sbatch` | ncpu | Builds `../../venv` on top of `pg/`'s pixi env; patches Biopython |
| `02_patch_openfold.py` | — | Makes vendored OpenFold's CUDA kernel import lazy (idempotent) |
| `03_fix_deps_verify.sbatch` | ncpu | Installs `plotly`; verifies the full import chain |
| `10_atomflow_generate.py` | — | Headless inference driver |
| `11_generate.sbatch` | ga100 | One design; `NAME`/`LENGTH`/`SEED`/`RUNDIR` driven |

Run order on a fresh clone: `01` → `02` → `03` → `11`.

## Environment

Rather than build a second ~11 GB environment on a filesystem that is 91 % full, the venv
uses `--system-site-packages` on top of `pg/`'s existing pixi env, reusing its torch and
RDKit and adding only AtomFlow's pure-python dependencies. `gradio` and `plotly`-for-UI are
not needed headlessly, though `plotly` turns out to be imported by `model/denoise.py:26`.

Confirm torch still resolves to the pixi env, not a pip wheel:
```bash
../../venv/bin/python -c "import torch; print(torch.__version__, torch.__file__)"
```

## Why the patches exist

Three blockers had to be fixed before the shipped code would run here.

1. **`ModuleNotFoundError: attn_core_inplace_cuda`.**
   `openfold/utils/kernel/attention_core.py:20` and `openfold/model/structure_module.py:44`
   both do a *module-level* `importlib.import_module("attn_core_inplace_cuda")`. That
   extension is compiled by OpenFold's `setup.py` and is absent from this source-only
   vendored copy. Since `openfold/model/primitives.py:38` imports from the first at module
   level, nothing in the package could be imported at all.
   `02_patch_openfold.py` degrades both to a soft failure. The kernel is only *called*
   behind in-place / LMA attention flags, which the shipped config leaves off
   (`use_deepspeed_evo_attention: False`). `.orig` backups are kept; the script is idempotent.
   **These two files are committed in their patched state** so a fresh clone runs directly;
   re-running the script then reports "already patched".

2. **`fatal error: cuda.h: No such file or directory`.**
   During sampling, torch 2.14 reaches for Triton on a fused kernel path and JIT-compiles
   `cuda_utils.c`, which needs the CUDA *driver* header. Neither the pixi env nor Triton
   3.7.1's bundled include directory provides it. Nothing in AtomFlow or OpenFold calls
   Triton explicitly — it is implicit in PyTorch.
   `11_generate.sbatch` loads `CUDA/12.6.0` purely for its headers and exposes them via
   `CPATH`. It aborts with a clear message if `cuda.h` is missing rather than wasting GPU
   time, and redirects `TRITON_CACHE_DIR` off the home quota.

3. **`ModuleNotFoundError: atomflow_utils`.**
   `python /abs/path/script.py` puts the *script's* directory on `sys.path[0]`, not the cwd
   — so `atomflow_utils.py` at the AtomFlow root was invisible, whereas upstream's
   `python app.py` works by accident of cwd. Fixed with an explicit
   `sys.path.insert(0, os.getcwd())`.

Additionally, Biopython's `Bio/PDB/Atom.py` is replaced with the authors' patched version,
which supports **two-letter element symbols**. This matters beyond `Cl`: every metal of
interest (Zn, Fe, Mg, Mn, Cu) is two letters. The original is kept as `Atom.py.orig`.

## Design notes on the driver

- **The model config is extracted from `app.py` with `ast`, not copied.** The shipped `cfg`
  is a large nested dict; transcribing it risks a silent mismatch with the checkpoint, so
  the driver parses the literal at runtime and is guaranteed identical to upstream.
- **Every stage is timed and recorded** — `load_cfg → load_model → featurize → sample →
  write_pdb`, each with ok/error and duration, written to the manifest **even on failure**.
  Each blocker above was diagnosed from one log because of this.
- The manifest also records SLURM job id, host, torch version, git revision, checkpoint
  path, seed, token count and parameter count.

## Output format

- `<name>_L<length>_s<seed>.pdb` — chain A `ATOM`, poly-alanine backbone at 5 atoms/residue;
  chain B `HETATM` resname `LIG`; plus `CONECT` records.
- `<name>_L<length>_s<seed>_manifest.json` — the run record described above.

## Measured facts about the release

| | |
|---|---|
| Checkpoint tensors | 1,101 |
| Parameters | 5,725,272 |
| Tokens (OQO @ 100 residues) | 138 = 100 protein + 38 ligand |
| Sampling time (A100-80GB) | 18.1 s |

The release is **inference-only**: no training loop, every loss weight `0.0`,
`learning_rate: 0.0`. Fine-tuning would have to go through `pg/`'s reimplementation.

## Cluster notes

- GPU partitions: `ga100` (A100-80GB), `gl40` (L40×4), `gh100` (H100); 7-day limit.
- Account `u_wilkinsonr`. The association lists no GPU-specific QOS, but GPU submission works.
- `/nemo/project` is 91 % full — reuse environments, do not duplicate them.
- The login node's `python3` is 3.6; use `../../venv/bin/python` for scripting.
- Interactive SSH commands time out at 60 s — anything slower must go through `sbatch`.

## Not done yet

No validation of generated structures (no geometry checks, no LigandMPNN→ESMFold
self-consistency, no docking), one ligand at one length and one seed, and no metal-input
characterisation. "It runs and is reproducible" is the entire current claim.
