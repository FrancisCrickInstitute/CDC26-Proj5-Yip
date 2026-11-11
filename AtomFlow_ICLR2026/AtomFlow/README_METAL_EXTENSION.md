# AtomFlow Metal Extension: Implementation and Pipeline

## Purpose and current scope

The intended task is **target-conditioned protein binder design**: preserve a
metal complex or metalloprotein target and generate a protein that may bind it.
Metal geometry support is part of this task; recovering ligand geometry alone
does not establish a successful binder.

This extension is a locally tested prototype. It adds explicit metal features,
prepared ligand inputs, coordination losses, adapter training and data curation
tools. It is not a validated metal binder design model or a reproduction of the
paper's training recipe. Data requirements are in
[DATA_REQUIREMENTS.md](DATA_REQUIREMENTS.md).

## Overall approach

1. **Collect references:** obtain experimental complexes and chemical definitions.
2. **Curate data:** verify chemistry, atom mapping, coordinates and quality; group
   related examples and establish train/validation/test splits.
3. **Assign roles:** identify the fixed target and the binder to generate.
4. **Train:** condition on the target, noise the binder, and learn to recover its
   reference structure while maintaining valid chemistry and interfaces.
5. **Generate:** supply a target and sample multiple candidate binder backbones.
6. **Complete and evaluate designs:** perform sequence design, side-chain
   modeling, structure/complex assessment and experimental binding validation.

Steps 3–4 describe the intended full model. **The current trainer instead noises
protein and ligand jointly.** It does not yet hold a complete target fixed while
training a separate binder. The existing fixed-ligand inference mode is a
conditioning experiment and has not been validated as a trained binder method.

## Implemented components

| Component | Current behavior |
|---|---|
| Metal features | Explicit element, metal flag, formal charge, optional oxidation state and stereo features; directed coordination and cis/trans pair features. |
| Metal adapter | Adds metal features to atom and pair representations. Its 65,792 parameters start at zero when loading the original checkpoint. |
| Input handling | SMILES or prepared SDF/MOL2 for ligand generation. PDB/mmCIF references require a mapped ligand SDF and annotations. |
| Inference | `joint` resamples protein and ligand; `fixed` preserves supplied ligand coordinates. Exports PDB, V3000 SDF and run metadata. |
| Reference preparation | Checks atom mapping and coordinate agreement, preserves observed coordinates, and writes features plus provenance. |
| Curation tools | Downloads candidate files, audits observed sites against CCD, and builds manifests from recorded reviews. Live downloading remains unverified in this environment. |
| Optional xyz2mol_tm bridge | Produces a chemical-graph proposal from XYZ; external dependencies and conversion have not been validated locally. |

PDB output alone does not preserve all bond/stereo semantics. Keep the exported
SDF and metadata. SMILES-derived provisional metal conformers are not experimental
reference structures. Fixed-mode geometry preservation is not learned recovery.

## What the training loop does

1. Loads prepared `features.npz` and `metadata.json` using a manifest. Experimental
   mode requires train and validation records; synthetic data require smoke mode.
2. Loads the original checkpoint, freezes its weights and trains only the metal
   adapter. The frozen network remains in evaluation mode with autograd enabled.
3. Samples a noise level between 0.05 and 1. This implementation uses **t=1 for
   noise and t=0 for clean structure**. Half of the examples use a detached first
   prediction as self-conditioning.
4. Predicts clean structure and calculates the losses below. Clean reference
   coordinates and geometry labels are excluded from the model-input dictionary;
   reference coordinates still form the prescribed noisy training interpolation.
5. Applies backpropagation, finite-gradient checks, gradient clipping and AdamW
   updates. Checks that original model weights remain unchanged.
6. Evaluates fixed noise probes, logs metrics, saves checkpoints and checks their
   reload. Validation probes select a best checkpoint when validation data exist.

| Loss | Purpose |
|---|---|
| Backbone denoising | Recover reference protein N/CA/C coordinates after global rigid alignment. |
| Ligand denoising | Recover reference ligand coordinates in the same aligned complex. |
| Pair distance | Encourage reference distances within and between protein and ligand. |
| Metal distance | Match reviewed metal–donor distances within the ligand. |
| Metal angle | Match reference donor–metal–donor angle cosines. |
| Metal planarity | Penalize departure from a plane for explicitly labeled square-planar sites. |

The default prototype objective is backbone + ligand + 0.1 × pair distance +
metal geometry. Coordinate/pair losses use 10 Å normalization. These weights
are starting values, not calibrated settings. Batch size is one; no automatic
cropping is performed. Exact training resume is not implemented: `--checkpoint`
loads weights into a new optimizer run.

## Environment and checkpoint

Run commands below from `AtomFlow_ICLR2026/AtomFlow` in an existing AtomFlow
environment. The original checkpoint must be available at `checkpoint/atomflow.pt`.
It is deliberately excluded from the change package.

For the extension CLI, install PyTorch suitable for the machine separately, then
use `requirements-metal.txt` for the Python dependencies. This extension includes
a PyTorch attention fallback when the optional OpenFold CUDA extension is absent.
The legacy Gradio app has its original dependency requirements.

Local validation used Python 3.11, CPU PyTorch 2.12.0+cpu, RDKit 2026.3.3,
Biopython 1.88, NumPy 2.4.6 and OmegaConf 2.4.0. CUDA training, a clean environment
installation and exact reproducibility on other versions remain unverified.
Do not replace a working GPU PyTorch installation with the CPU validation build.

## Run the local checks

```bash
python -m unittest discover -s tests -v
python run_metal_smoke_test.py --out test_outputs/smoke_001 --device cpu
```

The smoke runner creates an explicitly synthetic fixture, prepares its features,
performs 20 adapter updates and runs a short generation with the saved checkpoint.
Add `--full-generation` for the 100-time-point, 100-residue generation protocol.
Existing output directories are never overwritten.

## Run inference

```bash
python run_metal_design.py --ligand-file prepared/ligand.sdf \
  --annotations annotations.json --ligand-mode fixed \
  --length 100 --seed 42 --out results/fixed_seed42.pdb
```

Use `--ligand-mode joint` to resample the ligand too. Use `--checkpoint path/to/last.pt`
to load adapter weights. Smoke-trained checkpoints are clearly labeled; they are
not validated trained models. Fixed mode requires a prepared 3D ligand conformer.

## Prepare experimental data and train

```bash
python fetch_metal_references.py --pdb-ids 5FCP 2I6Z 5F9U \
  --components CPT PT --out datasets/pt_raw

python audit_metal_reference.py --structure datasets/pt_raw/structures/5FCP.cif \
  --ccd-dir datasets/pt_raw/ccd --element Pt --source-kind experimental \
  --out datasets/5FCP_audit

# After recording a real chemistry/structure review and independent splits:
python build_metal_manifest.py --decisions datasets/reviewed_decisions.json \
  --out datasets/pt_curated

python train_metal_adapter.py --manifest datasets/pt_curated/manifest.json \
  --out training/pt_run_001 --steps 1000 --device cuda
```

The listed PDB IDs are lysozyme-adduct candidates, not an approved dataset or
independent train/validation families. Component search is not exhaustive element
search. Downloads are asymmetric units; assemblies and symmetry mates are not
expanded automatically. Current downloading supports four-character PDB IDs.

Audit outputs include `audit.md`, `audit.json`, candidate SDF/atom maps,
`review_template.json`, and separate `annotations.review.json` files. The review
copies start unapproved. Retain the hashed drafts unchanged. Supply evidence,
reviewed geometry labels, author chains, acknowledged quality flags, a curated
group and split in the review record. Paths are relative to the decisions file.
Combine approved records from different audits there; do not fabricate approvals.

Missing atoms are not filled from CCD. External connectivity, unsupported
multi-metal sites and ambiguous maps are blocked for the current trainer.
Nearby atoms are candidate contacts, not inferred coordination bonds. Protein
side-chain donor targets are not supported. Sequence hashes detect exact observed
duplicates but do not replace family/site clustering.

For an already mapped reference, the lower-level preparation command is:

```bash
python prepare_metal_dataset.py --structure complex.cif \
  --ligand-sdf bound_ligand.sdf --atom-map atom_map.json \
  --annotations annotations.json --source-kind experimental --out prepared/site_001
```

`atom_map.json` maps each zero-based SDF heavy-atom index to author chain,
residue name/number, insertion code and atom name. Annotation documents separate
`inputs` (chemical conditions), `geometry_sites` (supervision), and optional
`protein_coordination_labels` (unsupported by the trainer). Every geometry site
needs a metal index, donor indices, a review flag and source. Only explicitly
supported square-planar sites receive the planarity loss. Formal charge is read
from the graph; oxidation state is never inferred from it.

Training manifest format:

```json
{
  "version": 1,
  "records": [
    {"id": "site_001", "path": "prepared/site_001", "split": "train", "group": "family_site_001"},
    {"id": "site_002", "path": "prepared/site_002", "split": "validation", "group": "family_site_002"}
  ]
}
```

Paths are relative to the manifest. Keep the independent test set outside this
training manifest. Training writes settings/provenance, per-step losses and
gradient norms, probe evaluations, `last.pt`, and a reload-checked summary.

## Verified results and remaining work

- The 27-test suite passed locally, including real-checkpoint forward/backward
  checks, atom mapping, fixed-ligand sampling and synthetic curation tests.
- A 20-update run used one synthetic example: 2 protein residues and 5 ligand
  atoms. Adapter weights changed, original weights stayed fixed, and reload
  reproduced predictions. Probe loss fell from 1.706 to 1.508 on that same
  reference with separate fixed noise; this is not a generalization result.
- Its checkpoint completed 100-residue joint generation. Plane RMS changed from
  0.847 to 0.815 Å, but square-planar geometry was not recovered; backbone and
  overlap screens worsened. Successful execution is not successful chemistry.
- No experimental structures have been imported or used for training. Direct
  downloads were blocked in the current environment. Downloader tests use mocks;
  curation tests use synthetic fixtures. MOL2 and external xyz2mol_tm conversion
  have not received independent end-to-end validation.

Next model work is explicit target/binder role assignment, conditioning on a fixed
complete target, and protein side-chain donor representation. Sequence design,
interface-focused training, independent generation evaluation and experimental
binding validation are also needed for the intended binder-design task.

## Applying the prepared changes to a branch

The delivery package contains a Git patch and matching source files, not a pushed
branch. From a clean checkout of `CDC26-Proj5-Yip`, use a new branch name:

```bash
git switch -c metal-binder-preparation
git apply --check --index /path/to/atomflow-metal-extension.patch
git apply --index /path/to/atomflow-metal-extension.patch
git diff --cached --stat
```

The patch assumes the original local source snapshot. If the check fails, inspect
the conflicting changes rather than forcing the patch. Review and test before
committing. Checkpoints, datasets, generated structures, local dependency folders
and run logs are excluded from the package. No GitHub push is performed by these
scripts.
