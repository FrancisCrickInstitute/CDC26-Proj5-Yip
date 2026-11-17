Minimal Curation Handoff - 2026-11-12

This package contains 12 Python files: 9 curation, adaptation and comparison
modules, plus 3 files for the m1 interface. Run code/curate_dataset.py as the
single curation entry point.

The package contains the changed m1 interface files and uses the team's existing
infrastructure for the remaining pipeline modules. All work was performed
locally. GitHub was not modified, and no featurization or training was run.

Package contents

  code/                         9 Python files, including helpers and __init__.py
  configs/seven_samples.json    Fixed selections for the 7 samples
  configs/sources.lock.json     URLs and SHA-256 hashes for 16 raw input files
  raw_sources/                  Original PDB entry, assembly and CCD files
  data/                         7 prepared samples, CSV manifests and QC JSON
  infrastructure/pipeline/      3 m1 interface files
  infrastructure/configs/       Added handoff-check configuration
  local_m1_adapter.patch        Exact diff for the 3 interface files
  reports/                      Curation, reproducibility and m1 validation records

The m1 interface changes

  contracts.py: adds optional metadata fields to the shared Item data structure.
  m1_preprocess.py: reads, validates and passes on these fields while retaining
                    the existing selection logic.
  curation_contract.py: adds raw-data validation for the curation contract.

The infrastructure/ directory is an overlay for the team's complete pipeline.
It is not a standalone installation. Keep the other infrastructure modules in
the team's existing checkout. The patch is based on commit
2d07ed2a6309b915fe07d0ce326dd8b040b04359. Review and merge local_m1_adapter.patch
against the team's version, preserving any subsequent changes.
The new configuration does not replace pipeline_default.yaml.

Use the prepared data

The CSV entry point is data/processed/finetune/manifest.csv.
All manifest paths are relative to this package's data/ directory. Preserve
the directory structure when transferring it.

The data include protein mmCIF, compressed mmCIF, PDB, ligand SDF and QC
contracts. Split and tier remain unassigned. Charge-known states and donor
completeness are recorded in the contracts. An unknown charge is null with
known=false in JSON; its SDF zero is a placeholder, not a verified neutral charge.

Rebuild from raw inputs

Tested Python version: 3.10.22. Dependency versions are in requirements.txt.
From the package root, run the following command with a new output directory:

  python code/curate_dataset.py --config configs/seven_samples.json --cache raw_sources --source-lock configs/sources.lock.json --offline --out my_rebuild

The resulting handoff data are in my_rebuild/m1_input/data/.
This entry point performs curation and data-format adaptation only.

For a new PDB, copy the configuration and specify the component, assembly,
instance and altloc. Use a new cache and output directory for the first run,
without the existing source lock. That run creates its own source lock for
later replay. The current extraction rules target metal-containing complexes;
assembly selection is an explicit input.

Run the team's m1

Merge the three interface changes into the team's complete infrastructure.
Use infrastructure/configs/curation_handoff.yaml from this package and set:

  paths.data: the absolute path to this package's data/ directory, or to
              my_rebuild/m1_input/data/
  paths.runs: the local directory for validation outputs

From the team's complete infrastructure directory, run:

  python -m pipeline.run --config /path/to/curation_handoff.yaml --run-id handoff_check --modules m1

The configuration disables split/tier filtering to check unassigned samples;
it does not assign them to training. m1 preserves the QC metadata. Downstream
consumption of charge and donor masks remains a separate integration step.

Validation and changes from the previous dataset

All 7 samples were rebuilt from raw structures. Two offline runs of the final
code produced identical mmCIF, compressed mmCIF, PDB, SDF and contract files:
35 file-hash checks passed. All 9 curation tests and 8 m1 tests passed.
The minimal package's code, structures and metadata were checked byte-for-byte
against the full validated release. The English documentation update changes
the README only; code and scientific data remain unchanged.

Compared with the previous dataset, all 7 samples retain identical coordinates,
connectivity, formal charges, hydrogen counts and masks. The old SDFs for
1A6M, 1CYO and 1HFE/SF4 contained stale radical/valence properties after their
charges were updated. The revised script assigns CCD charges before generating
the SDF; the old-record import path uses the same corrected order.

Some double-bond stereo annotations in the two HEM SDFs also change from
STEREOANY to STEREONONE. All differences are recorded in
reports/comparison_with_existing.json: 4 of 7 samples match the old data under
strict comparison, while 3 have the documented property changes. The two runs
of the final script match for all 7 samples. Use the rebuilt data in this package.
