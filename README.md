# Project5

Notes from discussion on Wednesday


## Modules needed

1. Data cleaning module
2. Feature extraction module
3. Model module
4. Testing module



## Issue 1 - Data sanitisation tasks

Bottleneck - converting organometalic ligands into SMILES - SMILES is out

Determine options to replace SMILES

	- PDB + HETATM + CONECT records
	- xyz forat - but misses atom connectivity
	- .mol2 - looks promising has xyz + bond info


Data cleaning / conversion

	- Have PDBs (gzipped)
	- Need converter format between file formats
	- PDB is a mess - will need to account for sources
	






## Naming note

The directory `AtomFlow_ICLR2026/` holds the released code for "Design of Ligand-Binding Proteins with Atomic Flow Matching" (Liu, Li, Shi, Yang, Tang; arXiv:2409.12080, ICLR 2025 GEM workshop). No ICLR 2026 AtomFlow paper was found; the directory name is kept so existing scripts and paths keep working.

## Repository layout

| Directory | What it is |
|---|---|
| `AtomFlow_ICLR2026/` | Released AtomFlow code and checkpoint (inference only), with team patches applied |
| `infrastructure/` | NEMO pipeline: metal descriptors, training loop, ligand-fidelity and coordination losses, tests (`infrastructure/tests/`) |
| `pg/` | Reimplementation, tmQM Stage 1 and Stage 2 fine-tuning, diagnosis reports, preprint (`pg/paper/`) |
| `evaluation/` | `atomflow-eval`: paper evaluation metrics and tests |
| `proteome/` | `atomflow-proteome`: structural search of designs against the human proteome |
| `curation/` | Reproducible curation of 7 metal-site examples, with the data it produced (see `curation/README.txt`) |

`infrastructure/13_patch_bonded_clash.py` is a patch script that is deliberately **not applied**. It exempts chemically bonded
ligand pairs from the clash term and is untested in training. Apply with `python infrastructure/13_patch_bonded_clash.py`, undo with `--revert`.

Tests that need run outputs not kept in git read them from `AF_WORK` (default: the `ruan_mar` working directory).
