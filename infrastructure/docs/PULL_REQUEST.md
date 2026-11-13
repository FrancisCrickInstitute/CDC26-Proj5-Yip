# Metal-aware AtomFlow: representation, losses, training loop, and the gates around them

Branch `ruan-infrastructure` -> `main`. All work is additive: `infrastructure/` is new, and the
changes inside the vendored AtomFlow tree are delivered as idempotent, revertible patch scripts.
`origin/main` is merged in, there is no file overlap with the docs work, and all five test suites
pass on the merge result.

## Why this exists

The released model could not tell one metal from another. With `enable_sequence: False` the
140-dim token-type one-hot is dropped, so

    seq_feat = [ t_emb(64) | extra_feat(80) | entity_type(2) | fixed_mask(1) ] = 147

contains nothing that distinguishes elements, and the feature vectors for Zn(2+), Mg(2+) and
Ca(2+) were **bit-identical**. No training schedule could fix that: the distinction was absent
from the input. Metals also crashed the pipeline outright (bare ions have too few graph
neighbours for token-frame construction; dative bonds raise `KeyError`).

## What teammates get

**Metals run end to end.** All 8 bare ions, the dative cofactors (HEM, HEC, CLA, B12) and the
cluster controls (SF4, FES, MOS) reach a built feature set.

**The network can see metals.** An 18-dim descriptor block -- group, period, d-electron count,
ionic radius, preferred coordination number, hardness, geometry, formal charge -- appended at the
END of `seq_feat` (147 -> 165). Compact descriptors rather than a per-element one-hot, so the
representation extends to metals absent from training. The seven common ions go from 5 distinct
vectors to 7.

**Existing behaviour is provably unchanged.** The three consuming matrices were widened by
appending ZERO columns (+9,216 params, 5,725,272 -> 5,734,488). Designs for OQO, ZN and HEM are
byte-identical to their pre-metal baselines. Zinc is the load-bearing case: its descriptor carries
ten non-zero fields, so the block is demonstrably populated and flowing through the forward pass
rather than being skipped.

**A training loop exists.** The release ships inference only -- no `training_step`, no
`configure_optimizers`, no `Trainer`, every loss weight 0.0, learning rate 0.0, data paths the
literal string `'xxx'`. `calculate_loss` returns only a violation term; the partitioned FAPE and
distogram primitives exist in `gm/flow/utils.py` but are never called.

**Input-vs-output fidelity is an objective, not just a report.** Differentiable terms for the
ligand distance matrix, bonded skeleton (including dative metal-donor bonds) and per-ring
planarity, each measured against the input's own value. All three are rigid-motion invariant by
construction, verified on real haem: 0.0 for a perfect copy, 5.1e-08 after a random rotation plus
a 44 A translation.

## How to use it

    # one design (metals MUST go in as a file; SMILES cannot express dative or haptic bonds)
    sbatch --export=ALL,METAL=1,NAME=HEM,LIGAND_FILE=<path>/HEM.sdf,LENGTH=120,RUNDIR=run1 \
      infrastructure/11_generate.sbatch

    # hold a rigid cofactor's conformer instead of co-generating it
    sbatch --export=ALL,METAL=1,LIGAND_MODE=fixed,NAME=HEM,... infrastructure/11_generate.sbatch

    # build a training index -- --split is REQUIRED and non-train items are refused
    python infrastructure/22_build_items.py --split train --out items.json ...

    # train
    sbatch --export=ALL,ITEMS=items.json,RUNDIR=run1,W_LIGAND=100,CLIP=1.0 \
      infrastructure/21_train.sbatch

Patch scripts (`02`,`04`,`05`,`06`,`07`,`08`) are idempotent, refuse to run unless each anchor
matches exactly once, and support `--revert`.

## Findings that change how you should read results

**Our first training index was leaking.** An audit of the 8-complex smoke index found 4
`excluded_similar_to_A`, 2 `val` and only 2 legitimate `train` items. The builder is now
manifest-driven and exits non-zero naming every offender. **The split column is a one-way door**:
`split_no_exclusion` reproduces the paper but lets the base model see Tier A homologues;
`split` holds them out at a cost of 3,016 PDBbind complexes (15.8%). Switching later does not undo
stage-1 contamination.

**Equal loss weights make the ligand terms negligible.** Median protein MSE 353 against median
ligand fidelity 0.89 -- the fidelity terms were 0.35% of the objective, and over 120 steps the
protein improved 18-38% while ligand bond length WORSENED 45-65%. The total loss still fell, so the
headline curve alone reads as success. At `W_LIGAND=100` with `CLIP=1.0` both improve together:
MSE -34/-36%, bond length -21/-29%, bond RMSD vs the input conformer 0.359 -> 0.310 A and
0.214 -> 0.176 A.

**`cfg.diffuse_mol` is dead config** and the two code paths disagree. `sample()` co-generates the
ligand; `data_postprocess` marks molecule tokens FIXED. Since the loss substitutes ground truth
wherever `fixed_mask` is 1, a training batch built the obvious way gives the ligand **zero
gradient** -- silently, with a loss that still falls because the protein keeps learning.

**`crop_size: 512` is also dead config.** Its dispatch line is commented out upstream
(`input_pipeline.py:118-119`), and had it run it pads by `p - v.shape[i]`, negative for oversize
input, which removes elements from the END -- a blind C-terminal truncation that cuts coordinating
residues. Decision is DROP. Measured keep rates: PDBbind 76.8%, Tier C 71.5%, Tier D 46.2%.

**Report over CLUSTERS, not rows.** Fine-tune train is 7,176 items over 692 clusters with a largest
cluster of 522 (Kish ESS 1,251); 57% of Tier C is HEM. Tier A usable test is 111 sites over only 25
clusters. Items carry `sample_weight = 1/cluster_size` and the trainer samples weighted by default.

**Ring planarity was silently reporting 0.00 A.** `Chem.FastFindRings` ran before
`Chem.RemoveHs`, which clears RingInfo, so the check averaged over an empty list. Related trap:
`MolFromMolFile(sanitize=False, removeHs=True)` does NOT remove hydrogens -- on HEM.sdf it yields
75 atoms and a bond range of 0.942-12.433 A instead of 43 atoms and 1.249-2.065 A. Use
`pipeline/ligand_fidelity.load_ligand`.

## Known limitations -- please read before quoting a number

1. **Metal binding is not solved.** Zinc generates with coordination number 0 and the nearest
   protein donor 5.38 A away against an expected 1.88 +/- 0.45 A. The ligand fidelity terms are
   rigid-invariant and cannot constrain protein-metal placement, and pair features are
   block-diagonal so protein<->metal coordination cannot be expressed at all. A pair-channel
   adapter and a coordination loss are the next work.
2. **Sulfur still opposes coordination.** The clash-radius fix drives Zn-N and Zn-O penalties at
   2.00 A to exactly 0.000, but Zn-S only to 0.080 (clash-free threshold 2.04-2.08 A). Cysteine
   thiolate is a major zinc ligand, so this matters.
3. **The radii patch makes intra-ligand bonded pairs worse for organics** (HEM, 82 bonds,
   98.26 -> 110.51). Bonded-pair masking is NOT done. Harmless at inference (violation weight is
   0.0) but a real issue for training.
4. **`--ligand-mode fixed` is a change of problem, not a better model.** A perfect bond-length
   score under it is a tautology.
5. **Not the paper's objective.** Partitioned FAPE and the distogram auxiliary are not enabled, so
   no number here is comparable with the paper's.
6. **Two metal-table rows are unverified**: RU uses a Ru(III) radius as a proxy (Shannon has no
   Ru(II) entry) and SN's CN-6 radius is an open question. Hardness for V(IV), Cr(III), Mo(VI),
   W(VI), Ru(II), Rh(III) is unverified. A change to SN was made and then RETRACTED when its
   citation turned out not to contain the number.
7. **Most metal descriptors are element lookups, not site measurements.** Seven of eighteen fields
   are table constants: haem's iron is 4-coordinate in the input while its vector says preferred
   CN 6, octahedral. `oxidation_state_known` is zero on all 19 audited metal atoms.
8. **Environment is not yet portable.** It borrows `ghimirp`'s pixi install via
   `--system-site-packages` and needs `module load CUDA/12.6.0` for a Triton JIT. Untested from a
   clean checkout.

## Tests

    python infrastructure/tests/test_metal_features.py            # 5 -> 7 distinct ion vectors
    python infrastructure/tests/test_metal_surgery.py             # zero-column parity
    python infrastructure/tests/test_ligand_fidelity.py           # rigid-invariance, gradients
    python infrastructure/tests/test_metal_table_consistency.py   # geometry vs CN, Shannon radii
    python infrastructure/tests/test_ligand_radii.py              # clash penalty before/after

All five pass on the merge result.

