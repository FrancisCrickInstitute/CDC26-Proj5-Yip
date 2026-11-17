# metalprep — keeping metal coordination alive on the way into the model

Standard structure preprocessing quietly destroys the chemistry that this project is about.
Metal ions are stripped as "heteroatoms", coordination bonds vanish because they are not
covalent, CONECT records break when serials are renumbered, and two-letter element symbols
(`FE`, `ZN`, `CL`) get mangled by column misalignment. Whatever survives is a protein with
a hole where the metal site used to be.

These two scripts preserve that information. They came from outside this repo and are
included verbatim.

```
preserve_pdb_metals.py   repairs metal column alignment, element/charge columns and TER
                         placement; regenerates missing metal CONECT records from geometry;
                         can also restore HETATM/CONECT into an already-preprocessed file by
                         matching atoms on 3D coordinates, so renumbering cannot break bonds
convert_to_mol2.py       PDB/CIF/SDF/XYZ -> Tripos mol2, keeping metal-carbon sigma bonds,
                         eta^n haptic coordination, M-H and M-M bonds, ring aromaticity
                         perceived from 3D, and electroneutral charge assignment
run_metalprep.sh         runs both over a directory, in the order that matters
```

## Usage

```bash
pg/metalprep/run_metalprep.sh <input_dir> [output_dir]     # both steps over every .pdb
```

or individually:

```bash
python preserve_pdb_metals.py in.pdb -o adapted.pdb
python preserve_pdb_metals.py in.pdb --preprocess-cmd "pdbfixer {input} --output={output}" -o final.pdb
python convert_to_mol2.py adapted.pdb -o out.mol2 [--metal-cutoff 2.8] [--charge-mode auto]
```

**Order matters.** `preserve_pdb_metals.py` first, `convert_to_mol2.py` second. The first
regenerates the CONECT records; the second needs them present when it perceives bonds.
Converting a raw PDB straight to mol2 throws away precisely what step 1 exists to protect.
`run_metalprep.sh` enforces this, and falls back to the original file with a warning if
step 1 fails, rather than stopping the batch.

Both scripts are standard-library only for structure input (rdkit/OpenBabel are touched only
for SMILES), so they run in any of this project's environments.

## Verified on two real metalloproteins

```
1BMT (methionine synthase, cobalamin)   3998 atoms, 184 HETATM,  2 metals, 211 CONECT
3U7Q (Fe-S + Ca protein)               16353 atoms, 168 HETATM, 52 metals, 366 CONECT
```

Checked in the resulting mol2 rather than trusting the summary line:

* **1BMT** — Co keeps its four corrin nitrogens (N21–N24), the axial His NE2, **and a Co–C
  bond**. That Co–C is the organometallic bond that defines Tier A and the first thing a
  naive converter drops.
* **3U7Q** — eight Fe centres bonded to cysteine SG (an Fe–S cluster, Tier D), plus a Ca
  site held by Asp/Glu carboxylates (`O.co2`).

Two caveats found in that check:

* Output is a **single molecule with every metal bond written as order 1**. Tools that expect
  a separate ligand record, or that distinguish dative from covalent bonds, need a split first.
* 1BMT has two cobalamin copies and their perceived bond sets **differ** (one gains a C4
  contact). Either genuine occupancy differences between chains, or an artefact of
  distance-based perception — check before trusting per-site bond counts.

## How this feeds the model

Not directly, and the gap is worth being explicit about.

**The released AtomFlow checkpoint takes a SMILES string plus a target protein length.** It
does not read a PDB or a mol2. So these scripts cannot feed `atomflow-ref/run_atomflow.py` as
they stand; going that way needs mol2 → SMILES, which is the lossy direction for metals
(RDKit cannot sanitise most metal complexes, which is why the data package ships everything
with `sanitize=False`).

Where they *do* fit is the ligand graph in `pg/atomflow/features.py`. Today the pair features
carry a covalent bond one-hot taken from the CCD, where Fe–N arrives as an ordinary SINGLE
bond, and metal–protein coordination is not representable at all. A mol2 produced here
carries the coordination explicitly — including M–C and haptic bonds — which is the input a
coordination channel needs. See the "Extending to metal ions" section of `pg/ARCHITECTURE.md`.

So the sequence is: these scripts give a faithful chemical graph; the featuriser has to be
extended to consume it; only then does the model see coordination at all.
