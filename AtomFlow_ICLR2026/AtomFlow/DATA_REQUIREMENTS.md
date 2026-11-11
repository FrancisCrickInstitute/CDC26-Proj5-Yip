# Dataset Requirements for Metal-Containing Target Binder Design

## Goal and training example

The goal is to generate a protein that can bind a supplied metal complex or
metalloprotein. One training example should describe a known target–protein
complex, with explicit assignments of the target and the protein to generate.

| Design task | Input condition | Reference output used for supervision |
|---|---|---|
| Protein binding to a metal complex | Metal complex, such as cisplatin or heme | The experimentally observed protein binding that complex |
| Protein binding to a metalloprotein | Target protein together with its metal/cofactor | A separate protein chain interacting with that target |

A metalloprotein without a separate binding partner can provide coordination
geometry examples, but does not by itself provide the second type of example.
Binding does not necessarily require a new coordination bond to the metal.

## What each example needs

| Data category | What to save | Why it is needed |
|---|---|---|
| Identity and provenance | PDB ID, original mmCIF, publication, experimental method, assembly, and file hashes | Trace each example to its source and reproduce preparation. |
| Target/binder assignment | Target and binder chains, residues and atoms; fixed/generated masks | Tell the model which structure is the condition and which structure to generate. |
| Coordinates and sequence | Target and binder coordinates in the same coordinate frame, protein sequences, and missing-atom masks | Provide the correct structure and relative binding pose as supervision; retain sequences for later sequence design. |
| Chemical graph | Elements, atom names, connectivity, bond types and formal charges; oxidation states recorded separately, with unknown values marked | Represent chemical identity without confusing formal charge with oxidation state. |
| Coordination annotations | Metal atom, exact donor atoms, their residues/ligands, coordinating waters if supported, and evidence sources | Supervise the correct coordination relationships. “A nearby His” is not an atom-level label. |
| Interface annotations | Contacting residues, whether the metal is at the interface, and any direct metal–protein coordination | Describe how binding occurs and support interface selection and evaluation. Distance-based contacts remain candidates unless justified. |
| Quality information | Resolution, occupancy, altloc, B factors, local validation, missing atoms, and inclusion/exclusion reasons | Avoid teaching the model from incomplete or unreliable metal sites and interfaces. |
| Dataset grouping | Protein-family group, similar binding-site group, chemical species, and train/validation/test assignment | Reduce redundancy and prevent similar examples from leaking across splits. |

These fields have different roles. Chemical features and target conditions can
enter the model; clean reference coordinates and geometry labels provide
supervision. Provenance, quality flags and grouping primarily control curation
and evaluation. They are not all neural-network input features.

## Preparation principles

1. Collect experimental complexes, CCD chemical definitions and validation
   information. Verify the relevant biological assembly and interacting chains.
2. Select a MODEL and altloc, map CCD atom names to observed atoms, and retain
   their original coordinate frame. Never fill missing experimental atoms using
   an ideal conformer without explicitly changing the data's status.
3. Review the actual chemical species. Intact cisplatin and cisplatin-derived
   Pt–protein adducts are different examples. A component ID alone is insufficient.
4. Record coordination evidence and quality decisions. Keep formal charge and
   oxidation state separate; do not force every metal into one geometry.
5. Group related proteins and sites before splitting. Exact sequence hashes
   help detect duplicates but do not replace homology/site clustering. Reserve
   a test set that is not used for model selection.
6. Export mapped structures, annotations and features with a manifest linking
   every processed record to its source and review.

Binding affinity is optional for structural supervision. If available, retain
the measurement type and assay conditions. Unknown affinity is not zero, and
an untested target–protein pair is not an experimentally established non-binder.

## How the data serve this project

- **Coordination examples** teach local metal chemistry and geometry.
- **Target–binder examples** teach protein placement and interface structure.
- **Independent evaluation examples** test whether generation generalizes.

These sets can complement each other, but a coordination-only dataset cannot
replace target–binder supervision. Count independent protein families and metal
sites after curation, not simply the number of PDB files. Sample-size needs must
be assessed from coverage and validation behavior; no sufficient size has yet
been established for this project.

## What the current code can use

The prototype trainer consumes prepared protein–ligand features and reviewed
**ligand-internal** metal geometry targets. It does not yet implement complete
metalloprotein conditioning or protein side-chain donor supervision. Target/binder
masks and broader interface labels in the proposed schema are requirements for
the next model extension, not completed training capabilities.

No experimental dataset has been imported or used for training in this work.
The completed training run used one synthetic fixture for software validation.
See [README_METAL_EXTENSION.md](README_METAL_EXTENSION.md) for implementation,
commands, verification and the proposed full pipeline.

## References

- [wwPDB Chemical Component Dictionary](https://www.wwpdb.org/data/ccd)
- [RCSB biological assemblies](https://pdb101.rcsb.org/learn/guide-to-understanding-pdb-data/biological-assemblies)
- [RCSB structure quality assessment](https://www.rcsb.org/docs/general-help/assessing-the-quality-of-3d-structures)
- [RCSB sequence clustering](https://www.rcsb.org/docs/grouping-structures/sequence-based-clustering)
