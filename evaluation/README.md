# atomflow-eval

Evaluation metrics for ATOMFLOW ligand-binding protein design, implementing the
protocol of *Design of Ligand-Binding Proteins with Atomic Flow Matching*
(ICLR 2026 submission), sections 5.2-5.4 and appendices A.5-A.6.

Nothing in this package generates structures.  It scores them, so it works on
samples from the released checkpoint, from a reimplementation, or from a
baseline, as long as they are written as PDB/mmCIF plus an SDF ligand.

## Install

```bash
cd evaluation
pip install -e ".[test]"            # core metrics
pip install -e ".[all]"             # plus PoseBusters, TM-align, ProLIF
pytest tests -q
```

The core requirements are numpy, scipy, pandas, RDKit and Biopython.  Everything
else is optional and gated behind an adapter.

## What is implemented

| Paper | Metric | Implementation | Needs |
|---|---|---|---|
| 5.2 | scRMSD, designable fraction (Table 2) | `designability.sc_rmsd`, `designability.designability_table` | - |
| 5.2 | LigandMPNN sequence design (8 per backbone) | `designability.design_sequences` | LigandMPNN |
| 5.2 | ESMFold refolding | `designability.fold_sequences` | ESMFold |
| 5.2 | end-to-end self-consistency | `designability.run_self_consistency` | both of the above |
| 5.2 / A.6 | PoseBusters validity, pass-all / pass >= n-1 | `validity.bust`, `validity.validity_summary` | PoseBusters |
| 5.2 / A.6 | clash | `conformer.clash_count` | - |
| 5.2 / A.6 | strain | `conformer.strain_energy` | - |
| 5.2 / A.6 | interactions | `conformer.count_interactions` | - |
| 5.2 / A.6 | the same three from the reference toolkit | `conformer.posecheck_metrics` | PoseCheck |
| A.4 / 5.2 | backbone violations, CA violation count | `conformer.backbone_violations`, `conformer.ca_clash_count` | - |
| A.6 | ligand bond-length and bond-angle distributions (Fig. S3) | `geometry.bond_length_distribution`, `geometry.compare_bond_lengths` | - |
| A.6 | Ramachandran distributions (Fig. S4) | `geometry.ramachandran`, `geometry.ramachandran_histogram` | - |
| 5.3 | AutoDock Vina score, minimum over conformations (Fig. 5) | `affinity.vina_score`, `affinity.min_vina_score` | Vina |
| 5.3 | side-chain packing before scoring | `affinity.pack_side_chains` | Rosetta |
| 5.3 | min_ipAE (Fig. 6) | `affinity.min_ipae` | - |
| 5.3 | the PAE matrix it reduces | `affinity.chai1_pae` | Chai-1 |
| 5.3 | PLIP interaction profile (Fig. 7, 2GJ case study) | `affinity.plip_profile` | PLIP |
| 5.4 | diversity: cluster count vs threshold (Fig. 8A) | `diversity.cluster_counts`, `diversity.diversity_curve` | TM-align for the matrix |
| 5.4 | the MaxCluster backend the paper used | `diversity.maxcluster_matrix` | MaxCluster |
| 5.4 | novelty: pdbTM (Fig. 8B) | `diversity.foldseek_search`, `diversity.max_pdbtm` | FoldSeek |
| A.6 | speed benchmark (Table 3) | `speed.time_generation`, `speed.speedup_table` | - |

Metrics marked `-` are computed in-process and need no external tool.  Ask the
installed environment what it can do:

```bash
atomflow-eval capabilities
```

Each adapter raises `external.ToolUnavailable` with an install hint rather than
failing deep inside a subprocess, so a partial environment still produces the
metrics it can.

## Scoring a batch

```python
from atomflow_eval import report

frame = report.score_many([
    {"protein": "designs/sam_150_0.pdb",
     "ligand":  "designs/sam_150_0_ligand.sdf",
     "refolds": sorted(Path("designs/sam_150_0_refold").glob("*.pdb")),
     "ligand_name": "SAM", "length": 150},
    ...
])
paths = report.write_report(frame, "eval_out")
print(report.summarise(frame)["designable_fraction"])
```

or from the shell:

```bash
atomflow-eval score designs/ --out eval_out --ligand-suffix _ligand.sdf
```

`score_complex` records a per-metric failure under `errors` instead of aborting
the batch, so one unsanitizable ligand does not lose the rest of the run.

## Protocol constants from the paper

* scRMSD: 8 LigandMPNN sequences per backbone, ESMFold refolding, success at
  `scRMSD < 2 A` (`designability.SC_RMSD_THRESHOLD`, `N_SEQUENCES`).
* Evaluation set: FAD, SAM, IAI, OQO.  Extended set (appendix A.5): ligands from
  6cjs, 6e4c, 6gj6, 5zk7, 6qto, 6i78, 6ggd, 6cjj, 6i67, 6iby, 6nw3, 6o5g, 6hlb,
  6efk, 6gga, 6mhd, 6i8m, 6s56, 6tel, 6ffe.
* Sampling for designability: 10 structures per ligand at lengths
  100, 150, 200, 250, 300.
* Diversity: 100 structures of 200 residues per ligand.
* Novelty: 4 structures per residue count in 100..300.
* Speed: 3 repeats per length, exclusive GPU access.

## Choices that the paper leaves open

Several definitions are named but not pinned down in the paper.  Where that
happens the implementation follows the most common convention and says so:

* **Clash tolerance.** The paper describes clash as atom pairs "within a distance
  smaller than their van der Waals radii".  `clash_count` defaults to PoseCheck's
  0.5 A allowance (`tolerance=0.5`); pass `tolerance=0.0` for the literal
  reading.  Radii are Bondi values, not the single 1.5 A the released ATOMFLOW
  featuriser assigns to every ligand atom.
* **Interaction criteria.** `count_interactions` applies distance-only criteria
  on heavy atoms, because designed backbones carry no side-chain hydrogens for an
  angular hydrogen-bond test.  Use `posecheck_metrics` for ProLIF's full criteria
  when quoting numbers against the paper.
* **Diversity linkage.** The paper thresholds "the maximum distance within a
  cluster", which is the complete-linkage criterion, so `cluster_counts` uses
  complete linkage on `1 - TM-score`.
* **min_ipAE blocks.** `min_ipae` takes the minimum over both off-diagonal blocks
  of the PAE matrix by default; `symmetric=False` restricts it to
  protein-rows/ligand-columns.
* **Strain force field.** UFF by default, matching PoseCheck.  Strain is measured
  against the same force field used for relaxation, so a pose relaxed under MMFF
  carries a small non-zero UFF strain.
* **TM-score.** `align.tm_score` is the iterative-extension TM-score for a known
  residue correspondence, which is the case for scRMSD.  For designs whose
  correspondence is unknown, `align.tm_align` drives TM-align through `tmtools`.

## Tests

`pytest tests -q` exercises every in-process metric against analytically known
answers: an ideal-geometry backbone built from Engh-Huber internal coordinates
(so the extracted torsions, peptide bond lengths and violation counts have exact
expected values), constructed clash and interaction geometries, block-structured
TM-score matrices with known cluster counts, and PAE matrices with a planted
interface minimum.  Tests for an absent external tool skip rather than fail.
