# Which human proteins resemble ATOMFLOW's ligand-binding designs?

Structural search of the AlphaFold human proteome against the backbones generated in
Ruan's ATOMFLOW runs, with a known-binder cross-check and a backbone-quality audit.

**Short answer.** Every design adopts a real, compact human-like fold — each ligand a
*different* fold — but known binders of the conditioning ligand turn up among the top hits
no more often than chance: the zinc design has 10 known zinc binders in its top 50 against
6.2 expected (p = 0.09) and two in its top 10, the ATP design 2 against 1.9 expected, and
the haem and OQO designs none at all. No design is enriched.
At the covalent level the backbones are not physical: peptide C–N bonds span 0.57–1.78 Å.
The same defect is present in the authors' own released example, so it is a property of
ATOMFLOW output, not of these runs.

## 1. What was analysed

| | |
|---|---|
| Source | `/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/{runs,outputs}` |
| Files found | 20 generation PDBs, collapsing to **5 distinct structures** by SHA-256 (the `parity_*` directories are byte-identical repeats) |
| Ligands | OQO, ZN, HEM (two runs), ATP |
| Model | released / zero-init metal checkpoint — `exp02`/`exp03` `status.json` record `m3_train: skipped` |
| Not included | the second training run: jobs `63968350`, `63968351` were still **PENDING** in `squeue` at the time of analysis, and no generations exist from a trained checkpoint |

Ligand identities (RCSB chemical component dictionary): **OQO** =
C26 H23 Cl F N9 O, a factor XIa inhibitor; **ZN** = zinc ion; **HEM** = protoporphyrin IX
containing Fe (haem *b*); **ATP** = adenosine-5'-triphosphate.

## 2. Method

### 2.1 Why the comparison is structural

The released ATOMFLOW checkpoint predicts rigid-body frames and a distogram; it has no
amino-acid output head, so a generation PDB carries no sequence (every position is written
as `ALA`). A sequence-level proteome comparison would first need an inverse-folding step
and would then measure that model as much as the design. The comparison here is therefore
of geometry.

### 2.2 Ranking pipeline (`atomflow-proteome`, branch `feature/proteome-similarity`)

1. **Extract the designed backbone** — ligand `HETATM`/`CONECT` records stripped, single
   chain, residues renumbered from 1, PDB columns normalised.
2. **Search** with Foldseek 10 in **TM-align mode** (`--alignment-type 1`) against
   AlphaFold DB models of the human reference proteome `UP000005640` — 23,586 models,
   20,550 accessions. TM-align mode scores on geometry alone; the default 3Di+AA mode
   would add an amino-acid substitution score computed from the poly-alanine placeholder.
3. **Collapse** hits to the best alignment per UniProt accession (AlphaFold fragments
   proteins over 2,700 residues), annotate with gene symbol and protein name.
4. **Rank** by TM-score normalised over the *design* (`qtmscore`), so a 100-residue binder
   matching one domain of a 2,000-residue protein still ranks.
5. **Re-score** the top 30 with a full TM-align run over the complete chains; the reported
   TM-scores are these exact values.

```bash
atomflow-proteome rank --designs <dir> --db <db>/foldseek/human_proteome \
  --structures <db>/structures --annotations <db>/uniprot_human.tsv \
  --out <out> --top 200 --rescore-top 30 --threads 8
```

Runtime: 51 s for five designs against the whole proteome on 8 cores.

### 2.3 Known-binder reference

For each ligand, human polymer entities in PDB entries containing that chemical component
(RCSB search, taxonomy 9606), mapped to UniProt and intersected with the searched
proteome: **OQO 1** (P03951, coagulation factor XI), **HEM 137**, **ATP 789**, **ZN 2,566**.
Enrichment of these sets in each design's top hits was tested with the hypergeometric
distribution against the 20,550-accession background.

### 2.4 Backbone quality

Measured with `atomflow_eval.geometry` (branch `feature/evaluation-metrics`) against a
reference of 150 randomly drawn AlphaFold human models (90,773 residues): peptide C–N bond
lengths, φ/ψ torsions and their Jensen–Shannon divergence from the natural distribution,
ω trans fraction, chain breaks, non-local Cα–Cα clashes, radius of gyration against
2.2·N^0.38. The authors' shipped `example_pdb.pdb` was run through the same checks as a
control.

## 3. Results

### 3.1 Each ligand yields a distinct, real human fold

![Top human proteome matches per design](figures/ruan_designs_proteome_hits.png)

| design | ligand | top 5 human proteins | best TM | hits ranked |
|---|---|---|---|---|
| OQO_L100_s2026__minimal | OQO | XIAP, BIRC3, BIRC2, BIRC7, BIRC5 | 0.55 | 79 |
| ZN_L100_s2026__metal | ZN | PIK3AP1, MAP3K15, IDH3A, UBA2, NPHP3 | 0.64 | 200 |
| ATP_L120_s7__try_atp | ATP | FABP4, FABP3, FABP9, PMP2, FABP7 | 0.68 | 200 |
| HEM_L120_s2026__metal | HEM | BAZ2A, CECR2, BAZ1A, BAZ2B, PHIP | 0.87 | 172 |
| HEM_L120_s2026__fixed_mode | HEM | CREBBP, EP300, BRD4, BRDT, BRD3 | 0.87 | 200 |

All five designs exceed TM 0.5 to at least one human protein — the conventional same-fold
threshold — so these are real folds, not generic blobs.

### 3.2 The pipeline is self-consistent

Pairwise TM-score between the designs themselves:

| | ATP | HEM (fixed) | HEM (metal) | OQO | ZN |
|---|---|---|---|---|---|
| **ATP** | 1.00 | 0.26 | 0.27 | 0.38 | 0.32 |
| **HEM (fixed)** | 0.26 | 1.00 | 0.89 | 0.39 | 0.29 |
| **HEM (metal)** | 0.27 | 0.89 | 1.00 | 0.39 | 0.29 |
| **OQO** | 0.38 | 0.39 | 0.39 | 1.00 | 0.31 |
| **ZN** | 0.32 | 0.29 | 0.29 | 0.31 | 1.00 |

The two HEM runs (`metal` and `fixed_mode` configurations, same seed) converge on the same
backbone (TM 0.89) and share 43 of their top 50 hits. Across different ligands the designs
are unrelated (TM 0.26–0.39) and their top-50 hit sets are **disjoint** — same input, same
fold; different ligand, different fold.

### 3.3 Known binders appear no more often than chance

| design | ligand | known binders in top 50 | expected by chance | hypergeometric p |
|---|---|---|---|---|
| ATP_L120_s7__try_atp | ATP | 2 | 1.92 | 0.577 |
| HEM_L120_s2026__fixed_mode | HEM | 0 | 0.33 | nan |
| HEM_L120_s2026__metal | HEM | 0 | 0.33 | nan |
| OQO_L100_s2026__minimal | OQO | 0 | 0 | nan |
| ZN_L100_s2026__metal | ZN | 10 | 6.24 | 0.0871 |

None of the four ligands shows significant enrichment. The haem designs rank
bromodomain/BAZ proteins, none of which binds haem; the ATP design ranks the fatty-acid
binding protein family; the OQO design ranks the BIR-domain IAP family, while OQO's only
human co-crystal partner — factor XI (P03951) — does not appear anywhere in its hit list
(79 hits above threshold). The ZN design's 10 known zinc binders in its top 50 against 6.2
expected is the closest to a signal, and it is not significant (p = 0.09).

### 3.4 Realistic folds, unphysical bonds

![Backbone geometry versus natural structures](figures/ruan_designs_backbone_quality.png)

| design | n_res | C-N in 1.25-1.40 % | C-N min | C-N max | rama favoured % | JS vs natural | CA clashes <4A | breaks | Rg | Rg expected |
|---|---|---|---|---|---|---|---|---|---|---|
| ATP_L120_s7__try_atp | 120 | 34.5 | 0.63 | 1.78 | 91.5 | 0.601 | 0 | 0 | 13.9 | 13.6 |
| HEM_L120_s2026__fixed_mode | 120 | 52.1 | 0.88 | 1.72 | 100 | 0.414 | 0 | 0 | 15.5 | 13.6 |
| HEM_L120_s2026__metal | 120 | 55.5 | 0.57 | 1.59 | 98.3 | 0.434 | 0 | 0 | 16 | 13.6 |
| OQO_L100_s2026__minimal | 100 | 35.4 | 0.6 | 1.66 | 98 | 0.429 | 0 | 0 | 13.1 | 12.7 |
| ZN_L100_s2026__metal | 100 | 42.4 | 0.73 | 1.63 | 98 | 0.353 | 0 | 0 | 13.3 | 12.7 |

Natural reference: C–N 1.337 ± 0.007 Å with **100 %** of bonds in 1.25–1.40 Å, 90.4 %
Ramachandran-favoured. Designs are *better* than natural on the Ramachandran criterion
(91–100 % favoured) and have no chain breaks, no Cα–Cα clashes under 4 Å, 100 % trans ω,
and radii of gyration within 0.3–2.4 Å of expectation — but only 34–56 % of their peptide
bonds are physical.

**Control.** The authors' released `example_pdb.pdb`: C–N 1.328 ± 0.153 Å, 55.6 % in range,
minimum 0.71 Å, 96.9 % Ramachandran-favoured, no clashes, JS 0.430 — statistically the same
picture as these runs. The defect is inherited from ATOMFLOW, not introduced here.

## 4. How to read this

- The ranking answers *which human folds this backbone resembles*. It is not a binding
  prediction: the ligand takes no part in the search.
- The absence of binder enrichment is consistent with the model being untrained for these
  ligands — these generations come from the released/zero-init checkpoint. Re-running after
  the pending training jobs land is the direct test of whether training moves the hits
  toward genuine binders.
- The peptide-bond distortion means any downstream step that assumes a valid covalent
  backbone (inverse folding, refolding, docking, minimisation) should be preceded by a
  constrained idealisation/relax.
- The ZN design carries a single ligand atom, so "pocket" for that case is a single
  coordination site; treat its ranking with more caution than the others.

## 5. Reproducing

The database build is a one-off (5.2 GB AFDB transfer, ~10 min; `scripts/nemo_fetch_db.sbatch`
on the cluster). Ranking new generations needs only the `rank` command above, or
`sbatch scripts/nemo_rank_proteome.sbatch <designs_dir> <out_dir>`. The known-binder sets
and the geometry audit are reproduced by the code in this analysis.

## 6. Files

- [ruan_designs_proteome_predictions.csv](results/ruan_designs_proteome_predictions.csv) — 851 ranked human proteins across the five designs, with TM-scores and known-binder flags
- [ruan_designs_backbone_quality.csv](results/ruan_designs_backbone_quality.csv) — per-design geometry audit
- [ruan_designs_binder_enrichment.csv](results/ruan_designs_binder_enrichment.csv) — enrichment test, top 20 and top 50

Slides covering the same material: [`atomflow_proteome_similarity_deck.pptx`](atomflow_proteome_similarity_deck.pptx).
