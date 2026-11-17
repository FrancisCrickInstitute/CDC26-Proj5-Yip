# atomflow-proteome

Rank proteins of the human proteome by structural similarity to an ATOMFLOW
generated backbone.

## Why this is a structure search, not a sequence search

The released ATOMFLOW checkpoint predicts rigid-body frames and a distogram.
It has **no amino-acid output head**, so a generation PDB carries no sequence:
`get_generation_pdb` writes every designed position as `ALA`, and the ligand as
chain B `HETATM`/`LIG` records. The only sequence-level route to a proteome
comparison would be to inverse-fold the backbone first (LigandMPNN/ProteinMPNN)
and BLAST the designed sequences — a different question, and one that measures
the inverse-folding model as much as the design.

This package therefore compares *geometry*:

1. the designed backbone is extracted from the ATOMFLOW output (ligand records
   stripped, single chain, residues renumbered from 1),
2. Foldseek searches it against AlphaFold DB models of the human reference
   proteome (UniProt `UP000005640`) in **TM-align mode** (`--alignment-type 1`),
   which scores on structure alone — the default 3Di+AA mode would add an
   amino-acid substitution score computed from the poly-alanine placeholder,
3. hits are collapsed to the best alignment per UniProt accession (AlphaFold
   splits proteins over 2700 residues into overlapping fragments), annotated
   with gene symbol and protein name, and ranked,
4. optionally the top *N* are re-scored with a full TM-align run over the
   complete chains (`--rescore-top`), which is the number to quote in a report.

Ranking defaults to `qtmscore`, the TM-score normalised by the **design**
length: a 120-residue binder that matches one domain of a 2000-residue protein
should rank high, and normalising by the target would hide it. `--rank-by`
switches to `ttmscore`, `alntmscore`, `lddt`, `prob` or `bits`.

## Install

```bash
conda create -n atomflow-proteome -c conda-forge -c bioconda python=3.11 foldseek
conda activate atomflow-proteome
pip install -e proteome[all]          # tmtools for exact TM-align rescoring
atomflow-proteome capabilities        # report which backends are present
```

Foldseek is the only non-pip dependency. Without it, `rank` raises with an
install hint rather than failing inside a subprocess.

## Build the proteome database (once)

```bash
atomflow-proteome fetch-db --out /path/to/proteome_db --threads 16
```

Downloads `UP000005640_9606_HUMAN_v6.tar` (5.2 GB, ~23k models including
multi-fragment entries) from the AlphaFold DB bulk area at EMBL-EBI, keeps the
gzipped PDB of each entry, pulls the UniProt annotation table, and runs
`foldseek createdb`. The tar is read as a stream, so `--limit N` gives a capped
subset for smoke tests without staging the whole archive.

```
proteome_db/
  structures/          AF-<ACC>-F<n>-model_v6.pdb.gz
  uniprot_human.tsv    accession, entry name, protein name, gene, length, reviewed, GO ids
  foldseek/human_proteome{,.index,_ca,_ss,...}
```

On NEMO: `sbatch scripts/nemo_fetch_db.sbatch` writes to
`/nemo/project/proj-datachallenge/2026/proj5-yip/data/proteome_db` by default.

## Rank

```bash
atomflow-proteome rank \
  --designs runs/atomflow_generations \      # a PDB, or a directory of them
  --db      /path/to/proteome_db/foldseek/human_proteome \
  --structures /path/to/proteome_db/structures \
  --annotations /path/to/proteome_db/uniprot_human.tsv \
  --out     rankings/batch_01 \
  --top 100 --rescore-top 25 --threads 16
```

All designs go through a single Foldseek call (the database is read once) and
the hit table is split per design afterwards.

```
rankings/batch_01/
  proteome_ranking.csv     all designs, ranked
  per_design/<name>.csv    one table per generation
  queries/<name>.pdb       the ligand-free backbone that was searched
  foldseek_hits.m8         raw Foldseek output
```

Columns: `design, rank, accession, gene, protein_name, reviewed, qtmscore,
ttmscore, alntmscore, lddt, rmsd, alnlen, qlen, tlen, qcov, tcov, evalue, prob,
target` plus `tmalign_qnorm, tmalign_tnorm, tmalign_rmsd` when rescoring ran.

`sbatch scripts/nemo_rank_proteome.sbatch <designs_dir> <out_dir>` on NEMO.

## Python API

```python
from atomflow_proteome import read_designs, rank_designs

designs = read_designs("runs/atomflow_generations")
ranking = rank_designs(designs, db="proteome_db/foldseek/human_proteome",
                       out_dir="rankings/batch_01",
                       annotations_path="proteome_db/uniprot_human.tsv",
                       structure_dir="proteome_db/structures",
                       top=100, rescore_top=25)
```

`aggregate_hits`, `rank_design` and `write_ranking` are separable if you already
have a Foldseek table.

## Reading the numbers

TM-score is length-normalised and threshold-interpretable: >0.5 means the two
chains almost certainly share a fold, 0.3-0.5 is a weak or partial match, and
<0.3 is in the range two random structures reach. De novo backbones are
idealised and often hit many small helical bundles at 0.4-0.5 without any
natural relative — treat a ranking as a shortlist of folds to inspect, not a
homology assignment. Two caveats that matter for ATOMFLOW output specifically:

- the 3Di k-mer prefilter can miss remote matches for idealised backbones;
  `--exhaustive` aligns against every entry (hours, not minutes) when recall
  matters more than runtime,
- the ligand is not part of the search. A design ranked against the proteome
  tells you which human folds the *protein* resembles, not which human proteins
  bind the same ligand; for that, search the hits' PDB entries for the ligand
  code separately.

## Tests

```bash
cd proteome && python -m pytest -q      # 34 tests, no network and no Foldseek needed
```

Foldseek and the AFDB download are stubbed in the suite; the TM-align tests skip
when `tmtools` is absent.
