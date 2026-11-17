#!/bin/bash
#SBATCH --job-name=proteome-rank
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=%x-%j.out
# Rank the human proteome against a directory of ATOMFLOW generation PDBs.
#   sbatch nemo_rank_proteome.sbatch <designs_dir> <out_dir>
set -euo pipefail

PROJECT=/nemo/project/proj-datachallenge/2026/proj5-yip
DESIGNS=${1:?usage: nemo_rank_proteome.sbatch <designs_dir> <out_dir>}
OUT=${2:?usage: nemo_rank_proteome.sbatch <designs_dir> <out_dir>}
DB_ROOT=${3:-$PROJECT/data/proteome_db}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate atomflow-proteome

atomflow-proteome rank \
  --designs "$DESIGNS" \
  --db "$DB_ROOT/foldseek/human_proteome" \
  --structures "$DB_ROOT/structures" \
  --annotations "$DB_ROOT/uniprot_human.tsv" \
  --out "$OUT" \
  --top 100 \
  --rescore-top 25 \
  --threads "${SLURM_CPUS_PER_TASK:-8}"
