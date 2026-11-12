#!/bin/bash
#SBATCH --job-name=afdb-human-db
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out
# Download the AlphaFold human proteome (5.2 GB transfer, ~23k models) and
# build the Foldseek database.  Run once; the database is then read-only.
set -euo pipefail

PROJECT=/nemo/project/proj-datachallenge/2026/proj5-yip
DB_ROOT=${1:-$PROJECT/data/proteome_db}

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate atomflow-proteome

atomflow-proteome fetch-db --out "$DB_ROOT" --threads "${SLURM_CPUS_PER_TASK:-8}"
