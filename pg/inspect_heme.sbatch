#!/bin/bash
#SBATCH --job-name=pg_heme
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/run.sh python $PG/inspect_heme.py 101m_HEM
