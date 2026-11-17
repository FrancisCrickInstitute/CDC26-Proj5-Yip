#!/bin/bash
#SBATCH --job-name=pg_check_data
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out

set -euo pipefail
cd /nemo/project/proj-datachallenge/2026/proj5-yip
PY=/nemo/project/proj-datachallenge/2026/proj5-yip/.pixi/envs/default/bin/python
"$PY" pg/check_processed.py
