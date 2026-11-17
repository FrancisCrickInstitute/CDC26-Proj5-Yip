#!/bin/bash
#SBATCH --job-name=datainv_scan
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out

set -euo pipefail
PY=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/.pixi/envs/default/bin/python
"$PY" -I /nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_scan.py \
  > /nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_results.txt 2>&1
echo done
