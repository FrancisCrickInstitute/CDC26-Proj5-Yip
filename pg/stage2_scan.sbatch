#!/bin/bash
#SBATCH --job-name=stage2_scan
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/stage2_scan.out
#SBATCH --error=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/stage2_scan.out
set -euo pipefail
P=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
exec $P/.pixi/envs/default/bin/python -I $P/stage2_scan.py
