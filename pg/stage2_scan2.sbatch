#!/bin/bash
#SBATCH --job-name=stage2_scan2
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/stage2_scan2.out
#SBATCH --error=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/stage2_scan2.out
set -euo pipefail
P=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
exec $P/.pixi/envs/default/bin/python -I $P/stage2_scan2.py
