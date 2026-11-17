#!/bin/bash
#SBATCH --job-name=datainv_res2
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
/nemo/project/proj-datachallenge/2026/proj5-yip/pg/.pixi/envs/default/bin/python -I   /nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_res2.py   > /nemo/project/proj-datachallenge/2026/proj5-yip/pg/datainv_res2.txt 2>&1
