#!/bin/bash
#SBATCH --job-name=pg_ovf_metal_pw15
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
nvidia-smi --query-gpu=name --format=csv,noheader
$PG/run.sh python $PG/overfit.py --source finetune --tiers C --n-items 10 \
    --max-tokens 200 --steps 4000 --pos-weight 1.0 --coord-weight 1.0 \
    --out $PG/runs/overfit10_metal_pw15.json
