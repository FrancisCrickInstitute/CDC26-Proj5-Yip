#!/bin/bash
#SBATCH --job-name=pg_ovf_seeds
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --array=1-3
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%A_%a.out
# Run-to-run spread of the 10-item Tier C overfit under the v3 features, so the 1.91 vs
# 1.62 A gap against the v2 run can be read as signal or as init noise. Eval draws are
# pinned inside overfit.py, so only model init and batch order vary.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
SEED=$((2026 + SLURM_ARRAY_TASK_ID))
$PG/run.sh python $PG/overfit.py --source finetune --tiers C --n-items 10 \
    --max-tokens 200 --steps 4000 --pos-weight 1.0 --coord-weight 1.0 --seed "$SEED" \
    --out $PG/runs/overfit10_metal_v3_seed${SEED}.json
