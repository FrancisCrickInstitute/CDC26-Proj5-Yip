#!/bin/bash
#SBATCH --job-name=pg_tierA_eval
#SBATCH --partition=ga100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=10:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Tier A zero-shot evaluation: paired denoising losses on every usable Tier A site.
# Baseline = untuned upstream AtomFlow (organometallic columns zero). Submitted with
# --dependency=afterok:<smoke>,afterany:<Stage 2> so it uses Stage 2's final checkpoint.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
# freeze which file "Stage 2 final" is: last.ckpt is overwritten if Stage 2 is ever resumed
LAST=$(ls $PG/runs/stage2/stage2-step=*.ckpt | sort | tail -1)
echo "Stage 2 final checkpoint: $LAST"
$PY $PG/eval_tierA.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/tierA_eval --t-grid 0.1,0.3,0.5,0.7,0.9 --draws 2 \
    --model "base=$AF/checkpoint/atomflow.pt" \
    --model "stage1_sel=$PG/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt" \
    --model "stage2_s750=$PG/runs/stage2/stage2-step=000750.ckpt" \
    --model "stage2_final=$LAST"
