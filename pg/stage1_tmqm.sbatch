#!/bin/bash
#SBATCH --job-name=pg_stage1_tmqm
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Stage 1: tmQM ligand-only warm-up of the NEW organometallic input columns only.
#   * 102,557 isolated transition-metal complexes, 30 metals, no protein -- so Tier A
#     (the organometallic test set) cannot leak in.
#   * Everything frozen except 4 column slices (86.7 K of 5.7 M params); the run verifies
#     at the end that every protein-learned weight is still bit-identical.
#   * batch size pinned to 1: FeatureEmbedder tiles the time embedding in a way that only
#     broadcasts correctly at B=1, so the effective batch comes from --accum.
#
# Step budget: max_steps counts OPTIMIZER steps, so with --accum 8 each one is 8 forward/
# backward passes. Measured throughput on this data is ~0.33 optimizer steps/s, i.e. about
# 14k steps in 12h. 10000 leaves margin for validation and for the larger complexes, and
# step-based checkpointing means an early stop still leaves usable weights.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
$PG/atomflow-ref/.pixi/envs/default/bin/python $PG/train_tmqm_stage1.py \
    --atomflow-root "$AF" \
    --train-index $PG/organometallic/tmqm_full/tmqm_train.json \
    --val-index   $PG/organometallic/tmqm_full/tmqm_val.json \
    --data-dir    $PG/organometallic/tmqm_full \
    --init-ckpt   "$AF/checkpoint/atomflow.pt" \
    --out-dir     $PG/runs/stage1_tmqm \
    --lr 1e-4 --batch-size 1 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
