#!/bin/bash
#SBATCH --job-name=pg_stage2_fix_resume
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Resume of pg_stage2_fix (63990248), which hits its 12 h limit at ~step 2750 of 10000.
# Identical arguments to stage2_fix.sbatch plus --resume-ckpt (added to train_stage2.py
# 2026-11-14; original kept as train_stage2.py.bak_20261114). Resumes from the highest-numbered
# stage2-step=*.ckpt rather than last.ckpt, in case last.ckpt was mid-write at the time-limit kill.
# Re-submit this same script to continue further; each run picks up the newest checkpoint.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
SEL=$PG/runs/stage1_tmqm/selection
OUT=$PG/runs/stage2_fix
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
test -s $SEL/atomflow_stage1_selected.pt
RESUME=$(ls $OUT/stage2-step=*.ckpt | sort | tail -1)
test -s "$RESUME"
echo "resuming from $RESUME"
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  $SEL/atomflow_stage1_selected.pt \
    --resume-ckpt "$RESUME" \
    --out-dir    $OUT \
    --violation-weight 0.5 --hint-dropout 0.5 \
    --lr 1e-4 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
