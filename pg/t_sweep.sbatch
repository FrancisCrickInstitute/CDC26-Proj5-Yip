#!/bin/bash
#SBATCH --job-name=pg_t_sweep
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Resolve Stage 2's validation loss by noise level t instead of averaging over it.
# Validation draws t ~ U(0.02,1) and reports one number; generation starts at t=1 and walks
# a 100-step schedule, so an early error compounds. If the fine-tune helps at low/mid t but
# hurts near t=1, that reconciles "val loss -21%" with "generated structures collapse".
# Grid is deliberately dense near 1. Same B/C/D validation sites the -21% was measured on.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
$PY $PG/eval_t_sweep.py \
    --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/t_sweep --sites 24 --draws 2 \
    --t-grid 0.1,0.3,0.5,0.7,0.85,0.95,0.99 \
    --model "base=$AF/checkpoint/atomflow.pt" \
    --model "stage2_s2750=$PG/runs/stage2/stage2-step=002750.ckpt"
cat $PG/runs/t_sweep/report.md
