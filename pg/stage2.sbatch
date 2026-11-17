#!/bin/bash
#SBATCH --job-name=pg_stage2
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Stage 2: pocket + ligand co-diffusion on tiers B/C/D with a 20% tmQM co-mix.
# Submitted with --dependency=afterok:<Stage 1 job>, so it only runs if Stage 1 finished
# AND passed its freeze check (train_tmqm_stage1.py returns 1 otherwise).
#
# Step 1 picks the Stage 1 checkpoint from the validation curve (val/loss minimised subject
# to val/smoothlddt not degrading beyond noise; rule in select_stage1_ckpt.py) and exports
# it as a plain fm.state_dict(). Step 2 trains Stage 2 from it. Hyperparameters mirror
# Stage 1 (lr 1e-4, accum 8, 7 workers, ckpt every 250, 10000 optimizer steps, 12 h).
# Stage 2 items carry protein pockets, so they are slower than tmQM: if 10000 steps do not
# fit in 12 h the step checkpoints remain but atomflow_stage2.pt will not be written.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
S1=$PG/runs/stage1_tmqm
SEL=$S1/selection
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader

echo "=== Step 1: select Stage 1 checkpoint ==="
$PY $PG/select_stage1_ckpt.py --run-dir $S1 --out-dir $SEL --atomflow-root "$AF"
test -s $SEL/atomflow_stage1_selected.pt

echo "=== Step 2: Stage 2 training ==="
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  $SEL/atomflow_stage1_selected.pt \
    --out-dir    $PG/runs/stage2 \
    --lr 1e-4 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
