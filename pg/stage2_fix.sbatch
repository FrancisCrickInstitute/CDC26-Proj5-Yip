#!/bin/bash
#SBATCH --job-name=pg_stage2_fix
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Stage 2, corrected. Identical to the original run except for two changes, each one measured
# rather than guessed (diagnosis: pg/reports/diagnosis_2026-11-13/README.md):
#
#  --violation-weight 0.5   was 0.05. Decomposing the loss delta showed coord_restraint
#     (weight 1.5) contributing -18.13 against violation's +1.76 at t=0.99, so a 20x
#     coordination gain outweighed a 3x steric failure ~10:1 and the summed loss could not
#     express the collapse. The measured flip weight is w* ~ 0.52; 0.5 sits just under it and
#     puts violation on a par with smoothlddt.
#
#  --hint-dropout 0.5       pair_feat's PROT_METAL_HINT channel is filled from ground-truth
#     coordinates in training and is also the mask coord_restraint is computed over. 92.3% of
#     train sites have contacts, so the model almost always sees it -- and at generation nothing
#     fills it, making coord_restraint identically zero exactly when sampling. Supplying hints at
#     generation recovers 2.5-5x of the damage on 3 of 4 cofactors and nothing on heme, so this
#     is a contributing cause, not the whole one. Dropout trains the model for both regimes.
#
# Everything else is held fixed for comparability: same Stage 1 init, lr 1e-4, accum 8, 7
# workers, 20% tmQM co-mix, ckpt every 250, 10000 max steps, 12 h. NOT changed: freeze-pair-stack
# (left off), coord_weight (left at 1.5). Two variables move, so attribution between them will
# need a follow-up; the alternative was four 12 h GPU jobs.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
SEL=$PG/runs/stage1_tmqm/selection
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
test -s $SEL/atomflow_stage1_selected.pt
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  $SEL/atomflow_stage1_selected.pt \
    --out-dir    $PG/runs/stage2_fix \
    --violation-weight 0.5 --hint-dropout 0.5 \
    --lr 1e-4 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
