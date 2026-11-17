#!/bin/bash
#SBATCH --job-name=pg_gen_hints
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# THE HINT TEST. pair_feat's PROT_METAL_HINT channel is a model INPUT, filled during training
# from ground-truth coordinates (residues within 2.65 A of a metal) and used as the mask that
# coord_restraint is computed over. 92.3% of Stage 2's 6,271 training sites have such contacts
# (modal count 1-2). At generation nothing fills it unless hints are passed -- so every
# generation run so far gave the model all zeros, and coord_restraint, the term Stage 2 improved
# most (-65%), was identically zero while sampling.
#
# Arm 1 (this job): supply 2 hints, matching the modal training count. If the fine-tune then
# generates cleanly, the collapse is a train/inference mismatch rather than damaged weights, and
# retraining without fixing the mismatch would be wasted effort.
# base is included as a control: it generates cleanly WITHOUT hints, so it should not get worse
# WITH them.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2/stage2-step=002750.ckpt
HINTS="34,67"
echo "coordination hints: $HINTS (1-based residues, auto-bound to first metal)"
$PY $PG/generate_structures.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_hints --length 100 --samples 1 --coord-hints "$HINTS" \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "base=$AF/checkpoint/atomflow.pt" --model "stage2_s2750=$CKPT"
