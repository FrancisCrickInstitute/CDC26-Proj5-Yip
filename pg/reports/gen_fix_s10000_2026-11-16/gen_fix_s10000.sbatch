#!/bin/bash
#SBATCH --job-name=pg_gen_fix_s10000
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# DOES MORE TRAINING HELP OR HURT? The fix arm (violation weight 0.5 + hint dropout 0.5) ran to
# max_steps=10000 in four slots (64023016 -> 64040241 -> 64041643, from 63990248). Everything we
# know about this fine-tune so far was measured at step 5000:
#
#   stage2_fix @5000, clashes / sampler violation:
#     1t3p_RU7  3 / 1.24 (s0), 4 / 1.20 (s1)      1czs_PHG  1 / 1.45 (s0), 0 / 1.20 (s1)
#     1rfs_FES  1 / 1.16                          4h8p_HEM  12 / 1.61
#   original fine-tune @2750: 278 / 58 / 71 / 695 clashes.
#
# Val loss cannot answer this: on this model val loss and generation quality have moved in OPPOSITE
# directions before (job 63974602 -- step 2750 had the best val metrics and the worst structures).
# So sample the final checkpoint on the SAME four sites with the SAME seeds and compare directly.
#
# STEP 10000 EXACTLY, or nothing -- same rule as the attribution job. The comparison is
# step-5000-vs-step-10000 with every other variable held; sampling whatever checkpoint happens to be
# newest would put a second variable back in. If the file is missing, FAIL rather than substitute.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2_fix/stage2-step=010000.ckpt
if [ ! -s "$CKPT" ]; then
    echo "MISSING $CKPT -- the fix arm did not reach max_steps."
    echo "Newest checkpoints present:"
    ls -1 $PG/runs/stage2_fix/stage2-step=*.ckpt 2>/dev/null | tail -3 || echo "  (none)"
    echo "Not sampling a different step: that would confound the comparison. Resubmit later."
    exit 1
fi
echo "final fix checkpoint: $CKPT"
ls -la "$CKPT"

# 1. Tier A cofactors, 2 draws each -- same sites and seeds as runs/generate_s2750, runs/gen_fix_s5000.
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_fix_s10000/tierA --length 100 --samples 2 \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "stage2_fix_s10000=$CKPT"

# 2. In-distribution cofactors from Stage 2's own val split -- same sites and seed as runs/gen_indist.
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_fix_s10000/indist --length 100 --samples 1 \
    --site 1rfs_FES --site 4h8p_HEM \
    --model "stage2_fix_s10000=$CKPT"

echo "DONE $(date -Is)"
