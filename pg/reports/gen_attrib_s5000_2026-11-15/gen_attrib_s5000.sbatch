#!/bin/bash
#SBATCH --job-name=pg_gen_attrib_s5000
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# THE ATTRIBUTION RESULT: generate from the reweighting-only arm (hint dropout 0.0) on the same
# four sites and seeds as job 64040490, so the two arms can be compared structure for structure.
#
# stage2_fix (reweighting + dropout) at step 5000 gave, as clashes / sampler violation:
#   1t3p_RU7  3 / 1.24     1czs_PHG  1 / 1.45     1rfs_FES  1 / 1.16     4h8p_HEM  12 / 1.61
# against the original fine-tune's 278 / 58 / 71 / 695. If this arm lands in the same place,
# hint dropout was not doing the work and leaves the recipe.
#
# STEP 5000 EXACTLY, or nothing. The whole point of this arm is a single-variable comparison,
# and sampling it at a different step would put the step back in as a second variable. If the
# checkpoint is not there -- the resume (64041538) died early, or had not reached 5000 -- this
# job FAILS rather than quietly sampling whatever is newest. Resubmit once the step exists.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2_attrib/stage2-step=005000.ckpt
if [ ! -s "$CKPT" ]; then
    echo "MISSING $CKPT -- the attribution arm has not reached step 5000."
    echo "Newest checkpoints present:"
    ls -1 $PG/runs/stage2_attrib/stage2-step=*.ckpt 2>/dev/null | tail -3 || echo "  (none)"
    echo "Not sampling a different step: that would confound the comparison. Resubmit later."
    exit 1
fi
echo "attribution checkpoint: $CKPT"
ls -la "$CKPT"

# 1. Tier A cofactors, 2 draws each -- same sites and seeds as runs/generate_s2750.
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_attrib_s5000/tierA --length 100 --samples 2 \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "stage2_attrib_s5000=$CKPT"

# 2. In-distribution cofactors from Stage 2's own val split -- same sites and seed as runs/gen_indist.
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_attrib_s5000/indist --length 100 --samples 1 \
    --site 1rfs_FES --site 4h8p_HEM \
    --model "stage2_attrib_s5000=$CKPT"

echo "DONE $(date -Is)"
