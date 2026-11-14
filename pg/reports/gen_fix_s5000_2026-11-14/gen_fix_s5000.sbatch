#!/bin/bash
#SBATCH --job-name=pg_gen_fix_s5000
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# THE DECISIVE TEST for the corrected Stage 2 run (violation weight 0.05 -> 0.5, hint dropout 0.5).
#
# For this model val loss and generation quality move in OPPOSITE directions (job 63974602:
# the best-val checkpoint generated the worst structures), so neither the training curve nor
# the Tier A denoising eval can say whether the fix works. Only generation can. The corrected
# run's step-5000 checkpoint is the first one far enough past the resume to be worth sampling.
#
# base is NOT re-run: seeding is per (ligand, draw) and base reproduced bit-for-bit across two
# SLURM jobs, so the existing base structures in runs/generate_s2750 and runs/gen_indist are the
# control for exactly these sites and seeds. Compare against those.
#
# PASS looks like: clashes near base's 0-3 and sampler violation near base's ~3.
# FAIL looks like: clashes in the tens-to-hundreds, i.e. the collapse survived the reweighting,
# in which case keep the reweighting and drop the hint dropout (the hint test already weakened
# the dropout's rationale).
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2_fix/stage2-step=005000.ckpt
test -s "$CKPT"
echo "corrected checkpoint: $CKPT"
ls -la "$CKPT"

# 1. Tier A cofactors, 2 draws each -- same sites and seeds as runs/generate_s2750 (job 63974602).
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_fix_s5000/tierA --length 100 --samples 2 \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "stage2_fix_s5000=$CKPT"

# 2. In-distribution cofactors from Stage 2's own val split -- same sites and seed as
#    runs/gen_indist (job 63985646). Heme is the extreme case: 695 clashes before the fix.
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_fix_s5000/indist --length 100 --samples 1 \
    --site 1rfs_FES --site 4h8p_HEM \
    --model "stage2_fix_s5000=$CKPT"

echo "DONE $(date -Is)"
