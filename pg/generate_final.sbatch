#!/bin/bash
#SBATCH --job-name=pg_generate_final
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Re-run binder design on Stage 2's FINAL checkpoint (step 2750), after the full 11-point
# validation curve showed the mid-run degradation reversing: smoothLDDT 0.760 at step 1224
# -> 0.648 by 2449, and selection now recommends step 2694 rather than 734. The earlier
# generation run used step 2000, inside that bad patch, so its collapse may not be a
# property of the fine-tune at all.
#
# base is re-run deliberately as a control: seeding is per (ligand, draw), so if the
# pairing works its 4 structures must reproduce job 63971728 exactly.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2/stage2-step=002750.ckpt
test -s "$CKPT"
echo "final checkpoint: $CKPT"
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/generate_s2750 --length 100 --samples 2 \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "base=$AF/checkpoint/atomflow.pt" \
    --model "stage2_s2750=$CKPT"
