#!/bin/bash
#SBATCH --job-name=pg_gen_noguide
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2/stage2-step=002750.ckpt
# EXPERIMENT 2 -- weights or sampler? fm.sample applies a pull toward open metal coordination
# vectors at coord_guidance_scale=0.20 on EVERY one of the 100 steps, independently of the
# trained weights. Setting it to 0 leaves the weights untouched: if the collapse disappears the
# fix is a sampler flag, not retraining.
$PY $PG/generate_structures.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_noguide --length 100 --samples 1 --keep-traj \
    --coord-guidance-scale 0.0 \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "stage2_s2750=$CKPT"
