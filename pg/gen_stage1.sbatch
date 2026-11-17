#!/bin/bash
#SBATCH --job-name=pg_gen_stage1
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
# EXPERIMENT 4 -- where does the damage enter? Stage 1 trained 10,752 params (the new input
# columns only, freeze verified bit-identical); Stage 2 trained all 5.74 M. Also re-runs
# stage2_s2750 at DEFAULT guidance with the fixed trajectory writer, which supplies the frames
# experiment 3 needs (the earlier --keep-traj files were silently single-frame).
$PY $PG/generate_structures.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/gen_stage1 --length 100 --samples 1 --keep-traj \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "stage1_sel=$PG/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt" \
    --model "stage2_s2750=$CKPT"
