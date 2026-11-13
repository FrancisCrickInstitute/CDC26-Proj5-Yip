#!/bin/bash
#SBATCH --job-name=pg_gen_indist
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
# EXPERIMENT 1 -- is the collapse an extrapolation failure or general?
# Every generation so far used Tier A cofactors, which are out-of-distribution by construction
# (tiers B/C/D carry zero organyl M-C bonds). These two ligands are from Stage 2's OWN validation
# split -- 1rfs_FES (Fe-S cluster, tier D) and 4h8p_HEM (heme, tier C) -- i.e. in-distribution.
# If the chain still collapses here, the fine-tune broke sampling generally.
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_indist --length 100 --samples 1 --keep-traj \
    --site 1rfs_FES --site 4h8p_HEM \
    --model "base=$AF/checkpoint/atomflow.pt" --model "stage2_s2750=$CKPT"
