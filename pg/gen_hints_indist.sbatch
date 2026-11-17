#!/bin/bash
#SBATCH --job-name=pg_gen_hints_indist
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Arm 2 of the hint test, on the WORST case measured: 4h8p_HEM (heme, tier C, in-distribution
# for Stage 2) gave 695 clashing atoms and all 100 residues inside 6 A with no hints, against 0
# clashes for base. Largest signal, so the clearest read on whether hints rescue it.
# 1rfs_FES is included because its site has 4 true contacts rather than 1, testing whether the
# number of hints matters.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
CKPT=$PG/runs/stage2/stage2-step=002750.ckpt
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_hints_indist --length 100 --samples 1 --coord-hints "34,67" \
    --site 4h8p_HEM \
    --model "base=$AF/checkpoint/atomflow.pt" --model "stage2_s2750=$CKPT"
$PY $PG/generate_structures.py --atomflow-root "$AF" \
    --index $PG/organometallic/stage2/stage2_val.json \
    --data-dir $PG/organometallic/stage2 \
    --out-dir $PG/runs/gen_hints_fes --length 100 --samples 1 --coord-hints "20,40,60,80" \
    --site 1rfs_FES \
    --model "stage2_s2750=$CKPT"
