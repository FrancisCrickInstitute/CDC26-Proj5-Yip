#!/bin/bash
#SBATCH --job-name=pg_generate
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Design a 100-residue binder around Tier A organometallic cofactors, untuned baseline vs
# the Stage 2 fine-tune, paired on identical noise. 2 sites x 2 samples x 2 models.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
S2=$(ls $PG/runs/stage2/stage2-step=*.ckpt | sort | tail -1)
echo "Stage 2 checkpoint: $S2"
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/generate --length 100 --samples 2 --keep-traj \
    --site 1t3p_RU7 --site 1czs_PHG \
    --model "base=$AF/checkpoint/atomflow.pt" \
    --model "stage2=$S2"
