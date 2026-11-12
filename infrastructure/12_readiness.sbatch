#!/bin/bash
#SBATCH --job-name=rm_ready
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Data readiness + cleaning audit (module m0). CPU only, reads data/ read-only.
#   sbatch --export=ALL,RUN_ID=ready_min,MIRROR_LIMIT=200,PDB_SAMPLE=5 12_readiness.sbatch
#   sbatch --export=ALL,RUN_ID=ready_full 12_readiness.sbatch
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
INFRA="$WORK/CDC26-Proj5-Yip/infrastructure"
DATA=/nemo/project/proj-datachallenge/2026/proj5-yip/data
export PYTHONNOUSERSITE=1
source "$WORK/venv/bin/activate"
cd "$INFRA"
OUT="$WORK/runs/${RUN_ID:-readiness}"
mkdir -p "$OUT"
python -m pipeline.m0_readiness \
  --data-root "$DATA" --out-dir "$OUT" \
  --split-col "${SPLIT_COL:-split}" --split "${SPLIT:-train}" \
  --tiers "${TIERS:-B,C,D}" --pdb-sample "${PDB_SAMPLE:-25}" \
  ${MIRROR_LIMIT:+--mirror-check-limit $MIRROR_LIMIT}
echo READINESS_JOB_COMPLETE
