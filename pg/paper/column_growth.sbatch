#!/bin/bash
#SBATCH --job-name=pg_col_growth
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Recover the Stage 1 weight-surgery evidence for the preprint: ||new input columns|| against
# optimizer step, and the drift of the frozen old columns (which must be exactly 0).
# Runs over the budgeted run's 40 checkpoints and the earlier exploratory run's 7.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
for run in stage1_tmqm stage1_tmqm_quick; do
    echo "######## $run"
    $PY $PG/stage1_column_growth.py $PG/runs/$run
done
echo "COLUMN GROWTH DONE"
