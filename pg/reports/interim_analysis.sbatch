#!/bin/bash
#SBATCH --job-name=pg_interim_analysis
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/reports/%x_%j.out
set -uo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
export MPLBACKEND=Agg
$PG/.pixi/envs/default/bin/python $PG/analyse_runs.py \
    --run "Stage 1 (tmQM warm-up)=$PG/runs/stage1_tmqm=$PG/logs/pg_stage1_tmqm_63913767.out" \
    --run "Stage 2 (B/C/D + 20% tmQM)=$PG/runs/stage2=$PG/logs/pg_stage2_63953938.out"
cat $PG/runs/stage2/analysis/val_metrics.csv
