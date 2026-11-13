#!/bin/bash
#SBATCH --job-name=pg_stage2_analysis
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Post-run analysis of BOTH stages: validation curves, trends, plots, summaries.
# Submitted with --dependency=afterany:<Stage 2 job> so it runs whether Stage 2 finished,
# hit its time limit (step checkpoints + metrics still exist) or failed.
# Usage: sbatch --dependency=afterany:<S2> --export=ALL,S1JOB=<id>,S2JOB=<id> stage2_analysis.sbatch
set -uo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
PY=$PG/.pixi/envs/default/bin/python
export MPLBACKEND=Agg
sacct -j "${S1JOB},${S2JOB}" -X -o JobID,JobName%20,State,Elapsed,ExitCode
$PY $PG/analyse_runs.py \
    --run "Stage 1 (tmQM warm-up)=$PG/runs/stage1_tmqm=$PG/logs/pg_stage1_tmqm_${S1JOB}.out" \
    --run "Stage 2 (B/C/D + 20% tmQM)=$PG/runs/stage2=$PG/logs/pg_stage2_${S2JOB}.out"
echo "=== outputs ==="
ls -l $PG/runs/stage1_tmqm/analysis $PG/runs/stage2/analysis
