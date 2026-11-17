#!/bin/bash
#SBATCH --job-name=pg_tmqm_export
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Full tmQM export for Stage 1: ~108k isolated transition-metal complexes as .xyz,
# sharded two deep, with stoichiometry-grouped train/val index JSONs.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/.pixi/envs/default/bin/python $PG/tmqm_export.py \
    --out-dir $PG/organometallic/tmqm_full \
    --max-atoms 160 --min-atoms 4 --val-frac 0.05
echo "=== resulting tree size ==="
du -sh $PG/organometallic/tmqm_full
find $PG/organometallic/tmqm_full/structures -maxdepth 1 -type d | wc -l
