#!/bin/bash
#SBATCH --job-name=pg_diag_bonds
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/.pixi/envs/default/bin/python $PG/diag_bond_perception.py \
    --source finetune --per-group 400 --cutoff 2.8 \
    --out $PG/runs/diag_bonds_finetune.json
echo "=================== pdbbind control ==================="
$PG/.pixi/envs/default/bin/python $PG/diag_bond_perception.py \
    --source pdbbind --per-group 400 --cutoff 2.8 \
    --out $PG/runs/diag_bonds_pdbbind.json
