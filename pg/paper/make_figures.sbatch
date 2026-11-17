#!/bin/bash
#SBATCH --job-name=pg_figures
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# All six preprint figures, as PDF (for LaTeX) and PNG (for the web version).
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/.pixi/envs/default/bin/python -I $PG/paper/make_figures.py
ls -la $PG/paper/figures
