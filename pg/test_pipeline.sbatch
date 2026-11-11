#!/bin/bash
#SBATCH --job-name=pg_test
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
/nemo/project/proj-datachallenge/2026/proj5-yip/pg/run.sh python /nemo/project/proj-datachallenge/2026/proj5-yip/pg/test_pipeline.py
