#!/bin/bash
#SBATCH --job-name=pg_smoke
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export PYTHONPATH="/nemo/project/proj-datachallenge/2026/proj5-yip/pg:${PYTHONPATH:-}"
/nemo/project/proj-datachallenge/2026/proj5-yip/pg/run.sh python -m atomflow.train --config /nemo/project/proj-datachallenge/2026/proj5-yip/pg/configs/smoke.yaml --smoke
