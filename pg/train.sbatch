#!/bin/bash
# Usage: sbatch pg/train.sbatch pg/configs/<config>.yaml [extra args...]
#SBATCH --job-name=pg_train
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=3-00:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
CONFIG="${1:?usage: sbatch train.sbatch <config.yaml> [args]}"
shift || true
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export PYTHONPATH="/nemo/project/proj-datachallenge/2026/proj5-yip/pg:${PYTHONPATH:-}"
/nemo/project/proj-datachallenge/2026/proj5-yip/pg/run.sh python -m atomflow.train --config "$CONFIG" "$@"
