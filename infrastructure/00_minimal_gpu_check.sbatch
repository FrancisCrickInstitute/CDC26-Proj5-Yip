#!/bin/bash
#SBATCH --job-name=rm_gpucheck
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Smallest possible job: confirm GPU submission rights, GPU visibility, and that the
# existing pg/ AtomFlow package imports inside ghimirp's pixi env. No science.
set -euo pipefail
P=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
echo "host=$(hostname) jobid=${SLURM_JOB_ID}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
export PYTHONPATH="$P:${PYTHONPATH:-}"
"$P/run.sh" python -c "
import torch
print('torch', torch.__version__, '| cuda_available', torch.cuda.is_available())
print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
import atomflow.features, atomflow.model, atomflow.flow, atomflow.geometry, atomflow.data
print('atomflow imports OK')
"
echo "MINIMAL_CHECK_COMPLETE"
