#!/bin/bash
#SBATCH --job-name=pg_env_install
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out

set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
cd "$PG"
export PIXI_CACHE_DIR="$PG/.pixi-cache"   # keep the download cache off the home quota
export CONDA_OVERRIDE_CUDA=12.0           # this is a CPU node; the GPU nodes have CUDA 12
"$PG/bin/pixi" install --manifest-path "$PG/pixi.toml"
echo "--- torch check ---"
"$PG/bin/pixi" run --manifest-path "$PG/pixi.toml" python -c "import torch, rdkit, gemmi; print('torch', torch.__version__, 'cuda build', torch.version.cuda)"
echo "env install OK"
