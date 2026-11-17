#!/bin/bash
#SBATCH --job-name=pg_refenv
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
REF="$PG/atomflow-ref"
export PIXI_CACHE_DIR="$PG/.pixi-cache"
export CONDA_OVERRIDE_CUDA=12.0
"$PG/bin/pixi" install --manifest-path "$REF/pixi.toml"
echo "--- versions ---"
"$PG/bin/pixi" run --manifest-path "$REF/pixi.toml" python -c "import torch, Bio, rdkit, omegaconf, ml_collections, tree, scipy; print('torch', torch.__version__, torch.version.cuda); import Bio; print('biopython', Bio.__version__)"
# gradio and modelcif are not needed for headless inference; install only if missing deps bite.
echo "ref env install OK"
