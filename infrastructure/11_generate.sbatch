#!/bin/bash
#SBATCH --job-name=rm_gen
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# One AtomFlow design.
#   sbatch --export=ALL,NAME=OQO,LENGTH=100,SEED=2026,RUNDIR=minimal 11_generate.sbatch
# SMILES is looked up from AtomFlow/example_smiles.txt by NAME unless SMILES is set.
#
# CUDA headers: torch 2.14 reaches for triton on a fused kernel path during sampling and
# JIT-compiles cuda_utils.c, which needs the CUDA driver header cuda.h. Neither the pixi
# env nor triton 3.7.1's bundled include dir provides it, so we load the Lmod CUDA module
# purely for its headers and expose them via CPATH (gcc honours CPATH).
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
AF="$WORK/CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow"
INFRA="$WORK/CDC26-Proj5-Yip/infrastructure"
export PYTHONNOUSERSITE=1

module load CUDA/12.6.0
CUDA_INC="${CUDA_HOME:-${EBROOTCUDA:-}}/include"
if [ ! -f "$CUDA_INC/cuda.h" ]; then
  echo "cuda.h not found under $CUDA_INC -- aborting before the GPU work" >&2; exit 3
fi
export CPATH="$CUDA_INC:${CPATH:-}"
export TRITON_CACHE_DIR="$WORK/.triton-cache"   # keep JIT cache off the home quota
echo "cuda.h: $CUDA_INC/cuda.h"

source "$WORK/venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
: "${NAME:?NAME required}"
if [ -z "${SMILES:-}" ]; then
  SMILES=$(grep "^${NAME}," "$AF/example_smiles.txt" | head -1 | cut -d, -f3- | tr -d '\r\n')
  [ -n "$SMILES" ] || { echo "no SMILES for NAME=$NAME in example_smiles.txt" >&2; exit 2; }
fi
echo "NAME=$NAME LENGTH=${LENGTH:-100} SEED=${SEED:-2026}"
echo "SMILES=$SMILES"
cd "$AF"
python "$INFRA/10_atomflow_generate.py" \
  --name "$NAME" --smiles "$SMILES" \
  --length "${LENGTH:-100}" --seed "${SEED:-2026}" \
  --outdir "$WORK/outputs/${RUNDIR:?RUNDIR required}"
echo "GENERATE_COMPLETE"
