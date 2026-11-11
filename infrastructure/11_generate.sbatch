#!/bin/bash
#SBATCH --job-name=rm_gen
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# One AtomFlow design.
#   organic:  sbatch --export=ALL,NAME=OQO,LENGTH=100,SEED=2026,RUNDIR=run1 11_generate.sbatch
#   metal:    sbatch --export=ALL,NAME=HEM,LIGAND_FILE=/path/HEM.sdf,LENGTH=120,RUNDIR=run1 ...
# SMILES is looked up from AtomFlow/example_smiles.txt by NAME unless SMILES or LIGAND_FILE
# is given. Metals need LIGAND_FILE: SMILES cannot express dative or haptic metal bonds.
# CUDA headers come from the Lmod module purely so triton can JIT its helper during sampling.
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
AF="$WORK/CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow"
INFRA="$WORK/CDC26-Proj5-Yip/infrastructure"
export PYTHONNOUSERSITE=1
module load CUDA/12.6.0
CUDA_INC="${CUDA_HOME:-${EBROOTCUDA:-}}/include"
[ -f "$CUDA_INC/cuda.h" ] || { echo "cuda.h not under $CUDA_INC" >&2; exit 3; }
export CPATH="$CUDA_INC:${CPATH:-}"
export TRITON_CACHE_DIR="$WORK/.triton-cache"
source "$WORK/venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
: "${NAME:?NAME required}"
if [ -n "${LIGAND_FILE:-}" ]; then
  echo "LIGAND_FILE=$LIGAND_FILE"
  LIG_ARG=(--ligand-file "$LIGAND_FILE")
else
  if [ -z "${SMILES:-}" ]; then
    SMILES=$(grep "^${NAME}," "$AF/example_smiles.txt" | head -1 | cut -d, -f3- | tr -d '\r\n')
    [ -n "$SMILES" ] || { echo "no SMILES for NAME=$NAME" >&2; exit 2; }
  fi
  echo "SMILES=$SMILES"
  LIG_ARG=(--smiles "$SMILES")
fi
echo "NAME=$NAME LENGTH=${LENGTH:-100} SEED=${SEED:-2026}"
cd "$AF"
python "$INFRA/10_atomflow_generate.py" \
  --name "$NAME" "${LIG_ARG[@]}" \
  --length "${LENGTH:-100}" --seed "${SEED:-2026}" \
  --outdir "$WORK/outputs/${RUNDIR:?RUNDIR required}"
echo "GENERATE_COMPLETE"
