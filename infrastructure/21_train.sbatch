#!/bin/bash
#SBATCH --job-name=rm_train
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Train AtomFlow. The release has no training loop; see pipeline/training.py for what this
# had to supply and for the two hazards it works around.
#   smoke:    sbatch --export=ALL,ITEMS=/path/items.json,RUNDIR=smoke,STEPS=200,OVERFIT=2 21_train.sbatch
#   weighted: sbatch --export=ALL,ITEMS=/path/train_index.json,RUNDIR=run,STEPS=2000,OVERFIT=0,SAMPLING=weighted 21_train.sbatch
# OVERFIT=0 uses the whole index; SAMPLING=auto then means weighted (1/cluster_size), which
# is what a real run wants -- uniform cycling would spend most steps inside the largest
# sequence family. The index must declare split=train or the trainer refuses it.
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
# AtomFlow's top-level module names (gm, model, data, entity) are the subdirectories of
# $AF/atomflow, not of $AF, so that directory has to be importable explicitly.
export PYTHONPATH="$AF/atomflow:$INFRA:${PYTHONPATH:-}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
: "${ITEMS:?ITEMS required}"
: "${RUNDIR:?RUNDIR required}"
EXTRA=()
if [ "${METAL:-1}" = "1" ]; then
  EXTRA+=(--metal-features)
  CHECKPOINT="${CHECKPOINT:-$WORK/checkpoints/atomflow_metal_zeroinit.pt}"
fi
if [ -n "${CHECKPOINT:-}" ]; then EXTRA+=(--checkpoint "$CHECKPOINT"); fi
# Evaluation-only passes (LR=0) legitimately read a val/test index; the trainer refuses
# those by default, so the override has to be asked for explicitly, never defaulted on.
if [ "${ALLOW_NONTRAIN:-0}" = "1" ]; then EXTRA+=(--allow-nontrain-index); fi
echo "ITEMS=$ITEMS STEPS=${STEPS:-200} OVERFIT=${OVERFIT:-2} LR=${LR:-1e-4} METAL=${METAL:-1}"
cd "$AF"
python "$INFRA/20_train_atomflow.py" \
  --items "$ITEMS" --outdir "$WORK/runs/${RUNDIR}" --infra-dir "$INFRA" \
  --steps "${STEPS:-200}" --overfit "${OVERFIT:-2}" --lr "${LR:-1e-4}" \
  --ligand-mode "${LIGAND_MODE:-diffuse}" \
  --w-mse "${W_MSE:-1.0}" --w-ligand "${W_LIGAND:-1.0}" --clip "${CLIP:-1.0}" \
  --w-coord "${W_COORD:-0.0}" --w-violation "${W_VIOLATION:-0.0}" \
  --sampling "${SAMPLING:-auto}" --featurise "${FEATURISE:-auto}" \
  --cache-items "${CACHE_ITEMS:-256}" \
  "${EXTRA[@]+"${EXTRA[@]}"}"
echo "TRAIN_SBATCH_COMPLETE"



