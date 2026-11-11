#!/bin/bash
#SBATCH --job-name=rm_pipe
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Run the pipeline, or a subset of modules.
#   sbatch --export=ALL,CONFIG=configs/pipeline_default.yaml,RUN_ID=exp01,MODULES=m1+m4 \
#          run_pipeline.sbatch
#
# Separate modules with "+", not ",": sbatch --export uses commas as its own separator,
# so a comma-separated list is silently truncated to its first element.
#
# GPU generation is a separate job (11_generate.sbatch); this orchestrates the CPU modules.
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
INFRA="$WORK/CDC26-Proj5-Yip/infrastructure"
export PYTHONNOUSERSITE=1
source "$WORK/venv/bin/activate"
cd "$INFRA"
python -m pipeline.run \
  --config "${CONFIG:-configs/pipeline_default.yaml}" \
  --run-id "${RUN_ID:?RUN_ID required}" \
  --modules "$(echo "${MODULES:-m1+m2+m3+m4}" | tr '+' ',')"
echo "PIPELINE_COMPLETE"
