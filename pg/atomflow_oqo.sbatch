#!/bin/bash
#SBATCH --job-name=pg_af_oqo
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
REF="$PG/atomflow-ref"
nvidia-smi --query-gpu=name --format=csv,noheader
export ATOMFLOW_DIR=/camp/home/ghimirp/cdc26-proj5/AtomFlow_ICLR2026/AtomFlow
"$REF/ref_run.sh" python "$REF/run_atomflow.py" \
    --smiles-name "${1:-OQO}" --length "${2:-120}" \
    --out "$REF/out/${1:-OQO}.pdb"
