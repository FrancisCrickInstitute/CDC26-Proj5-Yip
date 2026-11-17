#!/bin/bash
#SBATCH --job-name=pg_gen_smoke
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# One structure, untuned baseline, smallest Tier A site: validates the whole sampling path
# (load_data -> fm.sample -> get_generation_pdb -> evaluate_generated_complex) before
# spending hours on the real comparison. CPU because the GPU queue is backed up and the
# Tier A denoising eval (63969021) is already waiting on a GPU.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore MPLBACKEND=Agg
$PY $PG/generate_structures.py \
    --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/generate_smoke --length 100 --samples 1 \
    --site 1t3p_RU7 \
    --model "base=$AF/checkpoint/atomflow.pt"
