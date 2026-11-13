#!/bin/bash
#SBATCH --job-name=pg_stage2_fix_smoke
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Gate the 12 h GPU job: 8 steps on CPU, verifying the new flags parse, the overridden weights
# are actually applied, and hint dropout does not break feature assembly.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full --tmqm-frac 0.2 \
    --init-ckpt  $PG/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt \
    --out-dir    $PG/runs/stage2_fix_smoke \
    --violation-weight 0.5 --hint-dropout 0.5 --smoke
