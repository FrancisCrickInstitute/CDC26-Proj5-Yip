#!/bin/bash
#SBATCH --job-name=pg_select_test
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Dry run of select_stage1_ckpt.py on the partial Stage 1 curve. Analysis only (the final
# export it compares against does not exist yet); also checks the Lightning .ckpt unpickles
# and has the expected fm.* keys. Writes nothing outside logs/ and selection_test/.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
$PY $PG/select_stage1_ckpt.py --run-dir $PG/runs/stage1_tmqm \
    --out-dir $PG/runs/stage1_tmqm/selection_test --atomflow-root "$AF" --no-convert
cd "$AF"
$PY -c "
import torch
lk = torch.load('$PG/runs/stage1_tmqm/last.ckpt', map_location='cpu', weights_only=False)
sd = lk['state_dict']
fm = [k for k in sd if k.startswith('fm.')]
print('state_dict keys', len(sd), 'fm.* keys', len(fm), 'example', fm[:2])
"
