#!/bin/bash
#SBATCH --job-name=pg_tierA_smoke
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# CPU smoke test of the Tier A eval: 3 sites per split, one t, one draw, all three
# checkpoint FORMATS (raw upstream, exported .pt, Lightning .ckpt). Gates the GPU run.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore
$PY $PG/eval_tierA.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/tierA_eval_smoke --limit 3 --t-grid 0.5 --draws 1 \
    --model "base=$AF/checkpoint/atomflow.pt" \
    --model "stage1_sel=$PG/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt" \
    --model "stage2_s750=$PG/runs/stage2/stage2-step=000750.ckpt"
$PY - <<'PY'
import json,sys
p=json.load(open("/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/tierA_eval_smoke/provenance.json"))
f={k:len(v) for k,v in p["failures"].items()}
print("smoke failures:",f)
sys.exit(1 if sum(f.values()) else 0)
PY
