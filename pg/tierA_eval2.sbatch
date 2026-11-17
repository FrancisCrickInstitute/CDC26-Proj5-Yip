#!/bin/bash
#SBATCH --job-name=pg_tierA_eval2
#SBATCH --partition=ga100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Tier A zero-shot denoising evaluation, re-queued behind the corrected Stage 2 run so it can
# include that checkpoint. Replaces cancelled job 63969021 (which was ahead of stage2_fix in the
# queue and would have evaluated only the broken checkpoints).
#
# UNCHANGED from the pre-registered spec in commit b359f53: population split=test, primary
# metrics `loss` and `coord_restraint`, "better" = 95% cluster-bootstrap CI of the paired delta
# entirely below 0, t grid 0.1-0.9, 2 draws, seed 2026. Adding a model does not touch that spec:
# each model is compared against the baseline independently.
#
# Secondary analyses S1-S7 (commit 19f2ee8) are declared secondary and carry the reading that
# matters most here -- the t-sweep showed `loss` and `coord_restraint` cannot express a steric
# failure this model family is known to have.
#
# NOTE the paired-sites rule: a site is kept only if EVERY model scored it, so adding a fifth
# model can only shrink the common set. Expected to be harmless (0 failures across 122 sites in
# the smoke and in every generation run so far), but it is why the model list is not open-ended.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader

# freeze which files the labels refer to; last.ckpt is overwritten by any resume
ORIG=$(ls $PG/runs/stage2/stage2-step=*.ckpt | sort | tail -1)
echo "original Stage 2 final: $ORIG"
MODELS=(--model "base=$AF/checkpoint/atomflow.pt"
        --model "stage1_sel=$PG/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt"
        --model "stage2_s750=$PG/runs/stage2/stage2-step=000750.ckpt"
        --model "stage2_orig=$ORIG")

# The corrected run is a dependency with afterany, so it may have failed or timed out early.
# Include its checkpoint only if one was actually written.
FIX=$(ls $PG/runs/stage2_fix/stage2-step=*.ckpt 2>/dev/null | sort | tail -1 || true)
if [ -n "${FIX:-}" ] && [ -s "$FIX" ]; then
    echo "corrected Stage 2: $FIX"
    MODELS+=(--model "stage2_fix=$FIX")
else
    echo "WARNING: no stage2_fix checkpoint found -- evaluating the original four models only."
fi

$PY $PG/eval_tierA.py --atomflow-root "$AF" --tierA-dir $PG/organometallic/tierA \
    --out-dir $PG/runs/tierA_eval --t-grid 0.1,0.3,0.5,0.7,0.9 --draws 2 \
    "${MODELS[@]}"
