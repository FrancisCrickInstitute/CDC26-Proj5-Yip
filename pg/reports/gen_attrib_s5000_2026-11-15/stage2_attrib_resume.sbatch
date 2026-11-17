#!/bin/bash
#SBATCH --job-name=pg_stage2_attrib_resume
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Resume of pg_stage2_attrib (64041501), which hits its 12 h limit at ~step 2750 of 10000.
# Carries this run to ~step 5500, so it can be sampled at step 5000 -- the step stage2_fix was
# sampled at. Comparing the two arms at different steps would reintroduce the confound this
# whole run exists to remove.
#
# Identical arguments to stage2_attrib.sbatch plus --resume-ckpt: hint dropout stays 0.0, the
# one difference from the stage2_fix arm. Resumes from the highest-numbered stage2-step=*.ckpt
# rather than last.ckpt, in case last.ckpt was mid-write at the time-limit kill. Re-submit this
# same script to continue further; each run picks up the newest checkpoint.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
SEL=$PG/runs/stage1_tmqm/selection
OUT=$PG/runs/stage2_attrib
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
test -s $SEL/atomflow_stage1_selected.pt
RESUME=$(ls $OUT/stage2-step=*.ckpt | sort | tail -1)
test -s "$RESUME"
echo "resuming from $RESUME"
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  $SEL/atomflow_stage1_selected.pt \
    --resume-ckpt "$RESUME" \
    --out-dir    $OUT \
    --violation-weight 0.5 --hint-dropout 0.0 \
    --lr 1e-4 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
