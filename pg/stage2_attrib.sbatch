#!/bin/bash
#SBATCH --job-name=pg_stage2_attrib
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# ATTRIBUTION RUN. stage2_fix moved two things at once -- violation weight 0.05 -> 0.5 and
# hint dropout 0 -> 0.5 -- and it worked: sampled at step 5000 it gives 0-12 clashes against
# the original fine-tune's 58-695 (reports/gen_fix_s5000_2026-11-14/). This run repeats it
# with the REWEIGHTING ONLY, hint dropout back to its default 0.0, so the two can be separated.
#
# Prediction, from the evidence that already exists: the reweighting is doing the work. The hint
# test (reports/hint_test_2026-11-13/) found that supplying hints at generation recovered only
# 2.5-5x on three cofactors and NOTHING on heme, and that guidance-off and hints-on landed in
# nearly the same place -- one shared pressure, not two causes. If this run also generates
# cleanly, drop hint dropout from the recipe. If it collapses, the dropout was load-bearing
# after all and the hint-mismatch story is back.
#
# Everything else is byte-identical to stage2_fix.sbatch: same Stage 1 init, lr 1e-4, accum 8,
# 7 workers, 20% tmQM co-mix, ckpt every 250, 10000 max steps, 12 h, coord_weight left at 1.5.
#
# COMPARE AT THE SAME STEP. stage2_fix was sampled at step 5000, which took its first 12 h slot
# plus most of a second. A single slot of this run reaches only ~2750, so expect to resume it
# once (the pattern in stage2_fix_resume.sbatch: highest stage2-step=*.ckpt, not last.ckpt)
# before generating. Judging this run at 2750 against that one at 5000 would confound the
# comparison all over again.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF=$PG/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow
PY=$PG/atomflow-ref/.pixi/envs/default/bin/python
SEL=$PG/runs/stage1_tmqm/selection
export PYTHONWARNINGS=ignore
nvidia-smi --query-gpu=name --format=csv,noheader
test -s $SEL/atomflow_stage1_selected.pt
$PY $PG/train_stage2.py \
    --atomflow-root "$AF" \
    --stage2-dir $PG/organometallic/stage2 \
    --tmqm-dir   $PG/organometallic/tmqm_full \
    --tmqm-frac  0.2 \
    --init-ckpt  $SEL/atomflow_stage1_selected.pt \
    --out-dir    $PG/runs/stage2_attrib \
    --violation-weight 0.5 --hint-dropout 0.0 \
    --lr 1e-4 --accum 8 --num-workers 7 \
    --ckpt-every 250 --max-steps 10000
