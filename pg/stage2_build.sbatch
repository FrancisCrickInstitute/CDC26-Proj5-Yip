#!/bin/bash
#SBATCH --job-name=pg_stage2_build
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Build the full Stage 2 dataset: metal-generic fine-tuning on tiers B/C/D.
#
# Tier A is excluded by construction -- it is the organometallic test set, and `split`
# (never split_no_exclusion) already drops everything homologous to it. The builder
# asserts no Tier A record reaches either split and reports train/val cluster overlap.
#
# Every protein is converted .cif.gz -> .pdb because AtomFlow's process_pdb does a
# plain-text open(). Verified metal-safe beforehand: 0 of 300 sampled protein files
# contain any metal atom, and the ligand .sdf that carries them is copied unchanged.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/.pixi/envs/default/bin/python $PG/stage2_build_index.py \
    --out-dir $PG/organometallic/stage2 \
    --tiers B,C,D --max-tokens 512
echo "=== resulting size ==="
du -sh $PG/organometallic/stage2
cat $PG/organometallic/stage2/stage2_summary.json
