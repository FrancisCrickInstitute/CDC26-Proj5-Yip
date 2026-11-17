#!/bin/bash
#SBATCH --job-name=pg_tierA_build
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Build the Tier A zero-shot evaluation set (test + val) with the SAME filters and
# cif->pdb conversion as Stage 2 (stage2_build_index.cif_gz_to_pdb, chain-id fix included).
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
$PG/.pixi/envs/default/bin/python $PG/tierA_build_index.py --out-dir $PG/organometallic/tierA
du -sh $PG/organometallic/tierA
cat $PG/organometallic/tierA/tierA_summary.json
