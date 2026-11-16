#!/bin/bash
#SBATCH --job-name=pg_render_gifs5
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Rotating GIFs for the review page: 4 sites x 5 models (base, original fine-tune,
# reweighting-only, reweighting+dropout at step 5000, and the same arm at step 10000).
# Camera, centre and scale are shared across a site's five models so the columns compare.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
PY=$PG/.pixi/envs/default/bin/python
R=$PG/reports/gen_fix_s10000_2026-11-16
# ONE pass over all source dirs: a site's five models must be loaded together, or the shared
# camera box is computed from a subset and the columns stop being comparable. The script
# REFUSES a site rather than render it from a partial set.
$PY $R/render_gifs5.py $R/gif \
    $PG/runs/generate_s2750/pdb \
    $PG/runs/gen_indist/pdb \
    $PG/reports/gen_fix_s5000_2026-11-14/pdb \
    $PG/runs/gen_attrib_s5000/tierA/pdb \
    $PG/runs/gen_attrib_s5000/indist/pdb \
    $PG/runs/gen_fix_s10000/tierA/pdb \
    $PG/runs/gen_fix_s10000/indist/pdb
ls -la $R/gif
du -sh $R/gif
