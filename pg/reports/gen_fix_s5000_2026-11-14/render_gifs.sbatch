#!/bin/bash
#SBATCH --job-name=pg_render_gifs
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Rotating GIFs of the generated complexes for the review page: 4 sites x 3 models.
# Camera, centre and scale are shared across a site's three models so the columns compare.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
PY=$PG/.pixi/envs/default/bin/python
R=$PG/reports/gen_fix_s5000_2026-11-14
# ONE pass over all source dirs: a site's three models must be loaded together, or the
# shared camera box is computed from a subset and the columns stop being comparable.
$PY $R/render_gifs.py $R/gif \
    $PG/runs/generate_s2750/pdb \
    $PG/runs/gen_indist/pdb \
    $R/pdb
ls -la $R/gif
du -sh $R/gif
