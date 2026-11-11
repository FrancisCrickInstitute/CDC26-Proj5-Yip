#!/bin/bash
# Thin wrapper: run anything inside the pg env from the project root.
#   pg/run.sh python pg/test_pipeline.py
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
export PIXI_CACHE_DIR="$PG/.pixi-cache"
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.0}"
cd /nemo/project/proj-datachallenge/2026/proj5-yip
exec "$PG/bin/pixi" run --manifest-path "$PG/pixi.toml" "$@"
