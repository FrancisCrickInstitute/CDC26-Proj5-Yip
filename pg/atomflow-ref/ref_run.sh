#!/bin/bash
# Run anything inside the AtomFlow reference env.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
export PIXI_CACHE_DIR="$PG/.pixi-cache"
export CONDA_OVERRIDE_CUDA="${CONDA_OVERRIDE_CUDA:-12.0}"
exec "$PG/bin/pixi" run --manifest-path "$PG/atomflow-ref/pixi.toml" "$@"
