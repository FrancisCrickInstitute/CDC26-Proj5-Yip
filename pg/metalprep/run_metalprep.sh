#!/bin/bash
# preserve_pdb_metals.py -> convert_to_mol2.py over every .pdb in a directory.
#
# The order matters: preserve_pdb_metals.py repairs metal column alignment,
# element/charge columns and regenerates missing CONECT records, so the
# coordination bonds exist by the time convert_to_mol2.py perceives bonds.
# Converting a raw PDB straight to mol2 discards exactly the information the
# first script is there to protect.
#
#   ./run_metalprep.sh <input_dir> [output_dir]
#
# Outputs <name>_metals.pdb and <name>.mol2; originals are never modified.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IN="${1:?usage: run_metalprep.sh <input_dir> [output_dir]}"
OUT="${2:-$IN/processed}"
PY="${PYTHON:-python3}"
mkdir -p "$OUT"
rc=0
shopt -s nullglob
for pdb in "$IN"/*.pdb; do
    name=$(basename "$pdb" .pdb)
    echo "=============== $name ==============="
    echo "--- step 1: preserve_pdb_metals.py ---"
    if "$PY" "$HERE/preserve_pdb_metals.py" "$pdb" -o "$OUT/${name}_metals.pdb"; then
        src="$OUT/${name}_metals.pdb"
    else
        echo "[FAILED] step 1 on $name - using the original for step 2"
        rc=1; src="$pdb"
    fi
    echo "--- step 2: convert_to_mol2.py ---"
    "$PY" "$HERE/convert_to_mol2.py" "$src" -o "$OUT/${name}.mol2" || { echo "[FAILED] step 2 on $name"; rc=1; }
done
echo "=============== summary ==============="
ls -l "$OUT" | tail -n +2
exit $rc
