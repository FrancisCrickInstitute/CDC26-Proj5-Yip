#!/bin/bash
#SBATCH --job-name=rm_env
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Layer AtomFlow's pure-python deps on top of ghimirp's pixi env via a
# --system-site-packages venv, so torch/rdkit are reused (disk is 91% full).
# gradio/plotly are deliberately omitted: we drive AtomFlow headlessly.
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
P=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
AF="$WORK/CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow"
export PIP_CACHE_DIR="$WORK/.pip-cache"
export PYTHONNOUSERSITE=1

BASE_PY=$("$P/run.sh" python -c "import sys; print(sys.executable)" | tail -1)
echo "base python: $BASE_PY"
"$BASE_PY" -m venv --system-site-packages "$WORK/venv"
source "$WORK/venv/bin/activate"
python -m pip install --quiet --upgrade pip
echo "--- installing deps ---"
python -m pip install omegaconf dm-tree ml_collections pytorch_lightning biopython modelcif scipy

echo "--- confirm torch is still the pixi one (NOT a pip wheel) ---"
python -c "import torch; print('torch', torch.__version__, 'from', torch.__file__)"

echo "--- patch Biopython Atom.py for multi-letter elements (Cl, Zn, Fe, Mg...) ---"
SITE=$(python -c "import Bio.PDB, os; print(os.path.dirname(Bio.PDB.__file__))")
if [ ! -f "$SITE/Atom.py.orig" ]; then cp "$SITE/Atom.py" "$SITE/Atom.py.orig"; fi
cp "$AF/Atom.py" "$SITE/Atom.py"
echo "patched $SITE/Atom.py (original preserved as Atom.py.orig)"

echo "--- import check (the real test) ---"
cd "$AF"
PYTHONPATH="$AF/atomflow:${PYTHONPATH:-}" python -c "
import torch, omegaconf, tree, ml_collections, pytorch_lightning, Bio, rdkit, scipy
print('deps import OK')
import openfold; print('openfold:', openfold.__file__)
from gm import FlowMatching
from model.denoise import Denoise
print('AtomFlow core imports OK')
"
echo "ENV_SETUP_COMPLETE"
