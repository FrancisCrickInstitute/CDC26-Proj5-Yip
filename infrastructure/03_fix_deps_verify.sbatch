#!/bin/bash
#SBATCH --job-name=rm_deps
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar/logs/%x_%j.out
# Install the remaining real dependency (plotly, imported by model/denoise.py:26) and
# verify the whole AtomFlow import chain resolves before spending a GPU slot.
set -euo pipefail
WORK=/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar
AF="$WORK/CDC26-Proj5-Yip/AtomFlow_ICLR2026/AtomFlow"
export PIP_CACHE_DIR="$WORK/.pip-cache"
export PYTHONNOUSERSITE=1
source "$WORK/venv/bin/activate"
python -m pip install plotly
echo "--- import chain check ---"
cd "$AF"
python -c "
import sys; sys.path.insert(0,'./atomflow/')
from model.denoise import Denoise;                      print('Denoise OK')
from gm import FlowMatching;                            print('FlowMatching OK')
from data.data_pipeline import AllAtomDataPipeline, make_complex_feature; print('data_pipeline OK')
from data.feature_pipeline import AllAtomFeaturePipeline; print('feature_pipeline OK')
from atomflow_utils import get_generation_pdb;          print('atomflow_utils OK')
import torch; print('torch', torch.__version__)
"
echo "IMPORT_CHAIN_OK"
