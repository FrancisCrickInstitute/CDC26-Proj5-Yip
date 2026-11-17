#!/bin/bash
#SBATCH --job-name=pg_traj_onset
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# EXPERIMENT 3 -- when during sampling do the clashes appear? Geometry only, no model loaded.
# The t-sweep predicts they are present in the earliest (high-t) frames and never resolved.
set -uo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
PY=$PG/.pixi/envs/default/bin/python
ARGS=""
for f in $PG/runs/gen_stage1/pdb/*_traj.pdb $PG/runs/gen_noguide/pdb/*_traj.pdb $PG/runs/gen_indist/pdb/*_traj.pdb; do
    [ -s "$f" ] && ARGS="$ARGS --traj $f"
done
echo "trajectories found:$(echo $ARGS | grep -o ' --traj' | wc -l)"
test -n "$ARGS"
$PY $PG/traj_onset.py $ARGS --out-dir $PG/runs/traj_onset
cat $PG/runs/traj_onset/onset.md
