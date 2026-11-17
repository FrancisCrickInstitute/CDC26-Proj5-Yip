#!/bin/bash
#SBATCH --job-name=pg_paper
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Compile the preprint. texlive is one of the two modules NEMO expects to be loaded
# (the other being Nextflow/Singularity); there is no system pdflatex.
#
# The texlive tree lives on /camp, so every .sty read is an NFS round-trip and the FIRST
# pass is slow (~10 min); later passes hit the node's page cache and are much faster.
# Hence the 2-hour limit for what is nominally a 30-second job. TEXMFVAR is pointed at
# node-local scratch so font and format caches are not written over the network either.
set -euo pipefail
module purge
module load texlive/20230313-GCC-11.3.0
export TEXMFVAR="${TMPDIR:-/tmp}/texmf-var-$SLURM_JOB_ID"
export TEXMFCACHE="$TEXMFVAR"
mkdir -p "$TEXMFVAR"
cd /nemo/project/proj-datachallenge/2026/proj5-yip/pg/paper
# Three passes: natbib needs bibtex between the first and second.
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.log 2>&1 || { tail -40 pass1.log; exit 1; }
bibtex main > bibtex.log 2>&1 || { tail -40 bibtex.log; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass2.log 2>&1 || { tail -40 pass2.log; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass3.log 2>&1 || { tail -40 pass3.log; exit 1; }
echo "=== undefined references / citations ==="
grep -iE "undefined (citation|reference)|multiply defined" pass3.log || echo "none"
echo "=== overfull boxes over 20pt ==="
grep -E "Overfull \\\\hbox \([0-9]{2,}" pass3.log | head -10 || echo "none"
echo "=== pages ==="
pdfinfo main.pdf 2>/dev/null | grep -i pages || true
ls -la main.pdf
echo "BUILD OK"
