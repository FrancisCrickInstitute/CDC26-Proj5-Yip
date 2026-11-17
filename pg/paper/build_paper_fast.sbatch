#!/bin/bash
#SBATCH --job-name=pg_paper_fast
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=/nemo/project/proj-datachallenge/2026/proj5-yip/pg/logs/%x_%j.out
# Final compile, two pdflatex passes instead of three.
#
# A full three-pass build takes ~60-80 min here because the texlive tree is on /camp and every
# .sty read is an NFS round-trip, repeated per pass. This run reuses the main.aux left by the
# previous build, so cross-references already resolve on the first pass; bibtex then regenerates
# main.bbl and the second pass incorporates it. Do NOT use this for a first build of a changed
# document structure -- it assumes a warm, structurally-similar .aux.
set -euo pipefail
PG=/nemo/project/proj-datachallenge/2026/proj5-yip/pg
module purge
module load texlive/20230313-GCC-11.3.0
export TEXMFVAR="${TMPDIR:-/tmp}/texmf-var-$SLURM_JOB_ID"
export TEXMFCACHE="$TEXMFVAR"
mkdir -p "$TEXMFVAR"
cd $PG/paper
test -s main.aux || { echo "no warm main.aux -- use build_paper.sbatch instead"; exit 1; }

pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass1.log 2>&1 || { tail -40 pass1.log; exit 1; }
bibtex main > bibtex.log 2>&1 || { tail -40 bibtex.log; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error main.tex > pass2.log 2>&1 || { tail -40 pass2.log; exit 1; }

echo "=== bibtex warnings ==="
grep -iE "warning|error" bibtex.log || echo "none"
echo "=== undefined references / citations ==="
grep -iE "undefined (citation|reference)|multiply defined" pass2.log || echo "none"
echo "=== overfull boxes over 20pt ==="
grep -E "Overfull \\\\hbox \([0-9]{2,}" pass2.log | head -8 || echo "none"
echo "=== result ==="
grep -E "Output written" pass2.log || true
ls -la main.pdf
echo "BUILD OK"
