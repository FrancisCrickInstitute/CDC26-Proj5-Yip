#!/usr/bin/env bash
# AtomFlow environment check + Biopython Atom.py patch.
# Run from the AtomFlow directory:  bash setup_check.sh
set -u
cd "$(dirname "$0")"

echo "=== 1. Python / torch / GPU ==="
python - <<'PY'
import sys
print("python  :", sys.version.split()[0])
try:
    import torch
    print("torch   :", torch.__version__)
    print("cuda ok :", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("device  :", torch.cuda.get_device_name(0))
        free, total = torch.cuda.mem_get_info()
        print("vram    : %.1f GB free / %.1f GB total" % (free/1e9, total/1e9))
    else:
        print("!! CUDA unavailable - AtomFlow requires a CUDA GPU (cuda:0)")
except Exception as e:
    print("!! torch import failed:", e)
PY

echo
echo "=== 2. Required packages ==="
python - <<'PY'
mods = ["gradio","omegaconf","Bio","scipy","tree","rdkit","plotly",
        "modelcif","ml_collections","pytorch_lightning","openfold","networkx"]
for m in mods:
    try:
        __import__(m); print(f"  ok      {m}")
    except Exception as e:
        print(f"  MISSING {m}  ({type(e).__name__})")
PY

echo
echo "=== 3. Repo files ==="
for f in app.py Atom.py atomflow_utils.py checkpoint/atomflow.pt example_smiles.txt; do
    [ -e "$f" ] && echo "  ok      $f" || echo "  MISSING $f"
done

echo
echo "=== 4. Patch Biopython Atom.py (multi-letter elements, e.g. Cl/Pt) ==="
BIO=$(python -c "import Bio.PDB, os; print(os.path.dirname(Bio.PDB.__file__))" 2>/dev/null)
if [ -z "${BIO:-}" ]; then
    echo "  !! cannot locate Biopython - skipped"
elif [ ! -f "Atom.py" ]; then
    echo "  !! Atom.py not found in this directory - skipped"
elif cmp -s "Atom.py" "$BIO/Atom.py"; then
    echo "  already patched: $BIO/Atom.py"
else
    [ -f "$BIO/Atom.py.bak" ] || cp "$BIO/Atom.py" "$BIO/Atom.py.bak"
    cp "Atom.py" "$BIO/Atom.py"
    echo "  patched: $BIO/Atom.py   (original kept as Atom.py.bak)"
fi

echo
echo "Done. If everything above is ok, run:  python app.py"
