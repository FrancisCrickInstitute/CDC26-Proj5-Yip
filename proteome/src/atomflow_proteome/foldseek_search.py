"""Drive ``foldseek easy-search`` and parse its tabular output.

ATOMFLOW backbones carry no sequence, so searches run in TM-align mode
(``--alignment-type 1``), which scores on geometry alone.  Foldseek's default
3Di+AA mode would mix in an amino-acid substitution score computed from the
poly-alanine placeholder sequence, which is uninformative for a design.  The
k-mer prefilter still uses the 3Di structural alphabet, itself derived from
backbone geometry; ``--exhaustive-search 1`` skips the prefilter entirely at a
large cost in runtime when maximum recall matters.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pandas as pd

#: Output columns requested from Foldseek, in order.
FOLDSEEK_COLUMNS = (
    "query",
    "target",
    "qtmscore",
    "ttmscore",
    "alntmscore",
    "lddt",
    "rmsd",
    "alnlen",
    "qlen",
    "tlen",
    "qcov",
    "tcov",
    "fident",
    "evalue",
    "prob",
    "bits",
)

_FLOAT_COLUMNS = (
    "qtmscore",
    "ttmscore",
    "alntmscore",
    "lddt",
    "rmsd",
    "qcov",
    "tcov",
    "fident",
    "evalue",
    "prob",
    "bits",
)
_INT_COLUMNS = ("alnlen", "qlen", "tlen")


def foldseek_available(foldseek: str = "foldseek") -> bool:
    return shutil.which(foldseek) is not None


def foldseek_version(foldseek: str = "foldseek") -> str | None:
    if not foldseek_available(foldseek):
        return None
    out = subprocess.run(
        [foldseek, "version"], capture_output=True, text=True, check=False
    )
    return out.stdout.strip() or None


def search(
    query: str | Path,
    db: str | Path,
    out_m8: str | Path,
    tmp_dir: str | Path,
    alignment_type: int = 1,
    exhaustive: bool = False,
    max_seqs: int = 2000,
    evalue: float = 10.0,
    threads: int | None = None,
    foldseek: str = "foldseek",
    extra_args: list[str] | None = None,
) -> Path:
    """Search ``query`` (a PDB file or a directory of them) against ``db``.

    Returns the path to the tab-separated hit table.
    """
    if not foldseek_available(foldseek):
        raise RuntimeError(
            "foldseek not found on PATH -- install it (conda install -c bioconda "
            "foldseek) or load the cluster module before ranking"
        )
    out_m8 = Path(out_m8)
    out_m8.parent.mkdir(parents=True, exist_ok=True)
    Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    cmd = [
        foldseek,
        "easy-search",
        str(query),
        str(db),
        str(out_m8),
        str(tmp_dir),
        "--alignment-type",
        str(alignment_type),
        "--format-output",
        ",".join(FOLDSEEK_COLUMNS),
        "--max-seqs",
        str(max_seqs),
        "-e",
        str(evalue),
    ]
    if exhaustive:
        cmd += ["--exhaustive-search", "1"]
    if threads:
        cmd += ["--threads", str(threads)]
    cmd += list(extra_args or [])
    subprocess.run(cmd, check=True)
    return out_m8


def read_m8(path: str | Path) -> pd.DataFrame:
    """Read a Foldseek table written with :data:`FOLDSEEK_COLUMNS`."""
    path = Path(path)
    if path.stat().st_size == 0:
        return pd.DataFrame(columns=list(FOLDSEEK_COLUMNS))
    frame = pd.read_csv(path, sep="\t", names=list(FOLDSEEK_COLUMNS), dtype=str)
    for column in _FLOAT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in _INT_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    return frame
