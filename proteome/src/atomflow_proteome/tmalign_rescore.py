"""Exact TM-align rescoring of top Foldseek hits (optional).

Foldseek's TM-align mode reports the TM-score of its own alignment, which is
seeded by the 3Di prefilter.  Rescoring the shortlist with a full TM-align run
over the complete chains costs about a second per pair and gives the number a
reader expects when a design is reported as "TM-score 0.6 to protein X".
"""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from atomflow_proteome.design_io import Design


def tmtools_available() -> bool:
    try:
        import tmtools  # noqa: F401
    except ImportError:
        return False
    return True


def read_ca(path: str | Path) -> tuple[np.ndarray, str]:
    """C-alpha coordinates and one-letter sequence of the first chain in a PDB."""
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    three_to_one = {
        "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
        "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
        "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
        "TYR": "Y", "VAL": "V",
    }
    coords: list[list[float]] = []
    sequence: list[str] = []
    chain = None
    with opener(path, "rt") as handle:
        for line in handle:
            if line[:6] == "ENDMDL":
                break
            if line[:6] != "ATOM  " or line[12:16].strip() != "CA":
                continue
            if chain is None:
                chain = line[21]
            elif line[21] != chain:
                continue
            coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            sequence.append(three_to_one.get(line[17:20].strip().upper(), "X"))
    if not coords:
        raise ValueError(f"no CA atoms in {path}")
    return np.asarray(coords), "".join(sequence)


def resolve_target_path(structure_dir: str | Path, target: str) -> Path | None:
    """Map a Foldseek target name back to its structure file.

    Foldseek names targets after the source file, sometimes with a ``_<chain>``
    suffix added by ``--chain-name-mode``; AlphaFold models are single-chain.
    """
    structure_dir = Path(structure_dir)
    stem = target
    candidates = []
    while True:
        candidates += [
            structure_dir / stem,
            structure_dir / f"{stem}.pdb.gz",
            structure_dir / f"{stem}.pdb",
            structure_dir / f"{stem}.cif.gz",
        ]
        if "_" not in stem:
            break
        stem = stem.rsplit("_", 1)[0]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def rescore(
    design: Design,
    targets: pd.DataFrame,
    structure_dir: str | Path,
    target_column: str = "target",
) -> pd.DataFrame:
    """Add exact TM-align scores to a shortlist of hits.

    Adds ``tmalign_qnorm`` (normalised by the design length), ``tmalign_tnorm``
    (by the proteome protein) and ``tmalign_rmsd``.  Rows whose structure file
    cannot be located keep NaN.
    """
    from tmtools import tm_align

    query_ca = design.ca_coords
    finite = np.all(np.isfinite(query_ca), axis=1)
    query_ca = query_ca[finite]
    query_seq = "A" * int(finite.sum())

    qnorm, tnorm, rmsd = [], [], []
    for target in targets[target_column]:
        path = resolve_target_path(structure_dir, str(target))
        if path is None or path.name.endswith(".cif.gz"):
            qnorm.append(np.nan)
            tnorm.append(np.nan)
            rmsd.append(np.nan)
            continue
        target_ca, target_seq = read_ca(path)
        result = tm_align(query_ca, target_ca, query_seq, target_seq)
        qnorm.append(float(result.tm_norm_chain1))
        tnorm.append(float(result.tm_norm_chain2))
        rmsd.append(float(result.rmsd))
    out = targets.copy()
    out["tmalign_qnorm"] = qnorm
    out["tmalign_tnorm"] = tnorm
    out["tmalign_rmsd"] = rmsd
    return out
