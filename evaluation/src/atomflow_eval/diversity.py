"""Diversity and novelty (paper section 5.4).

*Diversity* is the structural divergence among binders designed for one ligand:
100 structures of 200 residues per ligand, pairwise TM-score, then the number of
clusters at a series of thresholds on the maximum within-cluster difference
(Figure 8A).  The paper uses MaxCluster; :func:`cluster_counts` reproduces the
reduction from any pairwise TM-score matrix, and :func:`maxcluster_matrix` drives
MaxCluster itself when it is installed.

*Novelty* is ``pdbTM``: the highest TM-score between a design and any structure
FoldSeek retrieves from the PDB (Figure 8B).
"""

from __future__ import annotations

import csv
import tempfile
from pathlib import Path

import numpy as np

from atomflow_eval import io
from atomflow_eval.align import tm_align
from atomflow_eval.external import require_binary, run


def pairwise_tm_matrix(structures, progress: bool = False) -> np.ndarray:
    """Symmetric ``(N, N)`` TM-score matrix over designs with unknown correspondence.

    ``structures`` may be paths or :class:`~atomflow_eval.io.Structure` objects.
    The diagonal is 1 and entry ``(i, j)`` is the larger of the two
    length-normalised TM-scores, matching what MaxCluster reports.
    """
    items = [s if isinstance(s, io.Structure) else io.load_structure(s) for s in structures]
    traces = [(s.ca_coords(), s.sequence()) for s in items]
    for index, (coords, sequence) in enumerate(traces):
        if coords.shape[0] != len(sequence):
            raise ValueError(f"structure {index}: {coords.shape[0]} CA atoms but "
                             f"{len(sequence)} residues in the sequence")
    n = len(traces)
    matrix = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            value = tm_align(traces[i][0], traces[i][1], traces[j][0], traces[j][1])["tm_score"]
            matrix[i, j] = matrix[j, i] = value
        if progress:
            print(f"pairwise TM-score: row {i + 1}/{n}", flush=True)
    return matrix


def cluster_counts(tm_matrix: np.ndarray, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7),
                   linkage_method: str = "complete") -> dict:
    """Number of clusters at each threshold on the maximum within-cluster difference.

    The distance between two designs is ``1 - TM-score``.  Complete linkage is the
    default because the paper's threshold is on the *maximum* difference within a
    cluster, which is exactly the complete-linkage criterion.

    Parameters
    ----------
    tm_matrix:
        Symmetric TM-score matrix with a unit diagonal.
    thresholds:
        Maximum within-cluster difference, i.e. ``1 - TM-score``.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    tm_matrix = np.asarray(tm_matrix, dtype=np.float64)
    n = tm_matrix.shape[0]
    if tm_matrix.ndim != 2 or tm_matrix.shape[0] != tm_matrix.shape[1]:
        raise ValueError(f"expected a square matrix, got {tm_matrix.shape}")
    if n < 2:
        return {float(t): n for t in thresholds}
    distance = 1.0 - 0.5 * (tm_matrix + tm_matrix.T)
    np.fill_diagonal(distance, 0.0)
    distance = np.clip(distance, 0.0, None)
    tree = linkage(squareform(distance, checks=False), method=linkage_method)
    return {float(t): int(len(np.unique(fcluster(tree, t=float(t), criterion="distance"))))
            for t in thresholds}


def diversity_curve(structures, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)) -> dict:
    """Convenience wrapper: pairwise TM-score then :func:`cluster_counts`."""
    return cluster_counts(pairwise_tm_matrix(structures), thresholds)


def maxcluster_matrix(pdb_paths, extra_args=()) -> np.ndarray:
    """Pairwise TM-score matrix from the MaxCluster binary.

    MaxCluster is what the paper used.  Its ``-TM`` all-versus-all mode writes
    pairs as ``PDB  i  j  TM=<score>``, which is parsed back into a matrix.
    """
    executable = require_binary("maxcluster")
    paths = [Path(p) for p in pdb_paths]
    with tempfile.TemporaryDirectory() as tmp:
        listing = Path(tmp) / "models.list"
        listing.write_text("\n".join(str(p) for p in paths) + "\n")
        stdout = run([executable, "-l", str(listing), "-TM", "-in", *extra_args]).stdout
    matrix = np.eye(len(paths), dtype=np.float64)
    for line in stdout.splitlines():
        if "TM=" not in line:
            continue
        parts = line.split()
        try:
            i = int(parts[1]) - 1
            j = int(parts[2]) - 1
            score = float(line.split("TM=")[1].split()[0])
        except (IndexError, ValueError):
            continue
        if 0 <= i < len(paths) and 0 <= j < len(paths):
            matrix[i, j] = matrix[j, i] = score
    return matrix


# --------------------------------------------------------------------------
# Novelty
# --------------------------------------------------------------------------

def foldseek_search(query_pdb, target_db, out_tsv=None, alignment_type: int = 1,
                    extra_args=()) -> Path:
    """FoldSeek search of one design against a structure database.

    ``alignment_type=1`` selects TM-align mode, which is what ``pdbTM`` requires.
    ``target_db`` is a FoldSeek database built over the PDB
    (``foldseek databases PDB pdb tmp``).
    """
    executable = require_binary("foldseek")
    out_tsv = Path(out_tsv) if out_tsv else Path(query_pdb).with_suffix(".foldseek.tsv")
    with tempfile.TemporaryDirectory() as tmp:
        run([executable, "easy-search", str(query_pdb), str(target_db), str(out_tsv), tmp,
             "--alignment-type", str(alignment_type),
             "--format-output", "query,target,alntmscore,qtmscore,ttmscore,evalue",
             *extra_args])
    return out_tsv


def max_pdbtm(foldseek_tsv, column: int = 2) -> float:
    """Highest TM-score in a FoldSeek result table - the ``pdbTM`` novelty metric.

    Returns ``0.0`` when the search returned no hits, which is the correct reading
    for a design with no structural neighbour in the PDB.
    """
    best = 0.0
    with open(foldseek_tsv, newline="") as handle:
        for row in csv.reader(handle, delimiter="\t"):
            if len(row) <= column:
                continue
            try:
                best = max(best, float(row[column]))
            except ValueError:
                continue
    return float(best)


def novelty_table(records):
    """Assemble the designability-versus-novelty scatter of Figure 8B.

    ``records`` is an iterable of mappings with ``ligand``, ``sc_rmsd`` and
    ``pdbtm`` keys.
    """
    import pandas as pd

    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    missing = {"ligand", "sc_rmsd", "pdbtm"} - set(frame.columns)
    if missing:
        raise ValueError(f"records are missing columns: {sorted(missing)}")
    return frame
