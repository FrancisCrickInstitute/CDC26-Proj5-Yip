"""Fixtures: synthetic ATOMFLOW-style outputs and Foldseek tables."""

from __future__ import annotations

import gzip
import math
from pathlib import Path

import numpy as np
import pytest

from atomflow_proteome.foldseek_search import FOLDSEEK_COLUMNS


def helix_backbone(n_res: int = 30, offset: np.ndarray | None = None) -> np.ndarray:
    """``(n_res, 5, 3)`` ideal-ish alpha-helix backbone: N, CA, C, O, CB."""
    offset = np.zeros(3) if offset is None else np.asarray(offset, dtype=float)
    radius, rise, turn = 2.3, 1.5, math.radians(100.0)
    coords = np.zeros((n_res, 5, 3))
    for i in range(n_res):
        angle = i * turn
        ca = np.array([radius * math.cos(angle), radius * math.sin(angle), i * rise])
        coords[i, 0] = ca + [-0.9, 0.5, -0.6]   # N
        coords[i, 1] = ca                        # CA
        coords[i, 2] = ca + [0.9, -0.4, 0.6]     # C
        coords[i, 3] = ca + [1.4, -0.3, 1.6]     # O
        coords[i, 4] = ca + [0.4, 1.4, -0.3]     # CB
    return coords + offset


def write_atomflow_pdb(
    path: Path,
    coords: np.ndarray,
    n_ligand: int = 6,
    models: int = 1,
    start_resid: int = 0,
) -> Path:
    """Write a PDB in the layout of ``atomflow_utils.get_generation_pdb``.

    Protein: chain A, every residue named ALA, numbering from ``start_resid``.
    Ligand: chain B HETATM/LIG records plus CONECT bonds.
    """
    names = ("N", "CA", "C", "O", "CB")
    lines = []
    for model in range(models):
        lines.append(f"MODEL     {model}")
        lines.append("PARENT N/A")
        serial = 0
        shift = model * 10.0  # later models differ, so model-1-only parsing is testable
        for i in range(coords.shape[0]):
            for j, atom in enumerate(names):
                serial += 1
                x, y, z = coords[i, j] + shift
                lines.append(
                    f"ATOM  {serial:5d} {atom:<3s}  ALA A{start_resid + i:4d}    "
                    f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00100.00          {atom[0]:>2s}"
                )
        centre = coords[coords.shape[0] // 2, 1] + shift
        for k in range(n_ligand):
            serial += 1
            x, y, z = centre + np.array([6.0 + k * 1.4, 0.4 * k, -0.3 * k])
            lines.append(
                f"HETATM{serial:5d}  C{k + 1:<2d} LIG B{coords.shape[0] + start_resid:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00100.00           C"
            )
        lines.append("ENDMDL")
    for k in range(max(n_ligand - 1, 0)):
        lines.append(f"CONECT{serial - k:5d}{serial - k - 1:5d}")
    lines.append("END")
    text = "\n".join(lines) + "\n"
    if path.suffix == ".gz":
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)
    return path


@pytest.fixture
def design_pdb(tmp_path) -> Path:
    return write_atomflow_pdb(tmp_path / "design_0.pdb", helix_backbone(40))


@pytest.fixture
def hit_table(tmp_path) -> Path:
    """Foldseek output with two fragments of one accession and two more proteins."""
    rows = [
        # target, qtmscore, ttmscore, alntmscore, lddt, bits
        ("AF-P69905-F1-model_v6.pdb.gz", 0.41, 0.33, 0.38, 0.52, 120),
        ("AF-Q8WZ42-F3-model_v6.pdb.gz", 0.72, 0.09, 0.40, 0.61, 300),
        ("AF-Q8WZ42-F7-model_v6.pdb.gz", 0.55, 0.07, 0.31, 0.49, 210),
        ("AF-P01308-F1-model_v6.pdb.gz", 0.25, 0.44, 0.22, 0.38, 60),
    ]
    lines = []
    for target, qtm, ttm, alntm, lddt, bits in rows:
        values = {
            "query": "design_0",
            "target": target,
            "qtmscore": qtm,
            "ttmscore": ttm,
            "alntmscore": alntm,
            "lddt": lddt,
            "rmsd": 3.2,
            "alnlen": 38,
            "qlen": 40,
            "tlen": 141,
            "qcov": 0.95,
            "tcov": 0.27,
            "fident": 0.08,
            "evalue": 1e-4,
            "prob": 0.9,
            "bits": bits,
        }
        lines.append("\t".join(str(values[c]) for c in FOLDSEEK_COLUMNS))
    path = tmp_path / "hits.m8"
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture
def annotation_tsv(tmp_path) -> Path:
    path = tmp_path / "uniprot_human.tsv"
    path.write_text(
        "Entry\tEntry Name\tProtein names\tGene Names (primary)\tLength\tReviewed\n"
        "P69905\tHBA_HUMAN\tHemoglobin subunit alpha\tHBA1\t142\treviewed\n"
        "Q8WZ42\tTITIN_HUMAN\tTitin\tTTN\t34350\treviewed\n"
        "P01308\tINS_HUMAN\tInsulin\tINS\t110\treviewed\n"
    )
    return path
