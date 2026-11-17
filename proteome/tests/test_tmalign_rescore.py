"""Exact TM-align rescoring of the shortlist."""

from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from atomflow_proteome import design_io, tmalign_rescore
from conftest import helix_backbone, write_atomflow_pdb

tmtools = pytest.importorskip("tmtools", reason="tmtools not installed")


def _write_afdb_like(path, coords):
    """A single-chain PDB with real residue names, as AFDB ships."""
    lines = []
    serial = 0
    for i in range(coords.shape[0]):
        for j, atom in enumerate(("N", "CA", "C", "O", "CB")):
            serial += 1
            x, y, z = coords[i, j]
            lines.append(
                f"ATOM  {serial:5d} {atom:<3s}  LEU A{i + 1:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 90.00          {atom[0]:>2s}"
            )
    text = "\n".join(lines) + "\nEND\n"
    path.write_bytes(gzip.compress(text.encode())) if path.suffix == ".gz" else path.write_text(text)
    return path


def test_read_ca(tmp_path):
    coords = helix_backbone(18)
    path = _write_afdb_like(tmp_path / "AF-P00001-F1-model_v6.pdb.gz", coords)
    ca, sequence = tmalign_rescore.read_ca(path)
    np.testing.assert_allclose(ca, coords[:, 1], atol=5e-4)
    assert sequence == "L" * 18


def test_resolve_target_path(tmp_path):
    target = "AF-P00001-F1-model_v6"
    (tmp_path / f"{target}.pdb.gz").write_bytes(gzip.compress(b"END\n"))
    assert tmalign_rescore.resolve_target_path(tmp_path, target).name == f"{target}.pdb.gz"
    assert tmalign_rescore.resolve_target_path(tmp_path, f"{target}.pdb.gz") is not None
    assert tmalign_rescore.resolve_target_path(tmp_path, f"{target}_A") is not None
    assert tmalign_rescore.resolve_target_path(tmp_path, "AF-Q99999-F1-model_v6") is None


def test_rescore_identical_structure_scores_one(tmp_path):
    coords = helix_backbone(30)
    design = design_io.read_design(write_atomflow_pdb(tmp_path / "design_0.pdb", coords))
    structures = tmp_path / "structures"
    structures.mkdir()
    _write_afdb_like(structures / "AF-P00001-F1-model_v6.pdb.gz", coords)
    _write_afdb_like(structures / "AF-P00002-F1-model_v6.pdb.gz", helix_backbone(30)[::-1])
    shortlist = pd.DataFrame(
        {"target": ["AF-P00001-F1-model_v6.pdb.gz", "AF-P00002-F1-model_v6.pdb.gz",
                    "AF-MISSING-F1-model_v6.pdb.gz"]}
    )
    out = tmalign_rescore.rescore(design, shortlist, structures)
    assert out["tmalign_qnorm"].iloc[0] == pytest.approx(1.0, abs=1e-3)
    assert out["tmalign_rmsd"].iloc[0] == pytest.approx(0.0, abs=1e-3)
    assert 0.0 < out["tmalign_qnorm"].iloc[1] <= 1.0
    assert np.isnan(out["tmalign_qnorm"].iloc[2])
    assert list(shortlist.columns) == ["target"]  # input frame untouched
