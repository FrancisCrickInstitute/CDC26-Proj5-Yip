"""Parsing ATOMFLOW generation PDBs and emitting query structures."""

from __future__ import annotations

import numpy as np
import pytest

from atomflow_proteome import design_io
from conftest import helix_backbone, write_atomflow_pdb


def test_reads_protein_and_ligand(design_pdb):
    design = design_io.read_design(design_pdb)
    assert design.n_residues == 40
    assert design.n_ligand_atoms == 6
    assert design.chain == "A"
    assert design.name == "design_0"
    assert design.sequence == "A" * 40
    assert design.resids[0] == 0  # ATOMFLOW numbers residues from zero
    assert design.coords.shape == (40, 5, 3)
    assert np.all(np.isfinite(design.coords))


def test_ca_coords_match_input(tmp_path):
    coords = helix_backbone(25)
    path = write_atomflow_pdb(tmp_path / "d.pdb", coords)
    design = design_io.read_design(path)
    np.testing.assert_allclose(design.ca_coords, coords[:, 1], atol=5e-4)


def test_only_first_model_is_parsed(tmp_path):
    coords = helix_backbone(12)
    path = write_atomflow_pdb(tmp_path / "traj.pdb", coords, models=3)
    design = design_io.read_design(path)
    assert design.n_residues == 12
    np.testing.assert_allclose(design.ca_coords[0], coords[0, 1], atol=5e-4)


def test_gzip_input(tmp_path):
    path = write_atomflow_pdb(tmp_path / "d.pdb.gz", helix_backbone(10))
    assert design_io.read_design(path).n_residues == 10


def test_query_pdb_is_ligand_free_and_one_indexed(design_pdb, tmp_path):
    design = design_io.read_design(design_pdb)
    query = design.write_query_pdb(tmp_path / "q.pdb")
    text = query.read_text()
    assert "HETATM" not in text and "CONECT" not in text
    atoms = [line for line in text.splitlines() if line.startswith("ATOM")]
    assert len(atoms) == 40 * 5
    assert {line[21] for line in atoms} == {"A"}
    assert int(atoms[0][22:26]) == 1
    assert int(atoms[-1][22:26]) == 40
    # Serial numbers are contiguous from 1.
    assert [int(line[6:11]) for line in atoms] == list(range(1, 201))
    # Round-tripping the query reproduces the coordinates.
    again = design_io.read_design(query)
    np.testing.assert_allclose(again.ca_coords, design.ca_coords, atol=5e-4)


def test_missing_atoms_are_skipped(tmp_path, design_pdb):
    design = design_io.read_design(design_pdb)
    design.coords[3, 4] = np.nan  # drop one CB
    query = design.write_query_pdb(tmp_path / "q.pdb")
    atoms = [l for l in query.read_text().splitlines() if l.startswith("ATOM")]
    assert len(atoms) == 40 * 5 - 1
    assert design.n_residues == 40


def test_chain_selection(tmp_path, design_pdb):
    with pytest.raises(ValueError, match="chain 'Z' not in"):
        design_io.read_design(design_pdb, chain="Z")
    empty = tmp_path / "empty.pdb"
    empty.write_text("END\n")
    with pytest.raises(ValueError, match="no protein ATOM records"):
        design_io.read_design(empty)


def test_read_designs_directory(tmp_path):
    for i in range(3):
        write_atomflow_pdb(tmp_path / f"design_{i}.pdb", helix_backbone(15))
    designs = design_io.read_designs(tmp_path)
    assert [d.name for d in designs] == ["design_0", "design_1", "design_2"]
    with pytest.raises(SystemExit):
        design_io.read_designs(tmp_path, "*.cif")
