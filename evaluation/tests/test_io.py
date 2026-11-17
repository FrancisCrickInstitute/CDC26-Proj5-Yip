import gzip

import numpy as np
import pytest

from atomflow_eval import io


def test_load_structure_reads_every_backbone_atom(helix_pdb, helix):
    structure = io.load_structure(helix_pdb)
    assert len(structure) == 3 * helix[1].shape[0]
    assert set(np.unique(structure.atom_name)) == {"N", "CA", "C"}
    assert set(np.unique(structure.element)) == {"N", "C"}
    assert not structure.hetero.any()


def test_ca_coords_match_the_written_coordinates(helix_pdb, helix):
    structure = io.load_structure(helix_pdb)
    assert structure.ca_coords() == pytest.approx(helix[1], abs=1e-3)


def test_sequence_follows_residue_names(helix_pdb, helix):
    assert io.load_structure(helix_pdb).sequence() == "A" * helix[1].shape[0]


def test_backbone_extraction_is_ordered_and_complete(helix_pdb, helix):
    bb = io.backbone(io.load_structure(helix_pdb))
    assert len(bb) == helix[1].shape[0]
    assert bb.n == pytest.approx(helix[0], abs=1e-3)
    assert bb.c == pytest.approx(helix[2], abs=1e-3)
    assert list(bb.res_seq) == list(range(1, len(bb) + 1))


def test_backbone_drops_incomplete_residues(tmp_path, helix_pdb):
    text = helix_pdb.read_text().splitlines()
    kept = [line for line in text
            if not (line.startswith("ATOM") and line[22:26].strip() == "5"
                    and line[12:16].strip() == "CA")]
    partial = tmp_path / "partial.pdb"
    partial.write_text("\n".join(kept) + "\n")
    bb = io.backbone(io.load_structure(partial))
    assert 5 not in set(bb.res_seq)
    assert len(bb) == 29


def test_gzipped_structures_load(tmp_path, helix_pdb):
    gz = tmp_path / "helix.pdb.gz"
    with gzip.open(gz, "wt") as handle:
        handle.write(helix_pdb.read_text())
    assert len(io.load_structure(gz)) == len(io.load_structure(helix_pdb))


def test_select_and_heavy_are_consistent(helix_pdb):
    structure = io.load_structure(helix_pdb)
    only_ca = structure.select(structure.atom_name == "CA")
    assert len(only_ca) == structure.ca_coords().shape[0]
    assert len(structure.heavy()) == len(structure)


def test_ligand_coordinates_and_elements(ligand):
    coords = io.ligand_coords(ligand)
    elements = io.ligand_elements(ligand)
    assert coords.shape == (ligand.GetNumAtoms(), 3)
    assert elements.shape == (ligand.GetNumAtoms(),)
    assert set(elements) == {"C", "O", "H"}


def test_unsupported_ligand_format_raises(tmp_path):
    path = tmp_path / "ligand.xyz"
    path.write_text("1\n\nC 0 0 0\n")
    with pytest.raises(ValueError):
        io.load_ligand(path)
