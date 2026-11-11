import numpy as np
import pytest

from atomflow_eval import geometry, io
from conftest import (BOND_C_N, HELIX_PHI, HELIX_PSI, build_backbone, place_atom,
                      write_backbone_pdb)


def test_dihedral_of_a_planar_cis_arrangement_is_zero():
    a = np.array([1.0, 1.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([1.0, 0.0, 0.0])
    d = np.array([1.0, 1.0, 0.0]) + np.array([1.0, 0.0, 0.0])
    assert geometry.dihedral(a, b, c, d) == pytest.approx(0.0, abs=1e-9)


def test_dihedral_of_a_planar_trans_arrangement_is_180():
    a = np.array([0.0, 1.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([1.0, 0.0, 0.0])
    d = np.array([1.0, -1.0, 0.0])
    assert abs(geometry.dihedral(a, b, c, d)) == pytest.approx(180.0, abs=1e-9)


@pytest.mark.parametrize("torsion", [-120.0, -57.0, 0.0, 45.0, 170.0])
def test_dihedral_inverts_the_atom_placement(torsion):
    a = np.array([0.0, 1.0, 0.0])
    b = np.array([0.0, 0.0, 0.0])
    c = np.array([1.5, 0.0, 0.0])
    d = place_atom(a, b, c, 1.4, 110.0, torsion)
    assert geometry.dihedral(a, b, c, d) == pytest.approx(torsion, abs=1e-6)


def test_backbone_torsions_recover_the_built_in_values(helix_pdb):
    bb = io.backbone(io.load_structure(helix_pdb))
    phi, psi = geometry.backbone_torsions(bb)
    assert np.isnan(phi[0]) and np.isnan(psi[-1])
    assert np.nanmean(phi) == pytest.approx(HELIX_PHI, abs=0.1)
    assert np.nanmean(psi) == pytest.approx(HELIX_PSI, abs=0.1)


def test_peptide_bond_lengths_are_ideal(helix_pdb):
    bb = io.backbone(io.load_structure(helix_pdb))
    lengths = geometry.peptide_bond_lengths(bb)
    assert lengths.size == len(bb) - 1
    assert lengths == pytest.approx(BOND_C_N, abs=1e-3)


def test_chain_breaks_detect_a_separated_segment(tmp_path):
    n, ca, c = build_backbone(10)
    n[5:] += 50.0
    ca[5:] += 50.0
    c[5:] += 50.0
    path = write_backbone_pdb(tmp_path / "broken.pdb", n, ca, c)
    bb = io.backbone(io.load_structure(path))
    broken = geometry.chain_breaks(bb)
    assert broken.sum() == 1
    assert bool(broken[4])


def test_torsions_are_nan_across_a_chain_break(tmp_path):
    n, ca, c = build_backbone(10)
    n[5:] += 50.0
    ca[5:] += 50.0
    c[5:] += 50.0
    path = write_backbone_pdb(tmp_path / "broken2.pdb", n, ca, c)
    bb = io.backbone(io.load_structure(path))
    phi, psi = geometry.backbone_torsions(bb)
    assert np.isnan(psi[4])
    assert np.isnan(phi[5])


def test_benzene_bond_lengths_are_aromatic(benzene):
    lengths = geometry.bond_lengths(benzene)
    aromatic = [k for k in lengths if k.startswith("C-C")]
    assert aromatic, f"no C-C bonds found in {sorted(lengths)}"
    values = np.concatenate([lengths[k] for k in aromatic])
    assert values.mean() == pytest.approx(1.39, abs=0.05)
    assert values.size == 6


def test_bond_key_is_order_independent():
    assert geometry.bond_key("N", "C", 1.0) == geometry.bond_key("C", "N", 1.0)
    assert "AROMATIC" in geometry.bond_key("c", "c", 1.5)


def test_bond_angles_of_benzene_are_near_120(benzene):
    angles = geometry.bond_angles(benzene)
    ring = np.asarray(angles["C-C-C"])
    assert ring.mean() == pytest.approx(120.0, abs=2.0)


def test_jensen_shannon_bounds():
    p = np.array([0.5, 0.5, 0.0, 0.0])
    q = np.array([0.0, 0.0, 0.5, 0.5])
    assert geometry.jensen_shannon(p, p) == pytest.approx(0.0, abs=1e-12)
    assert geometry.jensen_shannon(p, q) == pytest.approx(1.0, abs=1e-12)


def test_ramachandran_histogram_is_normalised(helix_pdb):
    phi, psi = geometry.ramachandran([helix_pdb])
    hist = geometry.ramachandran_histogram(phi, psi, bins=36)
    assert hist.shape == (36, 36)
    assert hist.sum() == pytest.approx(1.0)
    # All residues sit in the one helical bin.
    assert np.count_nonzero(hist) == 1


def test_compare_bond_lengths_reports_zero_distance_for_identical_sets(benzene):
    distribution = geometry.bond_length_distribution([benzene] * 3)
    frame = geometry.compare_bond_lengths(distribution, distribution, min_count=3)
    assert not frame.empty
    assert frame["wasserstein"].to_numpy() == pytest.approx(0.0, abs=1e-12)
    assert frame["mean_generated"].to_numpy() == pytest.approx(
        frame["mean_reference"].to_numpy())
