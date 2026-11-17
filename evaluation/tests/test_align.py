import numpy as np
import pytest

from atomflow_eval import align


def random_rigid(rng):
    matrix = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(matrix)
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q, rng.normal(size=3) * 10.0


def test_rmsd_of_identical_points_is_zero(helix):
    ca = helix[1]
    assert align.rmsd(ca, ca) == pytest.approx(0.0, abs=1e-12)


def test_kabsch_recovers_a_rigid_motion(helix, rng):
    ca = helix[1]
    rotation, translation = random_rigid(rng)
    moved = ca @ rotation + translation
    assert align.kabsch_rmsd(moved, ca) == pytest.approx(0.0, abs=1e-8)


def test_kabsch_excludes_reflections(helix):
    ca = helix[1]
    mirrored = ca * np.array([1.0, 1.0, -1.0])
    # A chiral helix cannot be superposed onto its mirror image by rotation.
    assert align.kabsch_rmsd(mirrored, ca) > 1.0


def test_rmsd_rejects_shape_mismatch(helix):
    with pytest.raises(ValueError):
        align.rmsd(helix[1], helix[1][:-1])


def test_known_rmsd_of_a_uniform_shift(helix):
    ca = helix[1]
    shifted = ca.copy()
    shifted[:, 0] += 1.0
    # A pure translation is removed by superposition.
    assert align.kabsch_rmsd(shifted, ca) == pytest.approx(0.0, abs=1e-9)
    # ... but not when measured in place.
    assert align.rmsd(shifted, ca) == pytest.approx(1.0, abs=1e-12)


def test_d0_matches_the_published_formula():
    assert align.d0(100) == pytest.approx(1.24 * (85 ** (1 / 3)) - 1.8, abs=1e-12)
    assert align.d0(10) == pytest.approx(0.5)
    assert align.d0(21) >= 0.5


def test_tm_score_of_identical_structures_is_one(helix):
    assert align.tm_score(helix[1], helix[1]) == pytest.approx(1.0, abs=1e-9)


def test_tm_score_is_invariant_to_rigid_motion(helix, rng):
    ca = helix[1]
    rotation, translation = random_rigid(rng)
    assert align.tm_score(ca @ rotation + translation, ca) == pytest.approx(1.0, abs=1e-6)


def test_tm_score_decreases_with_noise(helix, rng):
    ca = helix[1]
    mild = align.tm_score(ca + rng.normal(scale=0.5, size=ca.shape), ca)
    harsh = align.tm_score(ca + rng.normal(scale=3.0, size=ca.shape), ca)
    assert 0.0 < harsh < mild < 1.0


def test_tm_score_of_unrelated_folds_is_low(helix_pdb, sheet_pdb):
    from atomflow_eval import io

    helix_ca = io.load_structure(helix_pdb).ca_coords()
    sheet_ca = io.load_structure(sheet_pdb).ca_coords()
    assert align.tm_score(sheet_ca, helix_ca) < 0.5


def test_tm_score_needs_three_residues():
    with pytest.raises(ValueError):
        align.tm_score(np.zeros((2, 3)), np.zeros((2, 3)))


def test_tm_align_agrees_with_tm_score_on_identical_input(helix):
    pytest.importorskip("tmtools")
    ca = helix[1]
    sequence = "A" * ca.shape[0]
    result = align.tm_align(ca, sequence, ca, sequence)
    assert result["tm_score"] == pytest.approx(1.0, abs=1e-3)
    assert result["rmsd"] == pytest.approx(0.0, abs=1e-3)
