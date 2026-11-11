import numpy as np
import pytest

from atomflow_eval import designability


def test_sc_rmsd_picks_the_closest_refold(helix, rng):
    ca = helix[1]
    refolds = [ca + rng.normal(scale=scale, size=ca.shape) for scale in (3.0, 0.2, 1.0)]
    result = designability.sc_rmsd(ca, refolds)
    assert result.best_index == 1
    assert result.sc_rmsd == min(result.per_sequence_rmsd)
    assert len(result.per_sequence_rmsd) == 3


def test_sc_rmsd_is_zero_for_an_exact_refold(helix):
    result = designability.sc_rmsd(helix[1], [helix[1]])
    assert result.sc_rmsd == pytest.approx(0.0, abs=1e-9)
    assert result.designable()


def test_sc_rmsd_ignores_the_global_frame(helix, rng):
    ca = helix[1]
    rotation = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    moved = ca @ rotation + np.array([5.0, -2.0, 7.0])
    assert designability.sc_rmsd(ca, [moved]).sc_rmsd == pytest.approx(0.0, abs=1e-8)


def test_sc_rmsd_reports_the_tm_score_of_the_best_refold(helix):
    result = designability.sc_rmsd(helix[1], [helix[1]], with_tm=True)
    assert result.sc_tm == pytest.approx(1.0, abs=1e-6)


def test_sc_rmsd_rejects_a_length_mismatch(helix):
    with pytest.raises(ValueError, match="one-to-one"):
        designability.sc_rmsd(helix[1], [helix[1][:-1]])


def test_sc_rmsd_rejects_an_empty_refold_set(helix):
    with pytest.raises(ValueError):
        designability.sc_rmsd(helix[1], [])


def test_designable_fraction_uses_a_strict_threshold():
    assert designability.designable_fraction([0.5, 1.9, 2.0, 5.0]) == pytest.approx(0.5)
    assert designability.designable_fraction([]) != designability.designable_fraction([0.0])
    assert np.isnan(designability.designable_fraction([]))


def test_sc_rmsd_from_files_matches_the_array_path(helix_pdb, helix):
    result = designability.sc_rmsd_from_files(helix_pdb, [helix_pdb])
    assert result.sc_rmsd == pytest.approx(0.0, abs=1e-6)


def test_designability_table_reproduces_table_2_layout():
    records = [
        {"ligand": "SAM", "sc_rmsd": 0.5, "method": "AtomFlow-N"},
        {"ligand": "SAM", "sc_rmsd": 3.0, "method": "AtomFlow-N"},
        {"ligand": "FAD", "sc_rmsd": 1.0, "method": "AtomFlow-N"},
        {"ligand": "FAD", "sc_rmsd": 1.5, "method": "AtomFlow-N"},
    ]
    table = designability.designability_table(records)
    assert len(table) == 1
    row = table.iloc[0]
    assert row["method"] == "AtomFlow-N"
    assert row["overall"] == pytest.approx(0.75)
    assert row["SAM"] == pytest.approx(0.5)
    assert row["FAD"] == pytest.approx(1.0)


def test_designability_table_requires_its_columns():
    with pytest.raises(ValueError, match="missing columns"):
        designability.designability_table([{"ligand": "SAM"}])


def test_read_fasta_returns_sequences_in_order(tmp_path):
    path = tmp_path / "seqs.fa"
    path.write_text(">input\nAAAA\n>design_1\nCCCC\n>design_2\nDD\nEE\n")
    assert designability.read_fasta(path) == ["AAAA", "CCCC", "DDEE"]


def test_external_stages_report_a_missing_tool(tmp_path):
    from atomflow_eval.external import ToolUnavailable, find_binary

    if find_binary("ligandmpnn") is not None:
        pytest.skip("LigandMPNN is installed on this machine")
    with pytest.raises(ToolUnavailable, match="LigandMPNN"):
        designability.design_sequences(tmp_path / "complex.pdb", tmp_path / "out")
