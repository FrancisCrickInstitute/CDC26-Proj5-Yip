import numpy as np
import pytest

from atomflow_eval import affinity


def make_pae(n_protein=4, n_ligand=2, interface=5.0, intra=1.0):
    total = n_protein + n_ligand
    pae = np.full((total, total), interface)
    pae[:n_protein, :n_protein] = intra
    pae[n_protein:, n_protein:] = intra
    mask = np.zeros(total, dtype=bool)
    mask[n_protein:] = True
    return pae, mask


def test_min_ipae_reads_the_interface_block():
    pae, mask = make_pae(interface=5.0, intra=1.0)
    assert affinity.min_ipae(pae, mask) == pytest.approx(5.0)


def test_min_ipae_finds_the_single_best_pair():
    pae, mask = make_pae(interface=9.0)
    pae[0, 5] = 2.5
    assert affinity.min_ipae(pae, mask) == pytest.approx(2.5)


def test_min_ipae_can_be_restricted_to_one_block():
    pae, mask = make_pae(interface=9.0)
    pae[5, 0] = 1.0           # ligand row, protein column
    assert affinity.min_ipae(pae, mask, symmetric=True) == pytest.approx(1.0)
    assert affinity.min_ipae(pae, mask, symmetric=False) == pytest.approx(9.0)


def test_min_ipae_ignores_intra_chain_confidence():
    pae, mask = make_pae(interface=7.0, intra=0.1)
    assert affinity.min_ipae(pae, mask) == pytest.approx(7.0)


def test_mean_ipae_averages_both_blocks():
    pae, mask = make_pae(interface=4.0, intra=1.0)
    assert affinity.mean_ipae(pae, mask) == pytest.approx(4.0)


def test_min_ipae_validates_its_inputs():
    pae, mask = make_pae()
    with pytest.raises(ValueError, match="square"):
        affinity.min_ipae(pae[:, :-1], mask)
    with pytest.raises(ValueError, match="mask length"):
        affinity.min_ipae(pae, mask[:-1])
    with pytest.raises(ValueError, match="both protein and ligand"):
        affinity.min_ipae(pae, np.zeros(pae.shape[0], dtype=bool))


def test_write_chai_fasta_layout(tmp_path):
    path = affinity.write_chai_fasta("ACDE", "CCO", tmp_path / "input.fasta")
    text = path.read_text()
    assert text.startswith(">protein|name=A\nACDE\n")
    assert ">ligand|name=LIG\nCCO" in text


def test_vina_adapter_reports_a_missing_binary(tmp_path):
    from atomflow_eval.external import ToolUnavailable, find_binary

    if find_binary("vina") is not None:
        pytest.skip("AutoDock Vina is installed on this machine")
    with pytest.raises(ToolUnavailable, match="AutoDock Vina"):
        affinity.vina_score(tmp_path / "receptor.pdbqt", tmp_path / "ligand.pdbqt")


def test_vina_docking_requires_a_box_centre(tmp_path, monkeypatch):
    monkeypatch.setattr(affinity, "require_binary", lambda key: "/bin/true")
    with pytest.raises(ValueError, match="box centre"):
        affinity.vina_score(tmp_path / "r.pdbqt", tmp_path / "l.pdbqt", score_only=False)


def test_vina_score_parsing(monkeypatch, tmp_path):
    class FakeProc:
        stdout = "Estimated Free Energy of Binding   : -8.431 (kcal/mol)\n"

    monkeypatch.setattr(affinity, "require_binary", lambda key: "/bin/true")
    monkeypatch.setattr(affinity, "run", lambda cmd, **kw: FakeProc())
    assert affinity.vina_score(tmp_path / "r.pdbqt", tmp_path / "l.pdbqt") == pytest.approx(-8.431)


def test_min_vina_score_takes_the_minimum(monkeypatch, tmp_path):
    scores = iter([-6.0, -9.5, -7.2])
    monkeypatch.setattr(affinity, "vina_score", lambda receptor, ligand, **kw: next(scores))
    value = affinity.min_vina_score(tmp_path / "r.pdbqt", [1, 2, 3])
    assert value == pytest.approx(-9.5)


def test_min_vina_score_rejects_an_empty_pose_set(tmp_path):
    with pytest.raises(ValueError):
        affinity.min_vina_score(tmp_path / "r.pdbqt", [])
