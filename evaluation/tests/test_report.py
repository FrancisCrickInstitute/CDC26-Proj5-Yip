import json

import pytest

from atomflow_eval import report


def write_ligand(tmp_path, mol, name="ligand.sdf"):
    from rdkit import Chem

    path = tmp_path / name
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return path


def test_score_complex_on_a_protein_only_design(helix_pdb):
    record = report.score_complex(helix_pdb)
    assert record["n_residues"] == 30
    assert record["bb_c_n_length_violations"] == 0
    assert record["bb_ca_clashes"] == 0
    assert "clash" not in record


def test_score_complex_with_a_ligand(tmp_path, helix_pdb, ligand):
    ligand_path = write_ligand(tmp_path, ligand)
    record = report.score_complex(helix_pdb, ligand_path)
    assert record["n_ligand_atoms"] == ligand.GetNumAtoms()
    assert record["clash"] >= 0
    assert "strain" in record
    assert record["interactions_total"] >= 0


def test_score_complex_records_scrmsd_when_refolds_are_given(helix_pdb):
    record = report.score_complex(helix_pdb, refold_paths=[helix_pdb])
    assert record["sc_rmsd"] == pytest.approx(0.0, abs=1e-6)
    assert record["designable"] is True


def test_score_complex_records_errors_rather_than_raising(helix_pdb, tmp_path):
    bad = tmp_path / "wrong_length.pdb"
    bad.write_text(helix_pdb.read_text())
    record = report.score_complex(helix_pdb, refold_paths=[bad])
    assert "errors" not in record or "sc_rmsd" not in record.get("errors", {})


def test_score_many_builds_a_labelled_frame(tmp_path, helix_pdb, ligand):
    ligand_path = write_ligand(tmp_path, ligand)
    frame = report.score_many([
        {"protein": helix_pdb, "ligand": ligand_path, "ligand_name": "SAM",
         "refolds": [helix_pdb], "length": 30},
        {"protein": helix_pdb, "ligand": None, "ligand_name": "FAD", "length": 30},
    ])
    assert len(frame) == 2
    assert set(frame["ligand_name"]) == {"SAM", "FAD"}
    assert frame["length"].tolist() == [30, 30]


def test_summarise_reports_designability_and_distributions(tmp_path, helix_pdb):
    frame = report.score_many([
        {"protein": helix_pdb, "refolds": [helix_pdb], "ligand_name": "SAM"},
        {"protein": helix_pdb, "refolds": [helix_pdb], "ligand_name": "FAD"},
    ])
    summary = report.summarise(frame)
    assert summary["n_samples"] == 2
    assert summary["designable_fraction"] == pytest.approx(1.0)
    assert summary["sc_rmsd"]["n"] == 2


def test_write_report_emits_the_expected_files(tmp_path, helix_pdb):
    frame = report.score_many([{"protein": helix_pdb, "refolds": [helix_pdb],
                                "ligand_name": "SAM"}])
    paths = report.write_report(frame, tmp_path / "out")
    assert paths["per_sample"].exists()
    summary = json.loads(paths["summary"].read_text())
    assert summary["n_samples"] == 1
    assert paths["designability"].exists()


def test_cli_capabilities_runs(capsys):
    from atomflow_eval import cli

    assert cli.main(["capabilities"]) == 0
    out = capsys.readouterr().out
    assert "metrics available" in out
