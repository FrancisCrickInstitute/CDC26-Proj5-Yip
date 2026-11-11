import numpy as np
import pandas as pd
import pytest

from atomflow_eval import validity


def fake_report(n_rows=4, n_checks=19, failures=None):
    """A PoseBusters-shaped frame of boolean check columns."""
    columns = {f"check_{i}": np.ones(n_rows, dtype=bool) for i in range(n_checks)}
    frame = pd.DataFrame(columns)
    for row, check in (failures or []):
        frame.iloc[row, check] = False
    return frame


def test_check_columns_finds_only_boolean_checks():
    frame = fake_report(3, 5)
    frame["rmsd"] = [0.5, 1.0, 1.5]
    frame["name"] = ["a", "b", "c"]
    assert validity.check_columns(frame) == [f"check_{i}" for i in range(5)]


def test_validity_summary_on_a_fully_passing_set():
    summary = validity.validity_summary(fake_report(4, 19))
    assert summary["n_conformers"] == 4
    assert summary["n_checks"] == 19
    assert summary["pass_all"] == pytest.approx(1.0)
    assert summary["pass_at_least_18"] == pytest.approx(1.0)
    assert summary["mean_checks_passed"] == pytest.approx(19.0)


def test_validity_summary_separates_all_from_near_miss():
    # Row 0 fails one check, row 1 fails two, rows 2-3 pass everything.
    frame = fake_report(4, 19, failures=[(0, 3), (1, 5), (1, 7)])
    summary = validity.validity_summary(frame)
    assert summary["pass_all"] == pytest.approx(0.5)
    assert summary["pass_at_least_18"] == pytest.approx(0.75)


def test_validity_summary_adapts_to_the_check_count():
    summary = validity.validity_summary(fake_report(2, 12))
    assert "pass_at_least_11" in summary
    assert summary["n_checks"] == 12


def test_validity_summary_reports_per_check_rates():
    frame = fake_report(2, 4, failures=[(0, 1)])
    rates = validity.validity_summary(frame)["per_check_pass_rate"]
    assert rates["check_1"] == pytest.approx(0.5)
    assert rates["check_0"] == pytest.approx(1.0)


def test_validity_summary_rejects_a_report_without_checks():
    with pytest.raises(ValueError, match="no boolean check columns"):
        validity.validity_summary(pd.DataFrame({"rmsd": [1.0, 2.0]}))


def test_posebusters_runs_on_a_real_molecule(ligand):
    pytest.importorskip("posebusters")
    frame = validity.bust([ligand], config="mol")
    assert len(frame) == 1
    summary = validity.validity_summary(frame)
    assert summary["n_checks"] > 0
    assert 0.0 <= summary["pass_all"] <= 1.0
