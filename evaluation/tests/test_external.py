import pytest

from atomflow_eval import external


def test_capability_report_covers_every_paper_metric():
    rows = external.capability_report()
    sections = {row.section for row in rows}
    assert {"5.2", "5.3", "5.4", "A.6"} <= sections
    metrics = " ".join(row.metric for row in rows)
    for expected in ("scRMSD", "PoseBusters", "Vina", "min_ipAE", "Diversity",
                     "Novelty", "Ramachandran", "Speed"):
        assert expected in metrics


def test_in_process_metrics_are_always_available():
    rows = [r for r in external.capability_report() if r.tool == "-"]
    assert rows
    assert all(row.available for row in rows)


def test_require_binary_raises_with_an_install_hint():
    with pytest.raises(external.ToolUnavailable, match="FoldSeek"):
        if external.find_binary("foldseek") is not None:
            pytest.skip("FoldSeek is installed on this machine")
        external.require_binary("foldseek")


def test_require_module_raises_for_a_missing_package():
    with pytest.raises(external.ToolUnavailable):
        external.require_module("a_package_that_does_not_exist", "chai1")


def test_have_module_is_truthful():
    assert external.have_module("numpy")
    assert not external.have_module("a_package_that_does_not_exist")


def test_run_raises_on_a_non_zero_exit():
    with pytest.raises(external.ToolUnavailable, match="exited"):
        external.run(["python", "-c", "import sys; sys.exit(3)"])


def test_run_returns_stdout_on_success():
    proc = external.run(["python", "-c", "print('hello')"])
    assert proc.stdout.strip() == "hello"
