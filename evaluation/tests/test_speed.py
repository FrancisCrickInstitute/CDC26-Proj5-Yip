import pytest

from atomflow_eval import speed


def test_time_generation_reports_one_row_per_length():
    calls = []
    frame = speed.time_generation(lambda n: calls.append(n), lengths=(10, 20),
                                  repeats=2, warmup=1, unit="seconds")
    assert list(frame["length"]) == [10, 20]
    assert list(frame["repeats"]) == [2, 2]
    # Two lengths x (1 warm-up + 2 timed) calls.
    assert len(calls) == 6


def test_timings_are_positive_and_have_a_standard_error():
    import time

    frame = speed.time_generation(lambda n: time.sleep(0.01), lengths=(1,), repeats=3,
                                  warmup=0, unit="seconds")
    assert frame.loc[0, "mean_seconds"] >= 0.01
    assert frame.loc[0, "sem_seconds"] >= 0.0


def test_single_repeat_gives_a_zero_standard_error():
    frame = speed.time_generation(lambda n: None, lengths=(5,), repeats=1, warmup=0,
                                  unit="seconds")
    assert frame.loc[0, "sem_seconds"] == pytest.approx(0.0)


def test_minutes_is_the_default_unit():
    frame = speed.time_generation(lambda n: None, lengths=(5,), repeats=1, warmup=0)
    assert "mean_minutes" in frame.columns


def test_unknown_unit_is_rejected():
    with pytest.raises(ValueError, match="minutes"):
        speed.time_generation(lambda n: None, lengths=(5,), repeats=1, warmup=0, unit="hours")


def test_speedup_table_divides_reference_by_candidate():
    import pandas as pd

    reference = pd.DataFrame({"length": [100, 200], "mean_minutes": [2.48, 3.23]})
    candidate = pd.DataFrame({"length": [100, 200], "mean_minutes": [0.49, 0.58]})
    table = speed.speedup_table(reference, candidate)
    assert table.loc[0, "speedup"] == pytest.approx(2.48 / 0.49, rel=1e-9)
    assert table.loc[1, "speedup"] == pytest.approx(3.23 / 0.58, rel=1e-9)
