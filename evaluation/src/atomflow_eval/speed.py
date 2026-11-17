"""Inference speed benchmark (paper appendix A.6, Table 3).

The paper times a single sample for the ligand FAD at lengths 100-300, repeats
each measurement three times, and reports the mean with its standard error while
each method has exclusive access to a GPU.
"""

from __future__ import annotations

import time
from typing import Callable, Sequence

import numpy as np

DEFAULT_LENGTHS = (100, 150, 200, 250, 300)


def time_generation(generate: Callable[[int], object], lengths: Sequence[int] = DEFAULT_LENGTHS,
                    repeats: int = 3, warmup: int = 1, unit: str = "minutes"):
    """Time ``generate(length)`` and report mean +- standard error per length.

    Parameters
    ----------
    generate:
        Callable producing one sample for a given residue count.  It must block
        until the sample is complete, and should synchronise the device itself if
        it runs asynchronously.
    warmup:
        Untimed calls before measurement, which absorb kernel compilation and
        weight transfer.  The paper gives each method exclusive access to a GPU;
        without a warm-up the first call carries that start-up cost.
    unit:
        ``'minutes'`` (as in Table 3) or ``'seconds'``.
    """
    import pandas as pd

    divisor = 60.0 if unit == "minutes" else 1.0
    if unit not in ("minutes", "seconds"):
        raise ValueError("unit must be 'minutes' or 'seconds'")
    rows = []
    for length in lengths:
        for _ in range(warmup):
            generate(length)
        timings = []
        for _ in range(repeats):
            start = time.perf_counter()
            generate(length)
            timings.append((time.perf_counter() - start) / divisor)
        values = np.asarray(timings, dtype=np.float64)
        rows.append({
            "length": int(length),
            f"mean_{unit}": float(values.mean()),
            f"sem_{unit}": float(values.std(ddof=1) / np.sqrt(values.size)) if values.size > 1 else 0.0,
            "repeats": int(values.size),
        })
    return pd.DataFrame(rows)


def speedup_table(reference, candidate, unit: str = "minutes"):
    """Per-length speed-up of ``candidate`` over ``reference`` (Table 3)."""
    import pandas as pd

    column = f"mean_{unit}"
    merged = pd.merge(reference[["length", column]], candidate[["length", column]],
                      on="length", suffixes=("_reference", "_candidate"))
    merged["speedup"] = merged[f"{column}_reference"] / merged[f"{column}_candidate"]
    return merged
