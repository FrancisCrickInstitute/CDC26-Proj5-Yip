"""Superposition, RMSD and TM-score.

:func:`tm_score` assumes a known one-to-one residue correspondence - two models
of the same design, which is the case for self-consistency RMSD.  When the
correspondence is unknown, as when comparing two different designs for the
diversity metric, use :func:`tm_align`, which drives TM-align via ``tmtools``.
"""

from __future__ import annotations

import numpy as np

from atomflow_eval.external import ToolUnavailable, require_module


def kabsch(mobile: np.ndarray, target: np.ndarray):
    """Rotation and translation taking ``mobile`` onto ``target``.

    Returns ``(rotation, translation)`` such that ``mobile @ rotation + translation``
    is the least-squares superposition.  Reflections are excluded.
    """
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mobile.shape != target.shape or mobile.ndim != 2 or mobile.shape[1] != 3:
        raise ValueError(f"expected matching (N, 3) arrays, got {mobile.shape} and {target.shape}")
    mu_m = mobile.mean(axis=0)
    mu_t = target.mean(axis=0)
    cov = (mobile - mu_m).T @ (target - mu_t)
    u, _, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = u @ np.diag([1.0, 1.0, d]) @ vt
    translation = mu_t - mu_m @ rotation
    return rotation, translation


def superpose(mobile: np.ndarray, target: np.ndarray, subset=None) -> np.ndarray:
    """Return ``mobile`` superposed onto ``target``, fitting on ``subset`` if given."""
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if subset is None:
        rotation, translation = kabsch(mobile, target)
    else:
        rotation, translation = kabsch(mobile[subset], target[subset])
    return mobile @ rotation + translation


def rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """RMSD between two point sets already in a common frame."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return float(np.sqrt(np.mean(np.sum((a - b) ** 2, axis=-1))))


def kabsch_rmsd(mobile: np.ndarray, target: np.ndarray) -> float:
    """RMSD after optimal rigid superposition."""
    return rmsd(superpose(mobile, target), target)


def d0(length: int) -> float:
    """TM-score normalisation ``d0`` (Zhang & Skolnick 2004), floored at 0.5 A."""
    if length <= 15:
        return 0.5
    return max(1.24 * (length - 15) ** (1.0 / 3.0) - 1.8, 0.5)


def tm_score(mobile: np.ndarray, target: np.ndarray, norm_length: int | None = None,
             max_iter: int = 20) -> float:
    """TM-score for a fixed one-to-one correspondence.

    Implements the iterative-extension search of the TM-score program: seed
    fragments of decreasing length are superposed, the superposition is refined
    on the subset of residues closer than a growing cutoff, and the best score
    over all seeds and iterations is returned.

    Parameters
    ----------
    mobile, target:
        ``(L, 3)`` CA coordinates in correspondence.
    norm_length:
        Length used in the ``d0`` normalisation, defaulting to ``L``.  Set it to
        the reference structure length when scoring a partial alignment.
    """
    mobile = np.asarray(mobile, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if mobile.shape != target.shape:
        raise ValueError(f"shape mismatch: {mobile.shape} vs {target.shape}")
    length = mobile.shape[0]
    if length < 3:
        raise ValueError("TM-score needs at least 3 residues")
    norm = int(norm_length or length)
    scale = d0(norm)

    def score_of(moved):
        dist = np.linalg.norm(moved - target, axis=1)
        return float(np.sum(1.0 / (1.0 + (dist / scale) ** 2)) / norm), dist

    best = 0.0
    seed_lengths = []
    seed = length
    while seed >= 4:
        seed_lengths.append(seed)
        seed //= 2
    if not seed_lengths:
        seed_lengths = [length]

    for seed_len in seed_lengths:
        for start in range(0, length - seed_len + 1):
            subset = np.arange(start, start + seed_len)
            cutoff = scale
            for _ in range(max_iter):
                if subset.size < 3:
                    break
                moved = superpose(mobile, target, subset)
                value, dist = score_of(moved)
                best = max(best, value)
                selected = np.flatnonzero(dist < cutoff)
                grow = cutoff
                while selected.size < 3 and grow < 20.0:
                    grow += 0.5
                    selected = np.flatnonzero(dist < grow)
                if np.array_equal(selected, subset):
                    break
                subset = selected
                cutoff = max(scale, cutoff) + 0.5
    return best


def tm_align(coords_a: np.ndarray, seq_a: str, coords_b: np.ndarray, seq_b: str) -> dict:
    """TM-align two CA traces whose residue correspondence is unknown.

    Requires ``tmtools``.  Returns both length-normalised TM-scores, the RMSD of
    the alignment, and ``tm_score`` - the larger of the two normalisations,
    which is what MaxCluster reports and what the diversity metric clusters on.
    """
    tmtools = require_module("tmtools", "tmtools")
    coords_a = np.ascontiguousarray(coords_a, dtype=np.float64)
    coords_b = np.ascontiguousarray(coords_b, dtype=np.float64)
    if len(seq_a) != coords_a.shape[0] or len(seq_b) != coords_b.shape[0]:
        raise ValueError("sequence length must match the number of CA coordinates")
    result = tmtools.tm_align(coords_a, coords_b, seq_a, seq_b)
    chain1 = float(result.tm_norm_chain1)
    chain2 = float(result.tm_norm_chain2)
    return {
        "tm_norm_chain1": chain1,
        "tm_norm_chain2": chain2,
        "tm_score": max(chain1, chain2),
        "rmsd": float(result.rmsd),
    }


def tm_align_available() -> bool:
    try:
        require_module("tmtools", "tmtools")
    except ToolUnavailable:
        return False
    return True
