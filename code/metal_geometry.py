"""Coordination-geometry classification by continuous shape measure (CShM).

Given a metal and its donor positions, answer: which ideal polyhedron is this,
and how far from ideal? Used in the clean/prepare stage so the geometry label
is a curated fact, not something the featuriser re-derives.

CShM(Q, P) = min over rotations R and donor permutations p of
    100 * sum_i |q_i - R p(P)_i|^2 / sum_i |q_i|^2
on unit-normalised, centred direction vectors. 0 = ideal; <2 is conventionally
"essentially that shape"; >10 is a different shape.
"""
import itertools
import numpy as np

IDEAL = {
    4: {
        "tetrahedral":        [(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1)],
        "square_planar":      [(1,0,0), (0,1,0), (-1,0,0), (0,-1,0)],
        "seesaw":             [(1,0,0), (-1,0,0), (0,1,0), (0,0,1)],
    },
    5: {
        "trigonal_bipyramidal": [(0,0,1), (0,0,-1), (1,0,0), (-0.5,0.866,0), (-0.5,-0.866,0)],
        "square_pyramidal":     [(0,0,1), (1,0,0), (0,1,0), (-1,0,0), (0,-1,0)],
    },
    6: {
        "octahedral":         [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)],
        "trigonal_prismatic": [(1,0,0.7), (-0.5,0.866,0.7), (-0.5,-0.866,0.7),
                               (1,0,-0.7), (-0.5,0.866,-0.7), (-0.5,-0.866,-0.7)],
    },
    7: {
        "pentagonal_bipyramidal": [(0.000,0.000,1.000), (0.000,0.000,-1.000), (1.000,0.000,0.000), (0.309,0.951,0.000), (-0.809,0.588,0.000), (-0.809,-0.588,0.000), (0.309,-0.951,0.000)],
        "capped_octahedral": [(1.000,0.000,0.000), (-1.000,0.000,0.000), (0.000,1.000,0.000), (0.000,-1.000,0.000), (0.000,0.000,1.000), (0.000,0.000,-1.000), (0.577,0.577,0.577)],
        "capped_trigonal_prismatic": [(1.000,0.000,0.700), (-0.500,0.866,0.700), (-0.500,-0.866,0.700), (1.000,0.000,-0.700), (-0.500,0.866,-0.700), (-0.500,-0.866,-0.700), (1.300,0.000,0.000)],
    },
    8: {
        "square_antiprismatic": [(1.000,0.000,0.700), (0.000,1.000,0.700), (-1.000,0.000,0.700), (-0.000,-1.000,0.700), (0.707,0.707,-0.700), (-0.707,0.707,-0.700), (-0.707,-0.707,-0.700), (0.707,-0.707,-0.700)],
        "cubic": [(1.000,1.000,1.000), (1.000,1.000,-1.000), (1.000,-1.000,1.000), (1.000,-1.000,-1.000), (-1.000,1.000,1.000), (-1.000,1.000,-1.000), (-1.000,-1.000,1.000), (-1.000,-1.000,-1.000)],
        "hexagonal_bipyramidal": [(0.000,0.000,1.000), (0.000,0.000,-1.000), (1.000,0.000,0.000), (0.500,0.866,0.000), (-0.500,0.866,0.000), (-1.000,0.000,0.000), (-0.500,-0.866,0.000), (0.500,-0.866,0.000)],
        "dodecahedral": [(0.000,0.600,1.000), (0.000,-0.600,1.000), (0.000,0.600,-1.000), (0.000,-0.600,-1.000), (0.600,0.000,-1.000), (-0.600,0.000,-1.000), (1.000,0.000,0.600), (-1.000,0.000,0.600)],
    },
    3: {
        "trigonal_planar":    [(1,0,0), (-0.5,0.866,0), (-0.5,-0.866,0)],
        "trigonal_pyramidal": [(0.943,0,0.333), (-0.471,0.816,0.333), (-0.471,-0.816,0.333)],
    },
    2: {"linear": [(0,0,1), (0,0,-1)], "bent": [(0.866,0,0.5), (-0.866,0,0.5)]},
}


def _unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1, n)


def _kabsch_rmsd2(A, B):
    """Min sum |a_i - R b_i|^2 over rotations R (both centred at origin)."""
    U, S, Vt = np.linalg.svd(B.T @ A)
    d = np.sign(np.linalg.det(U @ Vt))
    S = S.copy(); S[-1] *= d
    return max(float((A*A).sum() + (B*B).sum() - 2*S.sum()), 0.0)


def cshm(donor_xyz, metal_xyz, ideal):
    """Continuous shape measure of donors around metal vs one ideal polyhedron."""
    Q = _unit(np.asarray(donor_xyz, float) - np.asarray(metal_xyz, float))
    P = _unit(np.asarray(ideal, float))
    denom = float((Q*Q).sum())
    best = min(_kabsch_rmsd2(Q, P[list(perm)])
               for perm in itertools.permutations(range(len(P))))
    return 100.0 * best / denom


def classify(donor_xyz, metal_xyz):
    """Return (best_shape, cshm, {shape: cshm}) for the donor set's size."""
    cn = len(donor_xyz)
    if cn not in IDEAL:
        return (f"CN{cn}_unsupported", float("nan"), {})
    scores = {name: cshm(donor_xyz, metal_xyz, ref) for name, ref in IDEAL[cn].items()}
    best = min(scores, key=scores.get)
    return best, scores[best], scores


def donor_angles(donor_xyz, metal_xyz):
    """All L-M-L angles in degrees, sorted."""
    V = _unit(np.asarray(donor_xyz, float) - np.asarray(metal_xyz, float))
    return sorted(float(np.degrees(np.arccos(np.clip(V[i] @ V[j], -1, 1))))
                  for i, j in itertools.combinations(range(len(V)), 2))
