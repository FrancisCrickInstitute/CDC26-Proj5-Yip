"""Geometric distributions of generated structures (paper appendix A.6).

Two comparisons are reported in the paper: the distribution of common chemical
bond lengths in generated ligands against the ground-truth bond lengths of the
training set (Figure S3), and Ramachandran plots of generated proteins against
natural ones (Figure S4).  Both are distributional, so this module returns the
raw per-bond and per-residue values plus summary divergences rather than a
single scalar.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from atomflow_eval import io

#: Bond orders as written by RDKit for unsanitized CCD-derived SDFs.
_ORDER_NAME = {1.0: "SINGLE", 1.5: "AROMATIC", 2.0: "DOUBLE", 3.0: "TRIPLE"}


def bond_key(atom_a: str, atom_b: str, order: float) -> str:
    """Canonical label for a bond type, e.g. ``'C-N SINGLE'``."""
    first, second = sorted((atom_a.upper(), atom_b.upper()))
    return f"{first}-{second} {_ORDER_NAME.get(float(order), 'OTHER')}"


def bond_lengths(mol, conf_id: int = -1, heavy_only: bool = True) -> dict:
    """Bond lengths of one conformer, grouped by :func:`bond_key`."""
    coords = io.ligand_coords(mol, conf_id)
    out: dict = defaultdict(list)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtom(), bond.GetEndAtom()
        if heavy_only and (i.GetAtomicNum() == 1 or j.GetAtomicNum() == 1):
            continue
        key = bond_key(i.GetSymbol(), j.GetSymbol(), bond.GetBondTypeAsDouble())
        out[key].append(float(np.linalg.norm(coords[i.GetIdx()] - coords[j.GetIdx()])))
    return dict(out)


def bond_length_distribution(mols, conf_id: int = -1, heavy_only: bool = True) -> dict:
    """Pooled bond lengths over many molecules, grouped by bond type."""
    pooled: dict = defaultdict(list)
    for mol in mols:
        for key, values in bond_lengths(mol, conf_id, heavy_only).items():
            pooled[key].extend(values)
    return {key: np.asarray(values, dtype=np.float64) for key, values in pooled.items()}


def bond_angles(mol, conf_id: int = -1, heavy_only: bool = True) -> dict:
    """Bond angles in degrees, grouped by the central-atom triple label."""
    coords = io.ligand_coords(mol, conf_id)
    out: dict = defaultdict(list)
    for atom in mol.GetAtoms():
        if heavy_only and atom.GetAtomicNum() == 1:
            continue
        neighbours = [n for n in atom.GetNeighbors()
                      if not (heavy_only and n.GetAtomicNum() == 1)]
        for a in range(len(neighbours)):
            for b in range(a + 1, len(neighbours)):
                i, j = neighbours[a].GetIdx(), neighbours[b].GetIdx()
                angle = _angle(coords[i], coords[atom.GetIdx()], coords[j])
                ends = sorted((neighbours[a].GetSymbol(), neighbours[b].GetSymbol()))
                out[f"{ends[0]}-{atom.GetSymbol()}-{ends[1]}"].append(angle)
    return dict(out)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Angle a-b-c in degrees."""
    v1 = a - b
    v2 = c - b
    cosine = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def dihedral(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Dihedral angle p0-p1-p2-p3 in degrees, in (-180, 180]."""
    b0 = np.asarray(p0, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b1 = np.asarray(p2, dtype=np.float64) - np.asarray(p1, dtype=np.float64)
    b2 = np.asarray(p3, dtype=np.float64) - np.asarray(p2, dtype=np.float64)
    b1 = b1 / np.linalg.norm(b1)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = float(np.dot(v, w))
    y = float(np.dot(np.cross(b1, v), w))
    return float(np.degrees(np.arctan2(y, x)))


def peptide_bond_lengths(bb: "io.Backbone", max_gap: float = 2.0) -> np.ndarray:
    """C(i)-N(i+1) distances for consecutive residues within the same chain."""
    if len(bb) < 2:
        return np.zeros(0)
    same_chain = bb.chain_id[:-1] == bb.chain_id[1:]
    dist = np.linalg.norm(bb.c[:-1] - bb.n[1:], axis=1)
    return dist[same_chain & (dist < max_gap * 5)]


def chain_breaks(bb: "io.Backbone", max_bond: float = 2.0) -> np.ndarray:
    """Boolean mask over residue pairs ``i, i+1`` that are *not* peptide-bonded."""
    if len(bb) < 2:
        return np.zeros(0, dtype=bool)
    same_chain = bb.chain_id[:-1] == bb.chain_id[1:]
    bonded = np.linalg.norm(bb.c[:-1] - bb.n[1:], axis=1) < max_bond
    return ~(same_chain & bonded)


def backbone_torsions(bb: "io.Backbone", max_bond: float = 2.0):
    """Backbone ``phi`` and ``psi`` in degrees, NaN across chain breaks.

    ``phi[i]`` needs ``C(i-1)`` and ``psi[i]`` needs ``N(i+1)``, so the first and
    last residue of every segment are NaN by construction.
    """
    length = len(bb)
    phi = np.full(length, np.nan)
    psi = np.full(length, np.nan)
    broken = chain_breaks(bb, max_bond)
    for i in range(length):
        if i > 0 and not broken[i - 1]:
            phi[i] = dihedral(bb.c[i - 1], bb.n[i], bb.ca[i], bb.c[i])
        if i < length - 1 and not broken[i]:
            psi[i] = dihedral(bb.n[i], bb.ca[i], bb.c[i], bb.n[i + 1])
    return phi, psi


def ramachandran(paths_or_structures) -> tuple:
    """Pooled ``(phi, psi)`` over structures, with NaNs removed."""
    phis, psis = [], []
    for item in paths_or_structures:
        structure = item if isinstance(item, io.Structure) else io.load_structure(item)
        phi, psi = backbone_torsions(io.backbone(structure))
        valid = np.isfinite(phi) & np.isfinite(psi)
        phis.append(phi[valid])
        psis.append(psi[valid])
    if not phis:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(phis), np.concatenate(psis)


def ramachandran_histogram(phi: np.ndarray, psi: np.ndarray, bins: int = 36) -> np.ndarray:
    """Normalised 2D histogram of ``(phi, psi)`` on ``[-180, 180]^2``."""
    hist, _, _ = np.histogram2d(np.asarray(phi), np.asarray(psi), bins=bins,
                                range=[[-180, 180], [-180, 180]])
    total = hist.sum()
    return hist / total if total else hist


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence (base 2) between two normalised histograms."""
    p = np.asarray(p, dtype=np.float64).ravel()
    q = np.asarray(q, dtype=np.float64).ravel()
    if p.shape != q.shape:
        raise ValueError(f"histogram shape mismatch: {p.shape} vs {q.shape}")
    p = p / p.sum() if p.sum() else p
    q = q / q.sum() if q.sum() else q
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def compare_bond_lengths(generated: dict, reference: dict, min_count: int = 10):
    """Per-bond-type comparison of generated against reference bond lengths.

    Returns a frame with the mean, standard deviation and sample count of each
    distribution plus the 1-Wasserstein distance between them, restricted to bond
    types with at least ``min_count`` observations on both sides.
    """
    import pandas as pd
    from scipy.stats import wasserstein_distance

    rows = []
    for key in sorted(set(generated) & set(reference)):
        gen = np.asarray(generated[key], dtype=np.float64)
        ref = np.asarray(reference[key], dtype=np.float64)
        if gen.size < min_count or ref.size < min_count:
            continue
        rows.append({
            "bond": key,
            "n_generated": int(gen.size),
            "n_reference": int(ref.size),
            "mean_generated": float(gen.mean()),
            "mean_reference": float(ref.mean()),
            "std_generated": float(gen.std(ddof=1)) if gen.size > 1 else 0.0,
            "std_reference": float(ref.std(ddof=1)) if ref.size > 1 else 0.0,
            "wasserstein": float(wasserstein_distance(gen, ref)),
        })
    return pd.DataFrame(rows)
