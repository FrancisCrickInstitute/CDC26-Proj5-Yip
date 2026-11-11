"""Biotoken featurisation (paper sec. 4.2 / App. A.2).

A complex is a single sequence of N biotokens: N_m ligand atoms followed by N_p protein
residues. Both kinds share one feature tensor, so the network never branches on type.

Token features
  ligand atom : element, chirality, degree, formal charge, explicit valence, #H,
                #radical electrons, hybridisation, aromaticity, ring size
  residue     : none are known at design time (the sequence is what we design), so only
                the token-type flag is set.
Pair features
  ligand      : one-hot bond type (incl. "no bond")
  residue     : binned relative residue index (Shaw et al. relative position)
  cross       : a single "different entity" channel

Ligand mols come from the data package unsanitised (`MolFromMolFile(sanitize=False)`),
because sanitisation fails on many metal complexes. Ring info therefore has to be built
with FastFindRings, and valence/hybridisation may be unset -- handled below.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem

# Elements seen in the data package: organic set + the metals of the metal-ligand tiers.
ELEMENTS = [
    "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "B", "Si", "Se", "As",
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Al", "Ga", "In", "Tl",
    "Sn", "Pb", "Bi", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "La", "Ce", "Pr", "Nd",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Th", "U",
]
ELEMENT_IDX = {e: i for i, e in enumerate(ELEMENTS)}
N_ELEM = len(ELEMENTS) + 1  # + "other"

CHIRALITY = [Chem.ChiralType.CHI_UNSPECIFIED, Chem.ChiralType.CHI_TETRAHEDRAL_CW,
             Chem.ChiralType.CHI_TETRAHEDRAL_CCW, Chem.ChiralType.CHI_OTHER]
HYBRID = [Chem.HybridizationType.UNSPECIFIED, Chem.HybridizationType.S,
          Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3,
          Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2]
DEGREES = [0, 1, 2, 3, 4, 5, 6, 7, 8]        # metals reach high coordination numbers
CHARGES = [-3, -2, -1, 0, 1, 2, 3, 4]
VALENCES = [0, 1, 2, 3, 4, 5, 6, 7, 8]
NUM_HS = [0, 1, 2, 3, 4]
RADICALS = [0, 1, 2]
RING_SIZES = [0, 3, 4, 5, 6, 7, 8]           # 0 = not in a ring

BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE,
              Chem.BondType.AROMATIC, Chem.BondType.DATIVE]
N_BOND = len(BOND_TYPES) + 1                  # + "no bond"

# Relative-position bins for residue pairs, |i - j| clipped to +-32 (Shaw et al. / AF2).
REL_POS_CLIP = 32
N_REL_POS = 2 * REL_POS_CLIP + 2              # + "different chain"

#: token-level feature width (ligand block + 2 type flags)
LIG_FEAT_DIM = (N_ELEM + len(CHIRALITY) + 1 + len(DEGREES) + len(CHARGES) + len(VALENCES)
                + len(NUM_HS) + len(RADICALS) + len(HYBRID) + 1 + len(RING_SIZES))
TOKEN_FEAT_DIM = LIG_FEAT_DIM + 2
PAIR_FEAT_DIM = N_BOND + N_REL_POS + 1


def _onehot(value, choices) -> np.ndarray:
    v = np.zeros(len(choices), dtype=np.float32)
    try:
        v[choices.index(value)] = 1.0
    except ValueError:
        pass
    return v


def ligand_token_features(mol: Chem.Mol) -> np.ndarray:
    """(n_atoms, TOKEN_FEAT_DIM) features for an unsanitised ligand mol."""
    Chem.FastFindRings(mol)  # ring membership without sanitisation
    ri = mol.GetRingInfo()
    rows = []
    for a in mol.GetAtoms():
        sym = a.GetSymbol()
        el = np.zeros(N_ELEM, dtype=np.float32)
        el[ELEMENT_IDX.get(sym, len(ELEMENTS))] = 1.0
        try:
            valence = a.GetExplicitValence()
        except Exception:                       # unsanitised metals can raise
            valence = 0
        try:
            n_h = a.GetTotalNumHs()
        except Exception:
            n_h = 0
        size = 0
        for s in RING_SIZES[1:]:
            if ri.IsAtomInRingOfSize(a.GetIdx(), s):
                size = s
                break
        rows.append(np.concatenate([
            el,
            _onehot(a.GetChiralTag(), CHIRALITY),
            np.array([float(a.GetIsAromatic())], dtype=np.float32),
            _onehot(a.GetDegree(), DEGREES),
            _onehot(a.GetFormalCharge(), CHARGES),
            _onehot(int(valence), VALENCES),
            _onehot(int(n_h), NUM_HS),
            _onehot(a.GetNumRadicalElectrons(), RADICALS),
            _onehot(a.GetHybridization(), HYBRID),
            np.array([float(a.IsInRing())], dtype=np.float32),
            _onehot(size, RING_SIZES),
            np.array([1.0, 0.0], dtype=np.float32),   # type flag: ligand
        ]))
    if not rows:
        return np.zeros((0, TOKEN_FEAT_DIM), dtype=np.float32)
    return np.stack(rows)


def residue_token_features(n_res: int) -> np.ndarray:
    """(n_res, TOKEN_FEAT_DIM): residues carry only the token-type flag (paper App. A.2)."""
    f = np.zeros((n_res, TOKEN_FEAT_DIM), dtype=np.float32)
    f[:, -1] = 1.0
    return f


def ligand_bond_features(mol: Chem.Mol) -> np.ndarray:
    """(n_atoms, n_atoms, N_BOND) one-hot bond-type adjacency ('no bond' channel last)."""
    n = mol.GetNumAtoms()
    f = np.zeros((n, n, N_BOND), dtype=np.float32)
    f[:, :, -1] = 1.0
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        k = BOND_TYPES.index(b.GetBondType()) if b.GetBondType() in BOND_TYPES else 0
        f[i, j, -1] = f[j, i, -1] = 0.0
        f[i, j, k] = f[j, i, k] = 1.0
    return f


def relative_position_features(res_index: np.ndarray, chain_index: np.ndarray) -> np.ndarray:
    """(n_res, n_res, N_REL_POS): binned residue-index offset, with a different-chain bin."""
    n = len(res_index)
    d = np.clip(res_index[:, None] - res_index[None, :], -REL_POS_CLIP, REL_POS_CLIP)
    idx = (d + REL_POS_CLIP).astype(np.int64)
    diff_chain = chain_index[:, None] != chain_index[None, :]
    idx[diff_chain] = N_REL_POS - 1
    f = np.zeros((n, n, N_REL_POS), dtype=np.float32)
    np.put_along_axis(f, idx[:, :, None], 1.0, axis=2)
    return f


def assemble_pair_features(n_lig: int, bond_feat: np.ndarray | None,
                           rel_pos: np.ndarray | None) -> np.ndarray:
    """Build the (N, N, PAIR_FEAT_DIM) pair tensor for a complex of N = n_lig + n_res tokens.

    Channel layout: [bond one-hot | relative position one-hot | cross-entity flag].
    Ligand-residue pairs get only the cross flag.
    """
    n_res = 0 if rel_pos is None else rel_pos.shape[0]
    n = n_lig + n_res
    f = np.zeros((n, n, PAIR_FEAT_DIM), dtype=np.float32)
    if n_lig:
        f[:n_lig, :n_lig, :N_BOND] = bond_feat
    if n_res:
        f[n_lig:, n_lig:, N_BOND:N_BOND + N_REL_POS] = rel_pos
    if n_lig and n_res:
        f[:n_lig, n_lig:, -1] = 1.0
        f[n_lig:, :n_lig, -1] = 1.0
    return f


def atom_frame_triplets(mol: Chem.Mol) -> np.ndarray:
    """(n_atoms, 3) index triplets (u, x, v) defining each atom's frame (paper App. A.2).

    Atoms are ranked canonically (order-independent), then for an atom x with degree >= 2 the
    lexicographically smallest neighbour pair (u, v) by that rank is used; for degree 1 the
    single neighbour u and one of u's other neighbours; isolated atoms get a degenerate triplet
    (identity rotation), which the FAPE loss still handles because translations dominate.
    """
    n = mol.GetNumAtoms()
    try:
        rank = np.array(Chem.CanonicalRankAtoms(mol, breakTies=True), dtype=np.int64)
    except Exception:
        rank = np.arange(n, dtype=np.int64)
    nbrs = [sorted((a.GetIdx() for a in mol.GetAtomWithIdx(i).GetNeighbors()),
                   key=lambda j: rank[j]) for i in range(n)]
    out = np.zeros((n, 3), dtype=np.int64)
    for i in range(n):
        nb = nbrs[i]
        if len(nb) >= 2:
            out[i] = (nb[0], i, nb[1])
        elif len(nb) == 1:
            u = nb[0]
            second = [j for j in nbrs[u] if j != i]
            out[i] = (u, i, second[0]) if second else (i, i, i)
        else:
            out[i] = (i, i, i)
    return out
