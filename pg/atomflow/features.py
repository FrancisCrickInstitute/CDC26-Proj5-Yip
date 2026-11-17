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

# --------------------------------------------------------------------- coordination
# Metal-ligand bonds are not covalent, but the CCD writes them as ordinary SINGLE bonds
# (measured: haem Fe-N arrives as SINGLE, 1.93-2.06 A, with the Fe at formal charge 0).
# Feeding that through the covalent channel tells the model a 1.9 A dative interaction is
# the same kind of object as a C-C bond. Coordination therefore gets its own channels,
# typed by the donor element, and the covalent block is left as "no bond" for those pairs.
METALS = {
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Al", "Ga", "In", "Tl",
    "Sn", "Pb", "Bi", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "La", "Ce", "Pr", "Nd",
    "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Th", "U",
}
TRANSITION_METALS = {
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd",
    "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
}
HALIDES = {"F", "Cl", "Br", "I"}

#: donor classes for a coordination bond. "C" is kept deliberately separate: a metal-carbon
#: bond is what defines Tier A, and the model must never be taught that it cannot happen.
DONOR_CLASSES = ["N", "O", "S", "P", "halide", "C", "other"]
#: coordination block layout: one channel per donor class, then metal-metal, then a flag
#: marking the bond as part of a pi-haptic (eta^n) system.
COORD_MM_IDX = len(DONOR_CLASSES)             # metal-metal (clusters: Fe-S, Fe-Fe)
COORD_HAPTIC_IDX = len(DONOR_CLASSES) + 1
N_COORD = len(DONOR_CLASSES) + 2

#: elements allowed in a perceived aromatic ring
AROM_RING_ELEMENTS = {"C", "N", "O", "S", "P", "B", "Se", "As"}


def is_metal(symbol: str) -> bool:
    return symbol in METALS


def donor_class(symbol: str) -> str:
    if symbol in ("N", "O", "S", "P", "C"):
        return symbol
    if symbol in HALIDES:
        return "halide"
    return "other"

# Relative-position bins for residue pairs, |i - j| clipped to +-32 (Shaw et al. / AF2).
REL_POS_CLIP = 32
N_REL_POS = 2 * REL_POS_CLIP + 2              # + "different chain"

#: token-level feature width (ligand block + metal flags + 2 type flags)
#: metal flags: is_metal, is_transition_metal, coordination number one-hot.
#: The element one-hot already identifies the metal; these make "this token is a metal
#: centre with n donors" linearly available instead of something the network must infer.
N_METAL_FEAT = 2 + len(DEGREES)
LIG_FEAT_DIM = (N_ELEM + len(CHIRALITY) + 1 + len(DEGREES) + len(CHARGES) + len(VALENCES)
                + len(NUM_HS) + len(RADICALS) + len(HYBRID) + 1 + len(RING_SIZES)
                + N_METAL_FEAT)
TOKEN_FEAT_DIM = LIG_FEAT_DIM + 2
PAIR_FEAT_DIM = N_BOND + N_COORD + N_REL_POS + 1

#: bump when the feature layout changes, so stale .npz caches are never silently reused
#: with the wrong dimensions.
#: v3 (2026-11-12): added the haptic coordination channel and geometric aromaticity
#: perception. MEASURED before the change: not one ligand in 1848 sampled across all four
#: metal tiers and PDBbind carried an aromatic flag, because MolFromMolFile(sanitize=False)
#: never runs aromaticity perception -- so the aromatic token feature and the AROMATIC
#: bond channel were dead, always zero, while 82-86% of Tier A / Tier C / PDBbind ligands
#: have a geometrically detectable planar aromatic ring. Separately, 53% of Tier A ligands
#: are eta^n-coordinated and were being rendered as N independent M-C sigma bonds.
FEATURE_VERSION = 3


def _onehot(value, choices) -> np.ndarray:
    v = np.zeros(len(choices), dtype=np.float32)
    try:
        v[choices.index(value)] = 1.0
    except ValueError:
        pass
    return v


# --------------------------------------------------------------- perception helpers
def _covalent_neighbours(mol: Chem.Mol) -> list[list[int]]:
    """Neighbour lists over NON-metal bonds only.

    Metal bonds are excluded on purpose: an eta^6-arene carbon is bonded to two ring
    carbons, possibly a substituent, and the metal. Counting the metal would push it to
    four "covalent" neighbours and disqualify the ring from aromatic perception, which is
    exactly backwards for the organometallic ligands this is meant to serve.
    """
    nbrs: list[list[int]] = [[] for _ in range(mol.GetNumAtoms())]
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if is_metal(mol.GetAtomWithIdx(i).GetSymbol()):
            continue
        if is_metal(mol.GetAtomWithIdx(j).GetSymbol()):
            continue
        nbrs[i].append(j)
        nbrs[j].append(i)
    return nbrs


def haptic_pairs(mol: Chem.Mol) -> set[tuple[int, int]]:
    """Metal-ligand bonds belonging to a pi-haptic (eta^n) system.

    A metal bound to two ligand atoms that are themselves covalently bonded is coordinating
    the pi system, not forming two independent sigma bonds: eta^5-Cp, eta^6-arene,
    eta^2-alkene, eta^3-allyl. Without this distinction an eta^5-Cp is indistinguishable
    from five separate M-C sigma bonds, which is the single commonest motif in Tier A.

    Returns unordered (i, j) pairs with i < j. Derived from bonds already present in the
    .sdf -- no geometric bond perception is involved.
    """
    nbrs = _covalent_neighbours(mol)
    metal_partners: dict[int, list[int]] = {}
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        mi = is_metal(mol.GetAtomWithIdx(i).GetSymbol())
        mj = is_metal(mol.GetAtomWithIdx(j).GetSymbol())
        if mi == mj:                            # both metals, or neither
            continue
        m, lig = (i, j) if mi else (j, i)
        metal_partners.setdefault(m, []).append(lig)

    out: set[tuple[int, int]] = set()
    for m, ligs in metal_partners.items():
        for a in range(len(ligs)):
            for b_ in range(a + 1, len(ligs)):
                u, v = ligs[a], ligs[b_]
                if v in nbrs[u]:                # the two donors are bonded to each other
                    out.add((min(m, u), max(m, u)))
                    out.add((min(m, v), max(m, v)))
    return out


def _ring_is_planar(pos: np.ndarray, ring: list[int], max_dev: float = 0.12) -> bool:
    """Is every ring atom within `max_dev` A of the plane of the first three?"""
    if len(ring) < 4:
        return True
    p0, p1, p2 = pos[ring[0]], pos[ring[1]], pos[ring[2]]
    nrm = np.cross(p1 - p0, p2 - p0)
    mag = float(np.linalg.norm(nrm))
    if mag < 1e-5:                              # first three atoms are collinear
        return False
    for k in ring[3:]:
        if abs(float(np.dot(nrm, pos[k] - p0))) / mag > max_dev:
            return False
    return True


def perceive_aromatic_rings(mol: Chem.Mol, pos: np.ndarray
                            ) -> tuple[set[int], set[tuple[int, int]]]:
    """Planar sp2 5- and 6-rings read off the 3D coordinates.

    The ligands are loaded with `MolFromMolFile(sanitize=False)` because sanitisation fails
    on metal complexes, which means RDKit never perceives aromaticity: measured over 1848
    ligands, `GetIsAromatic()` was False for every atom of every one of them, so the
    aromatic token feature and the AROMATIC bond channel were constant zero. Geometry still
    carries the information -- a Cp ring, a porphyrin, a His imidazole and a phenyl are all
    flat -- so it is recovered here instead: chordless 5-/6-cycles over non-metal bonds,
    planar within 0.12 A, excluding sp3 atoms and quinone-like rings.

    Returns (aromatic atom indices, aromatic bond pairs with i < j).
    """
    n = mol.GetNumAtoms()
    if n == 0 or pos is None or len(pos) != n:
        return set(), set()
    nbrs = _covalent_neighbours(mol)
    # only sp2-capable ring elements with 2-3 covalent neighbours can sit in an aromatic ring
    ok = [i for i in range(n)
          if mol.GetAtomWithIdx(i).GetSymbol() in AROM_RING_ELEMENTS
          and 2 <= len(nbrs[i]) <= 3]
    ok_set = set(ok)

    arom_atoms: set[int] = set()
    arom_bonds: set[tuple[int, int]] = set()
    seen: set[frozenset[int]] = set()

    for start in sorted(ok):
        # DFS for cycles in which `start` is the smallest index, so each ring is found once
        stack: list[tuple[int, list[int]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            for nxt in nbrs[curr]:
                if nxt not in ok_set:
                    continue
                if nxt == start and len(path) in (5, 6):
                    key = frozenset(path)
                    if key in seen:
                        continue
                    seen.add(key)
                    # chordless: every ring atom has exactly two neighbours inside the ring
                    if sum(sum(1 for w in nbrs[u] if w in key) for u in path) != 2 * len(path):
                        continue
                    if not _ring_is_planar(pos, path):
                        continue
                    # quinone / cyclic imide: two or more exocyclic C=O
                    exo = 0
                    for k in path:
                        if mol.GetAtomWithIdx(k).GetSymbol() != "C":
                            continue
                        for w in nbrs[k]:
                            if (w not in key and mol.GetAtomWithIdx(w).GetSymbol() == "O"
                                    and len(nbrs[w]) == 1
                                    and float(np.linalg.norm(pos[k] - pos[w])) < 1.28):
                                exo += 1
                    if exo >= 2:
                        continue
                    arom_atoms.update(path)
                    for r in range(len(path)):
                        u, v = path[r], path[(r + 1) % len(path)]
                        arom_bonds.add((min(u, v), max(u, v)))
                elif nxt > start and nxt not in path and len(path) < 6:
                    stack.append((nxt, path + [nxt]))
    return arom_atoms, arom_bonds


def ligand_token_features(mol: Chem.Mol,
                          aromatic_atoms: set[int] | None = None) -> np.ndarray:
    """(n_atoms, TOKEN_FEAT_DIM) features for an unsanitised ligand mol.

    `aromatic_atoms` comes from `perceive_aromatic_rings`; without it the aromaticity
    feature falls back to RDKit's flag, which on an unsanitised mol is always False.
    """
    Chem.FastFindRings(mol)  # ring membership without sanitisation
    ri = mol.GetRingInfo()
    arom = aromatic_atoms or set()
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
        # coordination number = bonds to this atom that are metal-ligand bonds
        n_coord = sum(1 for b in a.GetBonds()
                      if is_metal(sym) or is_metal(b.GetOtherAtom(a).GetSymbol()))
        rows.append(np.concatenate([
            el,
            _onehot(a.GetChiralTag(), CHIRALITY),
            np.array([float(a.GetIsAromatic() or a.GetIdx() in arom)], dtype=np.float32),
            _onehot(a.GetDegree(), DEGREES),
            _onehot(a.GetFormalCharge(), CHARGES),
            _onehot(int(valence), VALENCES),
            _onehot(int(n_h), NUM_HS),
            _onehot(a.GetNumRadicalElectrons(), RADICALS),
            _onehot(a.GetHybridization(), HYBRID),
            np.array([float(a.IsInRing())], dtype=np.float32),
            _onehot(size, RING_SIZES),
            np.array([float(is_metal(sym)),
                      float(sym in TRANSITION_METALS)], dtype=np.float32),
            _onehot(min(n_coord, DEGREES[-1]), DEGREES),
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


def ligand_bond_features(mol: Chem.Mol,
                         aromatic_bonds: set[tuple[int, int]] | None = None,
                         haptic: set[tuple[int, int]] | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Covalent and coordination adjacencies, kept in separate blocks.

    Returns
      bond_feat  (n, n, N_BOND)   one-hot covalent bond type, 'no bond' channel last
      coord_feat (n, n, N_COORD)  one-hot coordination, typed by the DONOR element, plus a
                                  metal-metal channel and a pi-haptic flag; all zero where
                                  there is no metal bond

    A bond involving a metal is routed to `coord_feat` and left as "no bond" in `bond_feat`,
    because the CCD's SINGLE label on an Fe-N dative interaction is not chemically true and
    the two should not share a representation.

    `aromatic_bonds` (from `perceive_aromatic_rings`) overrides the .sdf's Kekule single and
    double labels with the AROMATIC channel, which is what sanitisation would have done had
    it been possible to run. `haptic` (from `haptic_pairs`) additionally flags a metal bond
    as part of an eta^n system, so an eta^5-Cp is no longer five unrelated M-C sigma bonds.
    """
    n = mol.GetNumAtoms()
    bond = np.zeros((n, n, N_BOND), dtype=np.float32)
    coord = np.zeros((n, n, N_COORD), dtype=np.float32)
    bond[:, :, -1] = 1.0
    arom = aromatic_bonds or set()
    hapt = haptic or set()
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        si = mol.GetAtomWithIdx(i).GetSymbol()
        sj = mol.GetAtomWithIdx(j).GetSymbol()
        mi, mj = is_metal(si), is_metal(sj)
        key = (min(i, j), max(i, j))
        if mi or mj:
            if mi and mj:                       # metal-metal, e.g. an Fe-S cluster core
                k = COORD_MM_IDX
            else:                               # type by the donor, the non-metal partner
                k = DONOR_CLASSES.index(donor_class(sj if mi else si))
            coord[i, j, k] = coord[j, i, k] = 1.0
            if key in hapt:                     # pi-haptic: eta^5-Cp, eta^6-arene, eta^2
                coord[i, j, COORD_HAPTIC_IDX] = coord[j, i, COORD_HAPTIC_IDX] = 1.0
            continue                            # stays "no bond" in the covalent block
        if key in arom:
            k = BOND_TYPES.index(Chem.BondType.AROMATIC)
        else:
            k = BOND_TYPES.index(b.GetBondType()) if b.GetBondType() in BOND_TYPES else 0
        bond[i, j, -1] = bond[j, i, -1] = 0.0
        bond[i, j, k] = bond[j, i, k] = 1.0
    return bond, coord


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
                           coord_feat: np.ndarray | None,
                           rel_pos: np.ndarray | None) -> np.ndarray:
    """Build the (N, N, PAIR_FEAT_DIM) pair tensor for a complex of N = n_lig + n_res tokens.

    Channel layout:
      [covalent bond | coordination (donor-typed) | relative position | cross-entity flag]

    Ligand-residue pairs still get only the cross flag: metal-protein coordination is NOT a
    known input, because the protein is what we are designing. It is supervised as an output
    instead -- see `model.AtomFlow.coord_head` and `flow.coordination_loss`.
    """
    n_res = 0 if rel_pos is None else rel_pos.shape[0]
    n = n_lig + n_res
    f = np.zeros((n, n, PAIR_FEAT_DIM), dtype=np.float32)
    off = 0
    if n_lig:
        f[:n_lig, :n_lig, off:off + N_BOND] = bond_feat
        f[:n_lig, :n_lig, off + N_BOND:off + N_BOND + N_COORD] = coord_feat
    off += N_BOND + N_COORD
    if n_res:
        f[n_lig:, n_lig:, off:off + N_REL_POS] = rel_pos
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
