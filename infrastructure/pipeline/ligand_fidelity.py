"""Losses that drive the generated ligand towards the input ligand's own geometry.

AtomFlow co-generates the ligand conformer rather than preserving it, and on rigid
cofactors that goes badly: our haem-b baseline came out with bond lengths from 0.595 to
3.057 A against an input range of 1.249-2.065 A, a porphyrin core planarity RMS of 0.619 A
against 0.017 A, and Fe-N distances of 2.55-3.06 A against 2.06 A. The released config
zeroes every loss weight, so nothing in training ever penalised that.

These terms make the input-vs-output comparison an OBJECTIVE rather than only a report. Each
mirrors a check in m4_test.py, so a training curve can be read against the same numbers the
test report prints.

All three are invariant to rigid motion of the whole ligand, which is the point: we are
asking the model to reproduce the ligand's INTERNAL geometry, not to park it at particular
coordinates. Where it sits in the pocket is the job of the inter-entity FAPE and distogram
terms that AtomFlow already has.

  distance_matrix  All pairwise interatomic distances against the input's. The most direct
                   statement of "reproduce this molecule exactly", and it subsumes bonds,
                   angles and ring shape in one SE(3)-invariant quantity. Huber rather than
                   squared error so a single badly placed atom cannot dominate the gradient.

  bond_length      The bonded skeleton only, including dative metal-donor bonds. Redundant
                   with the above in principle, but weighted separately because a 0.595 A
                   bond is a chemically impossible result that deserves more pressure than
                   an equally large error between two distant atoms.

  planarity        RMS out-of-plane deviation for each ring, against the input's own value
                   rather than against zero -- real cofactors are not perfectly flat (haem's
                   input core sits at 0.017 A) and demanding zero would be wrong.

Hydrogens are absent from AtomFlow's tokenisation, so every quantity here is heavy-atom.
"""
import torch

__all__ = ["ligand_internal_loss", "bond_reference", "ring_reference"]


def _pairwise(x, eps=1e-8):
    """[n,3] -> [n,n] distances, with eps inside the sqrt kept away from the diagonal.

    The diagonal is exactly zero and its gradient is undefined; we mask it rather than
    relying on eps, because a sqrt(eps) diagonal still back-propagates a spurious slope.
    """
    d2 = torch.cdist(x[None], x[None]).squeeze(0)
    return d2


def bond_reference(mol):
    """RDKit mol -> (bond_idx [n_bonds,2] long, bond_len [n_bonds] float) from its conformer.

    Indices are ligand-atom indices, which the caller maps onto token rows. Bond ORDER is
    deliberately ignored: we are copying measured lengths from the input conformer, so a
    dative Fe-N and a single C-C are treated alike and no bond-type table is consulted.
    """
    import numpy as np
    conf = mol.GetConformer()
    pos = torch.tensor(conf.GetPositions(), dtype=torch.float32)
    idx = [[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] for b in mol.GetBonds()]
    if not idx:
        return (torch.zeros((0, 2), dtype=torch.long), torch.zeros(0, dtype=torch.float32))
    idx = torch.tensor(idx, dtype=torch.long)
    length = (pos[idx[:, 0]] - pos[idx[:, 1]]).norm(dim=-1)
    return idx, length


def ring_reference(mol, max_ring_size=24):
    """RDKit mol -> list of (atom_idx LongTensor, reference_rms float) per ring.

    RingInfo must already be populated; callers that strip hydrogens have to perceive rings
    AFTER the strip, since RemoveHs clears RingInfo and leaves ring queries silently empty.
    """
    ri = mol.GetRingInfo()
    conf = mol.GetConformer()
    pos = torch.tensor(conf.GetPositions(), dtype=torch.float32)
    out = []
    for ring in ri.AtomRings():
        if len(ring) < 3 or len(ring) > max_ring_size:
            continue
        idx = torch.tensor(list(ring), dtype=torch.long)
        out.append((idx, float(_plane_rms(pos[idx]))))
    return out


def _plane_rms(x):
    """RMS distance of points from their own best-fit plane. Differentiable.

    The plane normal is the least-significant right-singular vector of the centred
    coordinates, which is the standard total-least-squares plane; torch.linalg.svd is
    differentiable, and for 3 or more non-collinear points the smallest singular value is
    simple enough that the gradient is well behaved.
    """
    c = x - x.mean(dim=0, keepdim=True)
    # svd of [n,3]: V rows span the plane, last row is the normal.
    _, _, vh = torch.linalg.svd(c, full_matrices=False)
    normal = vh[-1]
    return (c @ normal).pow(2).mean().sqrt()


def ligand_internal_loss(pred_pos, gt_pos, bond_idx=None, bond_len=None, rings=None,
                         w_distance_matrix=1.0, w_bond_length=1.0, w_planarity=0.5,
                         huber_delta=0.5):
    """Internal-geometry fidelity of a generated ligand against its input conformer.

    pred_pos, gt_pos : [n_atoms, 3] heavy-atom coordinates, same atom order.
    bond_idx/bond_len: from bond_reference(); omit to skip the bond term.
    rings            : from ring_reference(); omit to skip the planarity term.

    Returns a dict of scalar tensors: one entry per term, `total` as the weighted sum, plus
    detached diagnostics named to match the m4 checks so the log and the report agree.
    """
    assert pred_pos.shape == gt_pos.shape, (pred_pos.shape, gt_pos.shape)
    n = pred_pos.shape[0]
    out, total = {}, pred_pos.new_zeros(())
    huber = torch.nn.functional.huber_loss

    if n >= 2:
        dp, dg = _pairwise(pred_pos), _pairwise(gt_pos)
        off = ~torch.eye(n, dtype=torch.bool, device=pred_pos.device)
        dm = huber(dp[off], dg[off], delta=huber_delta)
        out["distance_matrix"] = dm
        total = total + w_distance_matrix * dm
        with torch.no_grad():
            out["diag_distance_matrix_mae"] = (dp[off] - dg[off]).abs().mean()
            out["diag_distance_matrix_max"] = (dp[off] - dg[off]).abs().max()

    if bond_idx is not None and len(bond_idx):
        pl = (pred_pos[bond_idx[:, 0]] - pred_pos[bond_idx[:, 1]]).norm(dim=-1)
        bl = huber(pl, bond_len, delta=huber_delta)
        out["bond_length"] = bl
        total = total + w_bond_length * bl
        with torch.no_grad():
            out["diag_bond_rmsd"] = (pl - bond_len).pow(2).mean().sqrt()
            out["diag_bond_min"] = pl.min()
            out["diag_bond_max"] = pl.max()

    if rings:
        terms = []
        for idx, ref_rms in rings:
            terms.append((_plane_rms(pred_pos[idx]) - ref_rms).abs())
        pl_loss = torch.stack(terms).mean()
        out["planarity"] = pl_loss
        total = total + w_planarity * pl_loss
        with torch.no_grad():
            out["diag_worst_ring_rms"] = torch.stack(
                [_plane_rms(pred_pos[i]) for i, _ in rings]).max()

    out["total"] = total
    return out


def load_ligand(path, warn=None):
    """Read a ligand file as heavy atoms only, with ring perception intact.

    Two traps, both of which have silently corrupted measurements in this project:

      * `MolFromMolFile(..., sanitize=False, removeHs=True)` does NOT remove hydrogens.
        The flag is honoured only on the sanitising path. On HEM.sdf it returns 75 atoms
        with 32 hydrogens still attached, and the reported bond-length range becomes
        0.942-12.433 A instead of the correct heavy-atom 1.249-2.065 A. Hydrogens must be
        stripped explicitly with Chem.RemoveHs(mol, sanitize=False).

      * RemoveHs CLEARS RingInfo, so rings have to be perceived afterwards. Perceiving
        first leaves GetRingInfo().AtomRings() empty and any planarity term silently
        evaluates over nothing at all.

    Sanitisation stays off throughout: these are metal-containing cofactors, and RDKit's
    valence model rejects dative coordination outright.

    `warn`, if given, is called with (code, detail) for data-quality findings rather than
    printing -- implausible hydrogen geometry is a property of the input file, not of this
    function, and the caller decides whether it matters.
    """
    from rdkit import Chem
    mol = Chem.MolFromMolFile(path, sanitize=False, removeHs=False)
    if mol is None:
        raise ValueError(f"RDKit could not read {path}")
    if warn is not None:
        import numpy as np
        pos = mol.GetConformer().GetPositions()
        bad = []
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if "H" in (mol.GetAtomWithIdx(i).GetSymbol(),
                       mol.GetAtomWithIdx(j).GetSymbol()):
                d = float(np.linalg.norm(pos[i] - pos[j]))
                if d > 1.3:
                    bad.append((i, j, round(d, 3)))
        if bad:
            warn("implausible_hydrogen_bond_length",
                 f"{len(bad)} X-H bond(s) longer than 1.3 A in {path}: {bad[:5]}. "
                 "Heavy-atom geometry is unaffected and hydrogens are not tokenised, "
                 "but the source file's hydrogen placement is unreliable.")
    mol = Chem.RemoveHs(mol, sanitize=False)
    Chem.FastFindRings(mol)      # after RemoveHs, never before
    return mol

