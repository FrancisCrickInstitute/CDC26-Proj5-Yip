#!/usr/bin/env python
"""The fidelity loss must be zero for a perfect copy, blind to rigid motion, and differentiable.

Run on the real haem-b cofactor rather than a toy graph, because haem is the case that
motivated the term: it carries an Fe with four dative N bonds and a large conjugated core,
and it is where the generated geometry collapsed.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from rdkit import Chem
from pipeline.ligand_fidelity import (ligand_internal_loss, bond_reference,
                                      ring_reference, load_ligand)

HEM = ("/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed/ligands/"
       "ccd_metal/HEM.sdf")
TOL = 1e-4


def main():
    fails = []
    mol = load_ligand(HEM, warn=lambda code, detail: print(f'  [warn] {code}: {detail}'))
    # Heavy atoms only. Haem b is 43 heavy atoms with 50 bonds; anything else means the
    # hydrogen strip did not happen and every reference length below is wrong.
    if mol.GetNumAtoms() != 43:
        fails.append(f'expected 43 heavy atoms in haem, got {mol.GetNumAtoms()}')
    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float32)
    bond_idx, bond_len = bond_reference(mol)
    rings = ring_reference(mol)
    print(f"haem: {mol.GetNumAtoms()} heavy atoms, {len(bond_idx)} bonds, {len(rings)} rings")
    print(f"  input bond lengths {bond_len.min():.3f}-{bond_len.max():.3f} A")
    if bond_len.max() > 2.5:
        fails.append(f'implausible reference bond length {bond_len.max():.3f} A')
    print(f"  input ring planarity rms {[round(r,4) for _, r in rings]}")
    if len(rings) == 0:
        fails.append("no rings perceived in haem -- RingInfo was cleared")

    def L(p):
        return ligand_internal_loss(p, pos, bond_idx, bond_len, rings)

    # 1. perfect copy
    out = L(pos.clone())
    print(f"identity: total={out['total']:.3e} "
          f"dm={out['distance_matrix']:.3e} bond={out['bond_length']:.3e} "
          f"plan={out['planarity']:.3e}")
    if out["total"].item() > TOL:
        fails.append(f"identity loss {out['total'].item():.3e} > {TOL}")

    # 2. invariance to rigid motion -- the loss must describe internal geometry only
    g = torch.Generator().manual_seed(0)
    A = torch.randn(3, 3, generator=g)
    Q, _ = torch.linalg.qr(A)
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    moved = pos @ Q.T + torch.tensor([13.0, -7.0, 41.0])
    out_m = L(moved)
    print(f"rotated+translated: total={out_m['total']:.3e} "
          f"(displacement {(moved - pos).norm(dim=-1).mean():.1f} A)")
    if out_m["total"].item() > TOL:
        fails.append(f"not rigid-invariant: {out_m['total'].item():.3e} > {TOL}")

    # 3. monotone in the size of a real distortion
    prev = -1.0
    for sigma in (0.05, 0.1, 0.25, 0.5):
        gg = torch.Generator().manual_seed(1)
        noisy = pos + sigma * torch.randn(pos.shape, generator=gg)
        t = L(noisy)["total"].item()
        print(f"  sigma={sigma:>4} A  total={t:.4f}")
        if t <= prev:
            fails.append(f"loss not increasing at sigma={sigma}")
        prev = t

    # 4. gradients reach the coordinates
    p = pos.clone().requires_grad_(True)
    out_g = ligand_internal_loss(p + 0.3, pos, bond_idx, bond_len, rings)
    out_g["total"].backward()
    gr = p.grad
    print(f"gradient: finite={bool(torch.isfinite(gr).all())} "
          f"norm={gr.norm():.4f} max|g|={gr.abs().max():.4f}")
    if not torch.isfinite(gr).all():
        fails.append("non-finite gradient")
    if gr.norm().item() == 0.0:
        fails.append("zero gradient -- the loss is not connected to the coordinates")

    # 5. the distortion we actually measured on the generated haem must score badly.
    #    Bonds crushed to 0.595 A and stretched to 3.057 A against an input 1.249-2.065 A.
    squash = pos.clone()
    squash[bond_idx[0, 1]] = (squash[bond_idx[0, 0]]
                             + 0.3 * (squash[bond_idx[0, 1]] - squash[bond_idx[0, 0]]))
    out_s = L(squash)
    print(f"one crushed bond: total={out_s['total']:.4f} "
          f"bond_min={out_s['diag_bond_min']:.3f} A")
    if out_s["total"].item() <= out["total"].item():
        fails.append("a crushed bond did not raise the loss")

    print()
    if fails:
        print("FAILURES:"); [print("  -", f) for f in fails]; return 1
    print("LIGAND FIDELITY TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

