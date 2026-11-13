#!/usr/bin/env python
"""The coordination loss must be zero at the target, rise as donors retreat, and reach protein tokens.

The last point is the one that matters most and is easy to get wrong: the released code
replaces predictions with ground truth wherever fixed_mask is 1, which yields zero gradient
with a loss that still falls. A term that cannot move protein tokens cannot create a binding
site, however good its curve looks.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from pipeline.coordination_loss import coordination_loss

TARGET = 2.10


def geometry(donor_distance, n_donors=4, n_other=20, seed=0):
    """One metal at the origin with n_donors placed at a chosen distance, plus distant decoys."""
    g = torch.Generator().manual_seed(seed)
    pos = [torch.zeros(3)]
    dirs = torch.tensor([[1., 0, 0], [-1., 0, 0], [0, 1., 0], [0, 0, 1.]])
    for k in range(n_donors):
        pos.append(dirs[k % 4] * donor_distance)
    for _ in range(n_other):
        v = torch.randn(3, generator=g)
        pos.append(v / v.norm() * (12.0 + 8.0 * torch.rand(1, generator=g).item()))
    return torch.stack(pos)


def main():
    fails = []
    metal = torch.tensor([0], dtype=torch.long)
    donors = torch.arange(1, 25, dtype=torch.long)

    # 1. at the target -> zero
    at = coordination_loss(geometry(TARGET), metal, donors, TARGET)[0].item()
    print(f"at target {TARGET} A:            loss={at:.3e}")
    if at > 1e-6:
        fails.append(f"nonzero at target: {at:.3e}")

    # 2. closer than target -> still zero (the clash term owns short contacts)
    close = coordination_loss(geometry(1.70), metal, donors, TARGET)[0].item()
    print(f"closer than target (1.70 A):   loss={close:.3e}  (hinge: must stay 0)")
    if close > 1e-6:
        fails.append(f"penalised a short contact: {close:.3e}")

    # 3. monotone as donors retreat, and the measured distance is reported
    prev = -1.0
    for dd in (2.5, 3.5, 5.0, 6.8):
        L, dg = coordination_loss(geometry(dd), metal, donors, TARGET)
        print(f"donors at {dd:>4} A:            loss={L.item():.4f}  "
              f"nearest={dg['min_nearest_donor']:.3f}  cn3A={dg['coordination_number_3A']}")
        if L.item() <= prev:
            fails.append(f"not increasing at {dd} A")
        prev = L.item()

    # 4. the uncoordinated case must not be graded
    L, dg = coordination_loss(geometry(5.5), metal, donors, TARGET, expect_contact=False)
    print(f"expect_contact=False:          loss={L.item():.3e} graded={dg['graded']} "
          f"nearest still reported={dg['min_nearest_donor']:.3f}")
    if L.item() != 0.0 or dg["graded"]:
        fails.append("graded a site with no coordination expectation")

    # 5. gradients must reach BOTH the metal and the protein donor tokens
    p = geometry(6.0).clone().requires_grad_(True)
    coordination_loss(p, metal, donors, TARGET)[0].backward()
    gm = p.grad[metal].norm().item()
    gd = p.grad[donors].norm().item()
    go = p.grad[25:].norm().item() if p.shape[0] > 25 else 0.0
    print(f"grad: metal={gm:.4f} donors={gd:.4f} distant_decoys={go:.4f}")
    if gm == 0.0:
        fails.append("no gradient to the metal")
    if gd == 0.0:
        fails.append("no gradient to the protein donors -- cannot create a binding site")
    if not torch.isfinite(p.grad).all():
        fails.append("non-finite gradient")

    # 6. the real zinc failure must score badly: nearest donor 5.38 A against 1.88 expected
    L_real = coordination_loss(geometry(5.38), metal, donors, 1.88)[0].item()
    L_good = coordination_loss(geometry(1.95), metal, donors, 1.88)[0].item()
    print(f"observed ZN failure (5.38 A):  loss={L_real:.4f}   vs coordinated (1.95 A)={L_good:.3e}")
    if not L_real > L_good:
        fails.append("the measured zinc failure did not score worse than a coordinated site")

    print()
    if fails:
        print("FAILURES:"); [print("  -", f) for f in fails]; return 1
    print("COORDINATION LOSS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())

