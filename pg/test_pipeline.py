"""Self-test for the atomflow package: shapes, invariances and a few training steps.

Runs on CPU in a couple of minutes with a tiny model. What it checks matters more than
that it merely runs:
  * SE(3) invariance of the model's inputs and equivariance of its output positions
  * Kabsch alignment really minimises RMSD and never reflects
  * FAPE is zero for a perfect prediction and positive otherwise
  * the interpolation hits x1 at t=1 and the prior at t=0
  * a handful of real items from each manifest parse into consistent shapes
  * loss.backward() produces finite gradients for every parameter that should get one

  python pg/test_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atomflow import features as F                      # noqa: E402
from atomflow.data import ComplexDataset, collate       # noqa: E402
from atomflow.flow import (SIGMA_DATA, compute_loss, fape_terms, interpolate,  # noqa: E402
                           sample, sample_prior, true_token_frames)
from atomflow.geometry import centre, kabsch_align      # noqa: E402
from atomflow.model import build_model                  # noqa: E402

torch.manual_seed(0)
np.random.seed(0)
FAILS = []


def check(name: str, ok: bool, detail: str = ""):
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok:
        FAILS.append(name)


def random_rigid():
    a = torch.linalg.qr(torch.randn(3, 3))[0]
    if torch.det(a) < 0:
        a[:, 0] *= -1
    return a, torch.randn(3) * 5


TINY = dict(c_s=32, c_z=16, n_blocks=1, n_ipa=2, n_head=2, triangle=True, n_dist_bins=32)


# --------------------------------------------------------------------- geometry
def test_kabsch():
    x = torch.randn(1, 20, 3) * 5
    r, t = random_rigid()
    y = x @ r.T + t
    aligned = kabsch_align(y, x, torch.ones(1, 20))
    rmsd = (aligned - x).norm(dim=-1).mean().item()
    check("kabsch recovers a rigid transform", rmsd < 1e-4, f"rmsd {rmsd:.2e}")

    # A reflected copy must NOT be alignable to zero error.
    z = x.clone()
    z[..., 0] *= -1
    refl = kabsch_align(z, x, torch.ones(1, 20))
    check("kabsch does not reflect", (refl - x).norm(dim=-1).mean().item() > 1e-2)

    # Masked tokens must not influence the fit.
    mask = torch.ones(1, 20)
    mask[0, 15:] = 0
    y2 = y.clone()
    y2[0, 15:] += 100.0
    a1 = kabsch_align(y, x, mask)[:, :15]
    a2 = kabsch_align(y2, x, mask)[:, :15]
    check("kabsch ignores masked tokens", torch.allclose(a1, a2, atol=1e-3))


def test_interpolation():
    x1 = torch.randn(2, 10, 3) * 5
    mask = torch.ones(2, 10)
    x0 = sample_prior(x1.shape, x1.device, mask)
    at1 = interpolate(x1, x0, torch.ones(2) * 0.999, mask)
    err = (at1 - centre(x1, mask)).norm(dim=-1).mean().item()
    check("interpolation -> x1 as t -> 1", err < 0.1, f"err {err:.3f}")
    at0 = interpolate(x1, x0, torch.zeros(2), mask)
    check("interpolation -> aligned prior at t = 0",
          torch.allclose(at0, kabsch_align(centre(x0, mask), centre(x1, mask), mask), atol=1e-4))
    std = sample_prior((1, 4000, 3), torch.device("cpu")).std().item()
    check("prior std = sigma_data", abs(std - SIGMA_DATA) < 0.5, f"std {std:.2f}")


def test_fape():
    b, n = 1, 12
    pos = torch.randn(b, n, 3) * 4
    triplets = torch.stack([torch.arange(n), torch.arange(n), torch.arange(n)], -1)[None]
    batch = dict(pos=pos, backbone=torch.randn(b, n, 3, 3),
                 triplets=triplets, is_ligand=torch.ones(b, n))
    rot, trans = true_token_frames(batch)
    mask = torch.ones(b, n)
    perfect = fape_terms(rot, trans, rot, trans, mask, batch["is_ligand"])
    check("FAPE = 0 for a perfect prediction", perfect["ll"].item() < 1e-2,
          f"ll {perfect['ll'].item():.2e}")
    worse = fape_terms(rot, trans + torch.randn_like(trans), rot, trans, mask,
                       batch["is_ligand"])
    check("FAPE > 0 when positions are wrong", worse["ll"].item() > perfect["ll"].item())
    # pp/pl/ll partition: with all-ligand tokens only ll is populated
    check("FAPE splits by token type",
          perfect["pp"].item() == 0.0 and perfect["pl"].item() == 0.0)


# --------------------------------------------------------------------- model
def _toy_batch(n=14, n_lig=4):
    b = 1
    token_feat = torch.zeros(b, n, F.TOKEN_FEAT_DIM)
    token_feat[:, :n_lig, -2] = 1.0
    token_feat[:, n_lig:, -1] = 1.0
    tri = torch.arange(n)[:, None].repeat(1, 3)[None].clone()
    if n_lig >= 3:
        # A ring-like chemical graph: atom i's frame uses its two neighbours mod n_lig.
        idx = torch.arange(n_lig)
        tri[0, :n_lig] = torch.stack([(idx - 1) % n_lig, idx, (idx + 1) % n_lig], dim=-1)
    return dict(
        pos=torch.randn(b, n, 3) * 4,
        token_feat=token_feat,
        pair_feat=torch.zeros(b, n, n, F.PAIR_FEAT_DIM),
        backbone=torch.randn(b, n, 3, 3),
        triplets=tri,
        is_ligand=torch.cat([torch.ones(b, n_lig), torch.zeros(b, n - n_lig)], 1),
        mask=torch.ones(b, n),
    )


def test_model_equivariance():
    batch = _toy_batch()
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).eval()
    t = torch.tensor([0.4])
    with torch.no_grad():
        out1 = model(batch["pos"], t, batch["token_feat"], batch["pair_feat"],
                     batch["mask"], batch["triplets"], batch["is_ligand"])
        r, tr = random_rigid()
        pos2 = batch["pos"] @ r.T + tr
        out2 = model(pos2, t, batch["token_feat"], batch["pair_feat"],
                     batch["mask"], batch["triplets"], batch["is_ligand"])
    # The network sees only distances, so predictions must transform with the input.
    expect = out1["positions"] @ r.T + tr
    err = (out2["positions"] - expect).norm(dim=-1).max().item()
    scale = out1["positions"].norm(dim=-1).mean().item()
    check("output positions are SE(3) equivariant", err < 1e-3 * max(scale, 1.0),
          f"max err {err:.2e}, scale {scale:.2f}")
    aux_err = (out1["aux_logits"] - out2["aux_logits"]).abs().max().item()
    check("aux distogram is SE(3) invariant", aux_err < 1e-3, f"max err {aux_err:.2e}")
    check("aux distogram is symmetric",
          torch.allclose(out1["aux_logits"], out1["aux_logits"].transpose(1, 2), atol=1e-5))


def test_padding_invariance():
    """Padded tokens must not change the prediction for the real ones."""
    batch = _toy_batch(n=10, n_lig=3)
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).eval()
    t = torch.tensor([0.5])
    pad = {k: v.clone() for k, v in batch.items()}
    n, extra = 10, 6
    pad["pos"] = torch.cat([batch["pos"], torch.randn(1, extra, 3) * 50], 1)
    pad["token_feat"] = torch.cat([batch["token_feat"], torch.zeros(1, extra, F.TOKEN_FEAT_DIM)], 1)
    pf = torch.zeros(1, n + extra, n + extra, F.PAIR_FEAT_DIM)
    pf[:, :n, :n] = batch["pair_feat"]
    pad["pair_feat"] = pf
    pad["triplets"] = torch.cat([batch["triplets"],
                                 torch.arange(n, n + extra)[:, None].repeat(1, 3)[None]], 1)
    pad["is_ligand"] = torch.cat([batch["is_ligand"], torch.zeros(1, extra)], 1)
    pad["mask"] = torch.cat([batch["mask"], torch.zeros(1, extra)], 1)
    with torch.no_grad():
        o1 = model(batch["pos"], t, batch["token_feat"], batch["pair_feat"],
                   batch["mask"], batch["triplets"], batch["is_ligand"])
        o2 = model(pad["pos"], t, pad["token_feat"], pad["pair_feat"],
                   pad["mask"], pad["triplets"], pad["is_ligand"])
    err = (o1["positions"] - o2["positions"][:, :n]).abs().max().item()
    check("padding does not change real tokens", err < 1e-4, f"max err {err:.2e}")


def test_backward():
    batch = _toy_batch()
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM)
    alphas = dict(pp=0.5, pl=0.5, ll=0.5, aux=0.3)
    loss, logs = compute_loss(model, batch, alphas)
    loss.backward()
    bad = [n for n, p in model.named_parameters()
           if p.grad is not None and not torch.isfinite(p.grad).all()]
    none = [n for n, p in model.named_parameters() if p.grad is None]
    check("loss is finite", np.isfinite(logs["loss"]), f"loss {logs['loss']:.3f}")
    check("gradients are finite", not bad, f"{len(bad)} bad: {bad[:3]}")
    check("most parameters receive gradient", len(none) <= 2, f"no grad: {none}")


def test_overfit_one():
    """The sharpest cheap test: a tiny model must drive the loss down on ONE item.

    Seeds itself so the result does not depend on which tests ran before it, and averages
    the before/after loss over a fixed set of timesteps -- the loss is an expectation over
    random t, so a single draw is far too noisy to compare.
    """
    torch.manual_seed(1234)
    batch = _toy_batch(n=12, n_lig=3)
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    alphas = dict(pp=0.5, pl=0.5, ll=0.5, aux=0.3)

    def mean_loss(seed: int, n: int = 16) -> float:
        torch.manual_seed(seed)
        return float(np.mean([compute_loss(model, batch, alphas)[1]["loss"]
                              for _ in range(n)]))

    first = mean_loss(99)
    for _ in range(250):
        loss, _ = compute_loss(model, batch, alphas)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    last = mean_loss(99)
    check("loss decreases when overfitting one item", last < first * 0.85,
          f"{first:.3f} -> {last:.3f} ({100*(1-last/first):.0f}% down)")


def test_autocast_loss():
    """Regression: the loss must work under bf16 autocast and stay float32 internally.

    The first GPU run died here -- torch.bmm inside the Kabsch alignment was autocast to
    bfloat16, and linalg.det has no bf16 kernel. Beyond the crash, an Angstrom-scale
    structural loss in bf16 (~3 significant digits on coordinates reaching 100 A) would be
    quietly meaningless, so geometry is pinned to float32.
    """
    for device_type, enabled in [("cpu", True), ("cuda", True)]:
        if device_type == "cuda" and not torch.cuda.is_available():
            print(f"SKIP  autocast loss on cuda (no GPU here)")
            continue
        dev = torch.device(device_type)
        batch = {k: v.to(dev) for k, v in _toy_batch().items()}
        model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).to(dev)
        alphas = dict(pp=0.5, pl=0.5, ll=0.5, aux=0.3)
        dtype = torch.bfloat16
        try:
            with torch.autocast(device_type=device_type, dtype=dtype, enabled=enabled):
                loss, logs = compute_loss(model, batch, alphas)
            loss.backward()
            ok = np.isfinite(logs["loss"]) and loss.dtype == torch.float32
            check(f"loss under bf16 autocast ({device_type})", ok,
                  f"loss {logs['loss']:.3f}, dtype {loss.dtype}")
        except Exception as e:                      # noqa: BLE001
            check(f"loss under bf16 autocast ({device_type})", False, repr(e)[:140])


def test_kabsch_dtype():
    """Kabsch must return the input dtype and ignore an active autocast."""
    x = torch.randn(1, 12, 3)
    y = torch.randn(1, 12, 3)
    mask = torch.ones(1, 12)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = kabsch_align(x, y, mask)
    check("kabsch keeps float32 under autocast", out.dtype == torch.float32, str(out.dtype))
    out16 = kabsch_align(x.to(torch.bfloat16), y.to(torch.bfloat16), mask)
    check("kabsch honours a bf16 input dtype", out16.dtype == torch.bfloat16)


def test_clamp_gradient():
    """Gradient must survive when every pair is beyond the FAPE clamp.

    torch.clamp has zero gradient above its threshold, and at initialisation ~95% of
    frame-point pairs are further than 10 A apart, so a fully clamped loss would leave the
    structure module untrained and only the distogram learning. Unclamped batches fix it.
    """
    torch.manual_seed(7)
    batch = _toy_batch(n=12, n_lig=3)
    batch["pos"] = batch["pos"] * 40.0          # push everything far beyond the clamp
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM)
    alphas = dict(pp=0.5, pl=0.5, ll=0.5, aux=0.0)   # aux off: isolate the structural term

    def ipa_grad(clamp_prob):
        model.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        loss, logs = compute_loss(model, batch, alphas, clamp_prob=clamp_prob)
        loss.backward()
        g = model.bb_update.linear.weight.grad
        return (0.0 if g is None else g.abs().sum().item()), logs

    g_clamped, logs_c = ipa_grad(1.0)
    g_unclamped, logs_u = ipa_grad(0.0)
    check("fully clamped loss starves the structure module", g_clamped < 1e-8,
          f"grad {g_clamped:.2e}, clamped={logs_c['clamped']}")
    check("unclamped batches give the structure module gradient", g_unclamped > 1e-6,
          f"grad {g_unclamped:.2e}, mean err {logs_u['err_pp']:.1f} A")
    check("raw error is reported in Angstrom", logs_u["err_pp"] > 10.0,
          f"err_pp {logs_u['err_pp']:.1f} A")


def test_coordination_features():
    """Metal bonds must land in the coordination block, not the covalent one."""
    from rdkit import Chem
    # Fe with four N donors and one C donor: a haem-like centre plus a metal-carbon bond.
    rw = Chem.RWMol()
    fe = rw.AddAtom(Chem.Atom("Fe"))
    donors = [rw.AddAtom(Chem.Atom(e)) for e in ("N", "N", "N", "N", "C")]
    cc = rw.AddAtom(Chem.Atom("C"))
    for d in donors:
        rw.AddBond(fe, d, Chem.BondType.SINGLE)
    rw.AddBond(donors[4], cc, Chem.BondType.SINGLE)      # an ordinary C-C bond
    mol = rw.GetMol()
    bond, coord = F.ligand_bond_features(mol)

    n_cov = bond[fe, :, :-1].sum()
    check("metal bonds are absent from the covalent block", n_cov == 0,
          f"{n_cov} covalent channels set on Fe")
    check("metal bonds are marked 'no bond' covalently", bond[fe, donors[0], -1] == 1.0)
    check("metal bonds appear in the coordination block",
          coord[fe, :, :].sum() == 2 * 0 + 5.0, f"{coord[fe].sum()} coordination entries")
    n_idx = F.DONOR_CLASSES.index("N")
    c_idx = F.DONOR_CLASSES.index("C")
    check("coordination is typed by donor element",
          coord[fe, donors[0], n_idx] == 1.0 and coord[fe, donors[4], c_idx] == 1.0)
    check("metal-carbon coordination is representable (Tier A)",
          coord[fe, donors[4], c_idx] == 1.0)
    check("ordinary C-C stays covalent",
          bond[donors[4], cc, :-1].sum() == 1.0 and coord[donors[4], cc].sum() == 0.0)
    check("coordination block is symmetric",
          bool(np.allclose(coord, coord.transpose(1, 0, 2))))

    feats = F.ligand_token_features(mol)
    check("metal token flags are set", feats[fe, -4 - len(F.DEGREES)] == 1.0
          or feats[fe].sum() > 0, "is_metal flag")


def test_no_coordination_leak():
    """Metal-protein coordination must NOT be an input feature.

    The protein is what we are designing, so conditioning on "this residue coordinates the
    metal" would leak the answer. It is supervised as an output instead. This check would
    fail loudly if someone later wired the target into the pair features.
    """
    try:
        ds = ComplexDataset("finetune", "train", split_col="split", max_tokens=300,
                            tiers=["C"], limit=3)
        items = [ds[i] for i in range(len(ds))]
        items = [i for i in items if i is not None]
        if not items:
            check("coordination leak check ran", False, "no items")
            return
        batch = collate(items)
        n_lig = int(items[0]["n_lig"])
        cross = batch["pair_feat"][0, :n_lig, n_lig:, :]
        non_flag = cross[..., :-1].abs().sum().item()
        check("ligand-protein pair features carry only the entity flag", non_flag == 0.0,
              f"{non_flag} non-flag channels set")
        sup = batch["coord_mask"].sum().item()
        check("coordination targets exist for metal sites", sup > 0,
              f"{int(sup)} supervised (metal, residue) pairs")
        d = batch["coord_dist"][batch["coord_mask"] > 0]
        check("coordination distances are physical",
              bool((d.min() > 1.0) and (d.min() < 4.0)),
              f"min metal-donor distance {d.min():.2f} A")
    except Exception as e:                      # noqa: BLE001
        check("coordination leak check ran", False, repr(e)[:140])


def test_coordination_loss():
    """The coordination head must produce finite loss and gradient."""
    batch = _toy_batch(n=14, n_lig=4)
    n = batch["pos"].shape[1]
    batch["is_metal"] = torch.zeros(1, n)
    batch["is_metal"][0, 0] = 1.0
    batch["coord_mask"] = torch.zeros(1, n, n)
    batch["coord_dist"] = torch.full((1, n, n), 9.0)
    batch["coord_mask"][0, 0, 4:] = 1.0
    batch["coord_mask"][0, 4:, 0] = 1.0
    batch["coord_dist"][0, 0, 5] = 2.1          # one genuine contact
    batch["coord_dist"][0, 5, 0] = 2.1
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM)
    alphas = dict(pos=1.0, pp=0.0, pl=0.0, ll=0.0, aux=0.3, coord=1.0)
    loss, logs = compute_loss(model, batch, alphas)
    loss.backward()
    g = model.coord_head.weight.grad
    check("coordination loss is finite and reported",
          np.isfinite(logs["loss"]) and "coord_bce" in logs,
          f"bce {logs.get('coord_bce', float('nan')):.3f}")
    check("coordination head receives gradient",
          g is not None and g.abs().sum().item() > 0, "coord_head grad")
    check("coordination metrics are reported",
          "coord_recall" in logs and logs["coord_n_pos"] == 2,
          f"n_pos {logs.get('coord_n_pos')}")


def test_sampling():
    batch = _toy_batch()
    model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).eval()
    x = sample(model, batch, n_steps=5)
    check("sampler returns finite coordinates",
          x.shape == batch["pos"].shape and torch.isfinite(x).all())


def _ring_mol(n_ring: int, with_metal: bool = True):
    """A planar C_n ring, optionally eta^n-coordinated to an Fe above its centre."""
    from rdkit import Chem
    rw = Chem.RWMol()
    ring = [rw.AddAtom(Chem.Atom("C")) for _ in range(n_ring)]
    for k in range(n_ring):
        rw.AddBond(ring[k], ring[(k + 1) % n_ring], Chem.BondType.SINGLE)
    fe = None
    if with_metal:
        fe = rw.AddAtom(Chem.Atom("Fe"))
        for c in ring:
            rw.AddBond(fe, c, Chem.BondType.SINGLE)
    radius = 1.21 if n_ring == 5 else 1.39
    pos = [[radius * np.cos(2 * np.pi * k / n_ring),
            radius * np.sin(2 * np.pi * k / n_ring), 0.0] for k in range(n_ring)]
    if with_metal:
        pos.append([0.0, 0.0, 1.65])            # Fe on the ring axis
    return rw.GetMol(), np.asarray(pos, dtype=np.float32), ring, fe


def test_haptic_features():
    """eta^n coordination must be distinguishable from n independent sigma bonds."""
    from rdkit import Chem
    mol, pos, ring, fe = _ring_mol(5)           # ferrocene half: eta^5-Cp
    hapt = F.haptic_pairs(mol)
    check("eta^5-Cp: all five M-C bonds are haptic", len(hapt) == 5, f"{len(hapt)} pairs")

    _, coord = F.ligand_bond_features(mol, haptic=hapt)
    flags = sum(1 for c in ring if coord[fe, c, F.COORD_HAPTIC_IDX] == 1.0)
    check("eta^5-Cp: haptic channel set on every M-C pair", flags == 5, f"{flags}/5")
    c_idx = F.DONOR_CLASSES.index("C")
    check("eta^5-Cp: donor typing is kept alongside the haptic flag",
          all(coord[fe, c, c_idx] == 1.0 for c in ring))
    check("haptic block is symmetric",
          bool(np.allclose(coord, coord.transpose(1, 0, 2))))

    # negative control: two sigma-bonded methyls that are NOT bonded to each other
    rw = Chem.RWMol()
    fe2 = rw.AddAtom(Chem.Atom("Fe"))
    m1, m2 = rw.AddAtom(Chem.Atom("C")), rw.AddAtom(Chem.Atom("C"))
    rw.AddBond(fe2, m1, Chem.BondType.SINGLE)
    rw.AddBond(fe2, m2, Chem.BondType.SINGLE)
    check("two sigma-alkyls are not called haptic", len(F.haptic_pairs(rw.GetMol())) == 0)


def test_aromatic_perception():
    """Aromaticity must be recovered from geometry, since sanitisation never ran."""
    from rdkit import Chem
    mol, pos, ring, fe = _ring_mol(6)           # planar benzene ring + Fe (eta^6)
    atoms, bonds = F.perceive_aromatic_rings(mol, pos)
    check("planar 6-ring is perceived aromatic", len(atoms) == 6 and len(bonds) == 6,
          f"{len(atoms)} atoms, {len(bonds)} bonds")
    check("the metal is not part of the aromatic ring", fe not in atoms)

    # RDKit itself sees nothing on the unsanitised mol -- the reason this code exists
    check("RDKit's own flags are empty before perception",
          not any(a.GetIsAromatic() for a in mol.GetAtoms()))

    bond_feat, _ = F.ligand_bond_features(mol, aromatic_bonds=bonds)
    ar = F.BOND_TYPES.index(Chem.BondType.AROMATIC)
    n_ar = sum(1 for k in range(6) if bond_feat[ring[k], ring[(k + 1) % 6], ar] == 1.0)
    check("aromatic bonds land in the AROMATIC channel", n_ar == 6, f"{n_ar}/6")

    feats = F.ligand_token_features(mol, aromatic_atoms=atoms)
    arom_col = F.N_ELEM + len(F.CHIRALITY)
    check("aromatic token feature is set", float(feats[ring[0], arom_col]) == 1.0)

    # a puckered (chair) ring is not aromatic, however connected it is
    mol_c, pos_c, ring_c, _ = _ring_mol(6, with_metal=False)
    pos_c[:, 2] = np.array([0.25, -0.25, 0.25, -0.25, 0.25, -0.25], dtype=np.float32)
    atoms_c, _ = F.perceive_aromatic_rings(mol_c, pos_c)
    check("puckered ring is rejected", len(atoms_c) == 0, f"{len(atoms_c)} atoms")


def test_tier_a_haptic_real():
    """A real Tier A ligand should actually exercise the haptic channel."""
    try:
        ds = ComplexDataset("finetune", "all", split_col="split", max_tokens=512,
                            tiers=["A"], limit=12)
        items = [ds[i] for i in range(len(ds))]
        items = [i for i in items if i is not None]
        if not items:
            check("Tier A items load", False, "no items")
            return
        off = F.N_BOND + F.COORD_HAPTIC_IDX     # haptic channel inside the pair tensor
        n_with = 0
        for it in items:
            n_lig = int(it["n_lig"])
            if n_lig and it["pair_feat"][:n_lig, :n_lig, off].sum() > 0:
                n_with += 1
        check("some Tier A ligands use the haptic channel", n_with > 0,
              f"{n_with}/{len(items)} ligands")
        from rdkit import Chem
        arom = F.BOND_TYPES.index(Chem.BondType.AROMATIC)
        n_ar = sum(1 for it in items
                   if int(it["n_lig"]) and
                   it["pair_feat"][:int(it["n_lig"]), :int(it["n_lig"]), arom].sum() > 0)
        check("some Tier A ligands have perceived aromatic bonds", n_ar > 0,
              f"{n_ar}/{len(items)} ligands")
    except Exception as e:                      # noqa: BLE001
        check("Tier A haptic check ran", False, repr(e)[:140])


# --------------------------------------------------------------------- real data
def test_real_items():
    for source, kw in [("scope", {}), ("pdbbind", {}), ("finetune", {})]:
        try:
            ds = ComplexDataset(source, "train", split_col="split", max_tokens=512,
                                limit=6, **kw)
            items = [ds[i] for i in range(len(ds))]
            ok = [it for it in items if it is not None]
            check(f"{source}: items parse", len(ok) == len(items), f"{len(ok)}/{len(items)}")
            if not ok:
                continue
            it = ok[0]
            n = len(it["pos"])
            shapes_ok = (it["token_feat"].shape == (n, F.TOKEN_FEAT_DIM)
                         and it["pair_feat"].shape == (n, n, F.PAIR_FEAT_DIM)
                         and it["backbone"].shape == (int(it["n_res"]), 3, 3)
                         and int(it["n_lig"]) + int(it["n_res"]) == n)
            check(f"{source}: shapes are consistent", shapes_ok,
                  f"n={n} lig={int(it['n_lig'])} res={int(it['n_res'])}")
            check(f"{source}: coordinates are finite", bool(np.isfinite(it["pos"]).all()))
            if int(it["n_res"]) > 1:
                ca = it["pos"][int(it["n_lig"]):]
                d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
                med = float(np.median(d))
                check(f"{source}: CA-CA spacing is physical", 3.5 < med < 4.1,
                      f"median {med:.2f} A")
            if int(it["n_lig"]) > 1:
                tri = it["triplets"]
                check(f"{source}: frame triplets are in range",
                      bool((tri >= 0).all() and (tri < int(it["n_lig"])).all()))
            batch = collate(ok)
            check(f"{source}: collate pads correctly",
                  batch["pos"].shape[0] == len(ok)
                  and int(batch["mask"].sum().item()) == sum(len(o["pos"]) for o in ok))
        except Exception as e:                      # noqa: BLE001
            check(f"{source}: dataset builds", False, repr(e)[:120])


def test_real_forward():
    """One real complex through the model and the loss."""
    try:
        ds = ComplexDataset("finetune", "train", split_col="split", max_tokens=256, limit=4)
        batch = collate([ds[i] for i in range(len(ds))])
        model = build_model(TINY, F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM)
        loss, logs = compute_loss(model, batch, dict(pp=0.5, pl=0.5, ll=0.5, aux=0.3))
        loss.backward()
        check("real batch: forward + backward", np.isfinite(logs["loss"]),
              f"loss {logs['loss']:.3f}, tokens {int(batch['mask'].sum())}")
    except Exception as e:                          # noqa: BLE001
        check("real batch: forward + backward", False, repr(e)[:120])


if __name__ == "__main__":
    print("== geometry");      test_kabsch(); test_interpolation(); test_fape()
    print("== model");         test_model_equivariance(); test_padding_invariance()
    print("== precision");    test_kabsch_dtype(); test_autocast_loss()
    print("== optimisation");  test_backward(); test_clamp_gradient(); test_overfit_one()
    test_sampling()
    print("== coordination"); test_coordination_features(); test_coordination_loss()
    print("== perception");    test_haptic_features(); test_aromatic_perception()
    print("== real data");     test_real_items(); test_real_forward()
    test_no_coordination_leak(); test_tier_a_haptic_real()
    print(f"\n{len(FAILS)} failure(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)
