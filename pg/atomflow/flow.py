"""Rectified flow on the quotient space R^(N x 3)/SE(3), and the training losses.

Training (paper Alg. 1)
  x1 ~ data, x0 ~ N(0, sigma_data), t ~ LogitNormal
  x_t = t * x1 + (1 - t) * align_{x1}(x0)
  loss = sum_k alpha_k / (1 - t) * FAPE_k(x_hat_1, x1) + alpha_aux * CE(distogram)

FAPE is split into protein-protein, protein-ligand and ligand-ligand terms with separate
normalisers Z, because residue spacings (~3.8 A) and bond lengths (~1.5 A) live on
different scales (paper sec. 4.4).

Inference (paper Alg. 2) is an Euler solver on
  x_{t+1} = x_t + (dt / (1 - t)) * (align_{x_t}(x_hat_1) - x_t)
"""
from __future__ import annotations

import torch

from .geometry import centre, invert_apply, kabsch_align, residue_frames, frames_from_triplets

SIGMA_DATA = 10.0        # prior std in Angstrom (paper sec. 4.4)
T_MAX = 0.99             # clamp: the 1/(1-t) weight diverges at t = 1


def sample_t(batch: int, device, m: float = 0.0, s: float = 1.0) -> torch.Tensor:
    """Logit-normal timesteps: more weight on the hard intermediate steps."""
    return torch.sigmoid(torch.randn(batch, device=device) * s + m).clamp(0.0, T_MAX)


def sample_prior(shape, device, mask=None) -> torch.Tensor:
    x = torch.randn(shape, device=device) * SIGMA_DATA
    return centre(x, mask) if mask is not None else x


def interpolate(x1: torch.Tensor, x0: torch.Tensor, t: torch.Tensor, mask: torch.Tensor):
    """x_t = t*x1 + (1-t)*align_{x1}(x0), both centred first."""
    x1 = centre(x1, mask)
    x0 = centre(x0, mask)
    x0 = kabsch_align(x0, x1, mask)
    tt = t[:, None, None]
    return (tt * x1 + (1.0 - tt) * x0) * mask[..., None]


def true_token_frames(batch: dict):
    """Ground-truth frames: residues from (N, CA, C), ligand atoms from their triplet."""
    bb = batch["backbone"]
    rot_res, _ = residue_frames(bb[..., 0, :], bb[..., 1, :], bb[..., 2, :])
    rot_lig, _ = frames_from_triplets(batch["pos"], batch["triplets"])
    is_lig = batch["is_ligand"][..., None, None] > 0.5
    rot = torch.where(is_lig, rot_lig, rot_res)
    return rot, batch["pos"]


def fape_terms(pred_rot, pred_trans, true_rot, true_trans, mask, is_ligand,
               clamp: float | None = 10.0, z_pp: float = 10.0, z_pl: float = 10.0,
               z_ll: float = 2.0, eps: float = 1e-4):
    """Frame-aligned point error split by (frame type, point type).

    Returns (pp, pl, ll): each is a mean over the valid frame-point pairs of
    min(||x_pred_local - x_true_local||, clamp) / Z.
    Z is smaller for ligand-ligand pairs because bond lengths are ~1.5 A, so the same
    absolute error matters more there.

    `clamp=None` disables clamping. This matters more than it looks: torch.clamp has ZERO
    gradient above the threshold, and at initialisation ~95% of pairs are beyond 10 A, so
    a fully clamped loss leaves the structure module with almost no gradient and only the
    auxiliary distogram trains. AF2 handles this by leaving a fraction of batches
    unclamped; compute_loss does the same (see `clamp_prob`).
    """
    pred_local = invert_apply(pred_rot, pred_trans, pred_trans)   # (B, N_frame, N_pt, 3)
    true_local = invert_apply(true_rot, true_trans, true_trans)
    err = torch.sqrt(((pred_local - true_local) ** 2).sum(-1) + eps)
    raw_err = err.detach()
    if clamp is not None:
        err = err.clamp(max=clamp)

    pair_mask = mask[:, :, None] * mask[:, None, :]
    lig_f = (is_ligand > 0.5)[:, :, None]
    lig_p = (is_ligand > 0.5)[:, None, :]
    masks = {
        "pp": pair_mask * (~lig_f & ~lig_p).to(err.dtype),
        "pl": pair_mask * ((lig_f ^ lig_p)).to(err.dtype),
        "ll": pair_mask * (lig_f & lig_p).to(err.dtype),
    }
    zs = {"pp": z_pp, "pl": z_pl, "ll": z_ll}
    out = {}
    for key, m in masks.items():
        denom = m.sum(dim=(1, 2))
        val = (err * m).sum(dim=(1, 2)) / denom.clamp(min=1.0) / zs[key]
        out[key] = torch.where(denom > 0, val, torch.zeros_like(val))
        # Unnormalised, unclamped mean error in Angstrom: the honest diagnostic. The
        # clamped terms saturate near 1.0 early on and tell you nothing about progress.
        raw = (raw_err * m).sum(dim=(1, 2)) / denom.clamp(min=1.0)
        out[f"raw_{key}"] = torch.where(denom > 0, raw, torch.zeros_like(raw))
    return out


def position_loss(pred, x1, xt, mask, z_pos: float = 10.0, eps: float = 1e-4):
    """L_CFM (paper eq. 5): the flow-matching loss on token POSITIONS.

        || 1/(1-t) * (align_x(x_hat_1) - align_x(x_1)) ||

    Both the prediction and the ground truth are rigidly aligned to the current noisy
    structure x, then compared point-wise. The 1/(1-t) factor is applied by the caller.

    This is the paper's primary objective; the FAPE form (eq. 9) is introduced only as an
    approximation of it. It matters here because FAPE is evaluated in the PREDICTED frames,
    whose rotations start at identity -- and with identity rotations even perfect positions
    score ~29 A, so the optimiser distorts positions to compensate for wrong rotations
    rather than fixing them. A position loss has no such trap: it is minimised exactly when
    the predicted coordinates are right, whatever the rotations are doing.

    Returns the mean per-token distance (Angstrom) divided by z_pos, and the raw mean in A.
    """
    pred_a = kabsch_align(pred, xt, mask)
    true_a = kabsch_align(x1, xt, mask)
    d = torch.sqrt(((pred_a - true_a) ** 2).sum(-1) + eps)
    n = mask.sum(dim=1).clamp(min=1.0)
    raw = (d * mask).sum(dim=1) / n
    return raw / z_pos, raw.detach()


def coordination_loss(coord_logits, coord_dist_pred, batch, contact_cutoff: float = 3.0,
                      max_dist: float = 12.0, max_pos_weight: float = 15.0):
    """Supervise metal-protein coordination: which residue coordinates, and how closely.

    Two terms over the supervised (metal, residue) pairs:
      * binary cross-entropy on "is this residue within `contact_cutoff` of the metal",
        which is the thing a designed metal site has to get right;
      * smooth L1 on the distance, clipped at `max_dist`, so the model learns the geometry
        and not just a yes/no flag.

    Positives are rare -- a metal touches a handful of residues out of hundreds -- so the
    BCE is positive-weighted by the observed ratio, otherwise predicting "never" scores well.
    The weight is capped at `max_pos_weight` (15): uncapped it reached ~88 on Tier C heme
    sites and the classifier over-predicted (recall ~1.0, precision 0.07-0.22).
    """
    m = batch["coord_mask"]
    if m.sum() == 0:
        zero = coord_logits.sum() * 0.0
        return zero, zero, {}
    target_d = batch["coord_dist"].clamp(max=max_dist)
    target_c = (batch["coord_dist"] <= contact_cutoff).to(coord_logits.dtype)

    n_pos = (target_c * m).sum()
    n_neg = m.sum() - n_pos
    pos_weight = (n_neg / n_pos.clamp(min=1.0)).clamp(1.0, max_pos_weight)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        coord_logits, target_c, reduction="none", pos_weight=pos_weight)
    bce = (bce * m).sum() / m.sum()

    dist_err = torch.nn.functional.smooth_l1_loss(
        coord_dist_pred.clamp(max=max_dist), target_d, reduction="none")
    dist_err = (dist_err * m).sum() / m.sum()

    with torch.no_grad():
        pred_c = (torch.sigmoid(coord_logits) > 0.5).to(m.dtype)
        tp = ((pred_c * target_c) * m).sum()
        logs = dict(
            coord_bce=bce.item(), coord_dist=dist_err.item(),
            coord_recall=(tp / n_pos.clamp(min=1.0)).item(),
            coord_precision=(tp / (pred_c * m).sum().clamp(min=1.0)).item(),
            coord_n_pos=int(n_pos.item()),
        )
    return bce, dist_err, logs


def distogram_loss(logits, true_pos, bins, mask):
    """Cross-entropy on the binned true pairwise distances (auxiliary head)."""
    d = torch.cdist(true_pos, true_pos)
    target = torch.bucketize(d, bins)
    ce = torch.nn.functional.cross_entropy(
        logits.permute(0, 3, 1, 2), target, reduction="none")
    pair_mask = mask[:, :, None] * mask[:, None, :]
    return (ce * pair_mask).sum(dim=(1, 2)) / pair_mask.sum(dim=(1, 2)).clamp(min=1.0)


def resolve_frames(rot, trans, triplets, is_ligand):
    """Replace the predicted rotations of ligand atoms by their atom-triplet frames.

    The IPA predicts a rotation for every token, but a ligand atom's frame is defined by
    its canonical neighbour triplet (paper sec. 4.3), evaluated on the predicted positions.
    """
    lig_rot, _ = frames_from_triplets(trans, triplets)
    return torch.where(is_ligand[..., None, None] > 0.5, lig_rot, rot)


def compute_loss(model, batch: dict, alphas: dict, clamp: float = 10.0,
                 max_weight: float = 20.0, clamp_prob: float = 0.9,
                 generator: torch.Generator | None = None):
    """One training step's loss. `alphas` holds pp / pl / ll / aux weights (paper eq. 10).

    The model runs under whatever autocast the caller set, but every geometric quantity --
    interpolation, frames, FAPE, distogram targets -- is computed in float32 with autocast
    disabled. These are Angstrom-scale differences of coordinates that reach ~100 A, and
    bfloat16 carries only about three significant digits.
    """
    mask = batch["mask"]
    device_type = mask.device.type

    with torch.autocast(device_type=device_type, enabled=False):
        x1 = centre(batch["pos"].float(), mask)
        t = sample_t(x1.shape[0], x1.device)
        x0 = sample_prior(x1.shape, x1.device, mask)
        xt = interpolate(x1, x0, t, mask)

    out = model(xt.to(batch["pos"].dtype), t, batch["token_feat"], batch["pair_feat"],
                mask, batch["triplets"], batch["is_ligand"])

    with torch.autocast(device_type=device_type, enabled=False):
        true_rot, true_trans = true_token_frames({**batch, "pos": x1})
        # 1/(1-t), capped so that near-t=1 samples do not dominate the gradient.
        weight = (1.0 / (1.0 - t)).clamp(max=max_weight)

        # AF2's recipe: clamp most batches, leave a fraction unclamped so that gradient
        # still flows while the predicted structure is far from the truth.
        use_clamp = (torch.rand((), device=mask.device) < clamp_prob).item()
        clamp_now = clamp if use_clamp else None

        terms = {"pp": 0.0, "pl": 0.0, "ll": 0.0}
        raw = {"pp": 0.0, "pl": 0.0, "ll": 0.0}
        for rot, trans in out["frames"]:      # structural loss on every IPA block, averaged
            rot, trans = rot.float(), trans.float()
            rot = resolve_frames(rot, trans, batch["triplets"], batch["is_ligand"])
            f = fape_terms(rot, trans, true_rot, true_trans, mask, batch["is_ligand"],
                           clamp_now)
            for k in terms:
                terms[k] = terms[k] + f[k] / len(out["frames"])
                raw[k] = raw[k] + f[f"raw_{k}"] / len(out["frames"])

        pos_term, pos_raw = position_loss(out["positions"].float(), x1, xt, mask)

        aux = distogram_loss(out["aux_logits"].float(), x1, model.dist_bins.float(), mask)
        coord_bce = coord_dist = torch.zeros((), device=mask.device)
        coord_logs = {}
        if alphas.get("coord", 0.0) and "coord_mask" in batch:
            coord_bce, coord_dist, coord_logs = coordination_loss(
                out["coord_logits"].float(), out["coord_dist"].float(), batch)
        structural = (alphas.get("pos", 0.0) * pos_term
                      + alphas["pp"] * terms["pp"] + alphas["pl"] * terms["pl"]
                      + alphas["ll"] * terms["ll"])
        loss = ((weight * structural).mean() + alphas["aux"] * aux.mean()
                + alphas.get("coord", 0.0) * (coord_bce + coord_dist))
    logs = {f"fape_{k}": v.mean().item() for k, v in terms.items()}
    logs.update({f"err_{k}": v.mean().item() for k, v in raw.items()})   # Angstrom
    logs.update(aux=aux.mean().item(), t=t.mean().item(), loss=loss.item(),
                clamped=int(use_clamp), err_pos=pos_raw.mean().item())
    logs.update(coord_logs)
    return loss, logs


@torch.no_grad()
def sample(model, batch: dict, n_steps: int = 50) -> torch.Tensor:
    """Euler ODE solve from the prior to a generated complex (paper Alg. 2, eq. 11)."""
    mask = batch["mask"]
    x = sample_prior((mask.shape[0], mask.shape[1], 3), mask.device, mask)
    ts = torch.linspace(0.0, 1.0, n_steps + 1, device=mask.device)
    for i in range(n_steps):
        t = ts[i].expand(mask.shape[0])
        out = model(x, t, batch["token_feat"], batch["pair_feat"], mask,
                    batch["triplets"], batch["is_ligand"])
        x1_hat = kabsch_align(out["positions"].float(), x.float(), mask)
        dt = (ts[i + 1] - ts[i])
        x = x + dt / (1.0 - ts[i]).clamp(min=1e-3) * (x1_hat - x)
        x = centre(x, mask)
    return x
