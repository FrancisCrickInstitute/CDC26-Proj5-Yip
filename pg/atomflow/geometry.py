"""Rigid frames, Kabsch alignment and the frame conventions of the AtomFlow paper.

Conventions (paper App. A.1 / A.2):
  * A protein residue token sits at its CA; its frame is built from (N, CA, C).
  * A ligand atom token sits at the atom; its frame is built from an atom triplet
    (u, x, v) chosen deterministically from the chemical graph (see features.py).
  * A frame is a rigid transform T = (R, t) mapping local -> global coordinates.

Everything here is batched: shapes are (..., N, 3) for points and (..., N, 3, 3) for
rotations. Rotations are proper (det = +1) by construction.
"""
from __future__ import annotations

import torch


def gram_schmidt(origin: torch.Tensor, x_axis_pt: torch.Tensor, plane_pt: torch.Tensor,
                 eps: float = 1e-8) -> torch.Tensor:
    """Build rotations from three points.

    The x axis points from `origin` to `x_axis_pt`; `plane_pt` fixes the xy plane
    (its component orthogonal to x becomes +y); z = x cross y.
    Returns (..., 3, 3) with columns [x, y, z], i.e. R @ v_local = v_global.
    """
    e1 = x_axis_pt - origin
    e1 = e1 / (e1.norm(dim=-1, keepdim=True) + eps)
    u2 = plane_pt - origin
    u2 = u2 - (u2 * e1).sum(-1, keepdim=True) * e1
    e2 = u2 / (u2.norm(dim=-1, keepdim=True) + eps)
    e3 = torch.cross(e1, e2, dim=-1)
    return torch.stack([e1, e2, e3], dim=-1)


def residue_frames(n_xyz: torch.Tensor, ca_xyz: torch.Tensor, c_xyz: torch.Tensor):
    """Protein residue frames: origin CA, x axis CA->N, C in the xy plane (paper Fig. 7)."""
    return gram_schmidt(ca_xyz, n_xyz, c_xyz), ca_xyz


def frames_from_triplets(pos: torch.Tensor, triplet: torch.Tensor):
    """Ligand atom frames from index triplets (u, x, v); origin is atom x.

    pos:     (..., N, 3) atom positions
    triplet: (..., N, 3) long indices into N
    Degenerate triplets (all indices equal, i.e. isolated atoms) yield identity rotations.
    """
    u = torch.gather(pos, -2, triplet[..., 0:1].expand(*triplet.shape[:-1], 3))
    x = torch.gather(pos, -2, triplet[..., 1:2].expand(*triplet.shape[:-1], 3))
    v = torch.gather(pos, -2, triplet[..., 2:3].expand(*triplet.shape[:-1], 3))
    rot = gram_schmidt(x, u, v)
    degenerate = (triplet[..., 0] == triplet[..., 1]) | (triplet[..., 2] == triplet[..., 1])
    eye = torch.eye(3, device=pos.device, dtype=pos.dtype).expand_as(rot)
    rot = torch.where(degenerate[..., None, None], eye, rot)
    return rot, x


def invert_apply(rot: torch.Tensor, trans: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """Express global points in local frames: R^T (p - t).

    rot/trans: (B, N, 3, 3) / (B, N, 3) frames; pts: (B, M, 3) points.
    Returns (B, N, M, 3) -- point m seen from frame n.
    """
    delta = pts[:, None, :, :] - trans[:, :, None, :]
    return torch.einsum("bnji,bnmj->bnmi", rot, delta)


def kabsch_align(mobile: torch.Tensor, target: torch.Tensor, mask: torch.Tensor):
    """Rigid-align `mobile` onto `target` minimising mask-weighted RMSD (no reflection).

    mobile/target: (B, N, 3); mask: (B, N) float/bool. Returns the aligned mobile (B, N, 3).
    Gradients flow through both arguments.

    Always computed in float32 with autocast disabled: the SVD/det path has no bfloat16
    kernel, and an Angstrom-scale alignment in bf16 (~3 significant digits) would be
    meaningless anyway. The result is cast back to the input dtype.
    """
    dtype = mobile.dtype
    with torch.autocast(device_type=mobile.device.type, enabled=False):
        mobile32, target32 = mobile.float(), target.float()
        m = mask.float()[..., None]
        n = m.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu_m = (mobile32 * m).sum(1, keepdim=True) / n
        mu_t = (target32 * m).sum(1, keepdim=True) / n
        p = (mobile32 - mu_m) * m
        q = (target32 - mu_t) * m
        cov = torch.einsum("bni,bnj->bij", p, q)
        u, _, vh = torch.linalg.svd(cov)
        # Correct for reflections so that det(R) = +1.
        d = torch.sign(torch.linalg.det(torch.bmm(vh.transpose(-1, -2), u.transpose(-1, -2))))
        diag = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
        rot = torch.bmm(torch.bmm(vh.transpose(-1, -2), diag), u.transpose(-1, -2))
        out = torch.einsum("bij,bnj->bni", rot, mobile32 - mu_m) + mu_t
    return out.to(dtype)


def centre(pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Subtract the mask-weighted centroid."""
    m = mask.to(pos.dtype)[..., None]
    n = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    return (pos - (pos * m).sum(1, keepdim=True) / n) * m
