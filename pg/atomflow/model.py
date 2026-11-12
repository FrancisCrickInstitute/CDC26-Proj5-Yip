"""Structure prediction network x_hat_1(x, t) (paper sec. 4.3).

Layout, following the paper:
  distance map  -> one-hot binned pairwise distances of the *noisy* input (SE(3) invariant)
  embedder      -> single repr s (N, c_s) and pair repr z (N, N, c_z) from token/pair
                   features, the distance map and a Gaussian-Fourier embedding of t
  transformer   -> a stack of simplified Evoformer blocks acting on s and z
  IPA stack     -> shared-weight IPA blocks turning (s, z') into token frames
  aux head      -> distogram logits from z', supervising the structure module's input

Deliberate simplifications relative to the paper (all configurable, noted in the README):
  * triangular *attention* is omitted; the triangular multiplicative update is kept.
    This is the usual memory/compute trade-off and costs some pair expressivity.
  * the IPA stack shares weights (as in the paper) and the structure loss is computed on
    every block's output and averaged.
Distance bins are dense between 1 and 3.25 A and sparse beyond (paper footnote 3), since
ligand bond lengths and residue spacings need different resolution.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .geometry import frames_from_triplets, gram_schmidt, invert_apply


def distance_bins(n_dense: int = 24, n_sparse: int = 40, device=None) -> torch.Tensor:
    """Bin edges: dense over [1, 3.25] A, sparse over (3.25, 24] A."""
    dense = torch.linspace(1.0, 3.25, n_dense, device=device)
    sparse = torch.linspace(3.5, 24.0, n_sparse, device=device)
    return torch.cat([dense, sparse])


class FourierEmbedding(nn.Module):
    """Random Gaussian Fourier features of the scalar noise level t (Song et al. 2021)."""

    def __init__(self, dim: int, scale: float = 16.0):
        super().__init__()
        self.register_buffer("w", torch.randn(dim // 2) * scale)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        proj = 2 * math.pi * t[:, None] * self.w[None, :]
        return torch.cat([proj.sin(), proj.cos()], dim=-1)


class Transition(nn.Module):
    def __init__(self, dim: int, mult: int = 4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(nn.Linear(dim, dim * mult), nn.ReLU(),
                                 nn.Linear(dim * mult, dim))

    def forward(self, x):
        return self.net(self.norm(x))


class PairBiasedAttention(nn.Module):
    """Multi-head self-attention on s, biased by z and gated (AF2 'MSA row attention'
    reduced to a single sequence, as the paper's simplified Evoformer does)."""

    def __init__(self, c_s: int, c_z: int, n_head: int = 8):
        super().__init__()
        self.n_head, self.c_head = n_head, c_s // n_head
        self.norm_s, self.norm_z = nn.LayerNorm(c_s), nn.LayerNorm(c_z)
        self.to_qkv = nn.Linear(c_s, 3 * c_s, bias=False)
        self.to_bias = nn.Linear(c_z, n_head, bias=False)
        self.to_gate = nn.Linear(c_s, c_s)
        self.proj = nn.Linear(c_s, c_s)

    def forward(self, s, z, mask):
        b, n, _ = s.shape
        sn = self.norm_s(s)
        q, k, v = self.to_qkv(sn).chunk(3, dim=-1)
        shape = (b, n, self.n_head, self.c_head)
        q, k, v = (t.view(shape).transpose(1, 2) for t in (q, k, v))
        att = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.c_head)
        att = att + self.to_bias(self.norm_z(z)).permute(0, 3, 1, 2)
        att = att.masked_fill(mask[:, None, None, :] < 0.5, torch.finfo(att.dtype).min)
        att = att.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", att, v).transpose(1, 2).reshape(b, n, -1)
        return self.proj(out * torch.sigmoid(self.to_gate(sn)))


class OuterProductUpdate(nn.Module):
    """s -> z communication (AF2 outer product mean, single-sequence version)."""

    def __init__(self, c_s: int, c_z: int, c_hidden: int = 32):
        super().__init__()
        self.norm = nn.LayerNorm(c_s)
        self.left = nn.Linear(c_s, c_hidden)
        self.right = nn.Linear(c_s, c_hidden)
        self.proj = nn.Linear(c_hidden * c_hidden, c_z)

    def forward(self, s, mask):
        sn = self.norm(s) * mask[..., None]
        a, b = self.left(sn), self.right(sn)
        outer = torch.einsum("bic,bjd->bijcd", a, b)
        return self.proj(outer.flatten(start_dim=-2))


class TriangleMultiplication(nn.Module):
    """Triangular multiplicative update, outgoing or incoming (AF2 alg. 11/12)."""

    def __init__(self, c_z: int, c_hidden: int = 64, outgoing: bool = True):
        super().__init__()
        self.outgoing = outgoing
        self.norm_in, self.norm_out = nn.LayerNorm(c_z), nn.LayerNorm(c_hidden)
        self.left, self.right = nn.Linear(c_z, c_hidden), nn.Linear(c_z, c_hidden)
        self.gate_l, self.gate_r = nn.Linear(c_z, c_hidden), nn.Linear(c_z, c_hidden)
        self.gate_out = nn.Linear(c_z, c_z)
        self.proj = nn.Linear(c_hidden, c_z)

    def forward(self, z, mask):
        zn = self.norm_in(z)
        pair_mask = (mask[:, :, None] * mask[:, None, :])[..., None]
        a = self.left(zn) * torch.sigmoid(self.gate_l(zn)) * pair_mask
        b = self.right(zn) * torch.sigmoid(self.gate_r(zn)) * pair_mask
        if self.outgoing:
            out = torch.einsum("bikc,bjkc->bijc", a, b)
        else:
            out = torch.einsum("bkic,bkjc->bijc", a, b)
        return self.proj(self.norm_out(out)) * torch.sigmoid(self.gate_out(zn))


class EvoformerBlock(nn.Module):
    def __init__(self, c_s: int, c_z: int, n_head: int = 8, triangle: bool = True):
        super().__init__()
        self.att = PairBiasedAttention(c_s, c_z, n_head)
        self.s_transition = Transition(c_s)
        self.outer = OuterProductUpdate(c_s, c_z)
        self.triangle = triangle
        if triangle:
            self.tri_out = TriangleMultiplication(c_z, outgoing=True)
            self.tri_in = TriangleMultiplication(c_z, outgoing=False)
        self.z_transition = Transition(c_z)

    def forward(self, s, z, mask):
        s = s + self.att(s, z, mask)
        s = s + self.s_transition(s)
        z = z + self.outer(s, mask)
        if self.triangle:
            z = z + self.tri_out(z, mask)
            z = z + self.tri_in(z, mask)
        z = z + self.z_transition(z)
        return s, z


class InvariantPointAttention(nn.Module):
    """IPA (AF2 alg. 22): scalar + point attention in local frames, plus pair bias."""

    def __init__(self, c_s: int, c_z: int, n_head: int = 8, c_hidden: int = 16,
                 n_qk_point: int = 4, n_v_point: int = 8):
        super().__init__()
        self.n_head, self.c_hidden = n_head, c_hidden
        self.n_qk_point, self.n_v_point = n_qk_point, n_v_point
        self.to_q = nn.Linear(c_s, n_head * c_hidden, bias=False)
        self.to_kv = nn.Linear(c_s, 2 * n_head * c_hidden, bias=False)
        self.to_q_pt = nn.Linear(c_s, n_head * n_qk_point * 3, bias=False)
        self.to_kv_pt = nn.Linear(c_s, n_head * (n_qk_point + n_v_point) * 3, bias=False)
        self.to_bias = nn.Linear(c_z, n_head, bias=False)
        self.head_weight = nn.Parameter(torch.full((n_head,), math.log(math.e - 1)))
        self.proj = nn.Linear(n_head * (c_hidden + c_z + n_v_point * 4), c_s)

    def forward(self, s, z, rot, trans, mask):
        b, n, _ = s.shape
        h, c = self.n_head, self.c_hidden
        q = self.to_q(s).view(b, n, h, c)
        k, v = self.to_kv(s).view(b, n, h, 2 * c).chunk(2, dim=-1)
        q_pt = self.to_q_pt(s).view(b, n, h, self.n_qk_point, 3)
        kv_pt = self.to_kv_pt(s).view(b, n, h, self.n_qk_point + self.n_v_point, 3)
        k_pt, v_pt = kv_pt.split([self.n_qk_point, self.n_v_point], dim=-2)

        def to_global(p):   # local -> global using each token's frame
            return torch.einsum("bnij,bnhpj->bnhpi", rot, p) + trans[:, :, None, None, :]

        q_pt_g, k_pt_g, v_pt_g = to_global(q_pt), to_global(k_pt), to_global(v_pt)

        att = torch.einsum("bihc,bjhc->bhij", q, k) / math.sqrt(c)
        bias = self.to_bias(z).permute(0, 3, 1, 2)
        pt_dist = ((q_pt_g[:, :, None] - k_pt_g[:, None, :]) ** 2).sum(-1).sum(-1)
        gamma = Fn.softplus(self.head_weight)[None, :, None, None]
        w_c = math.sqrt(2.0 / (9.0 * self.n_qk_point))
        att = att * math.sqrt(1 / 3) + bias * math.sqrt(1 / 3)
        att = att - 0.5 * gamma * w_c * pt_dist.permute(0, 3, 1, 2) * math.sqrt(1 / 3)
        att = att.masked_fill(mask[:, None, None, :] < 0.5, torch.finfo(att.dtype).min)
        att = att.softmax(dim=-1)

        out_scalar = torch.einsum("bhij,bjhc->bihc", att, v).reshape(b, n, -1)
        out_pair = torch.einsum("bhij,bijc->bihc", att, z).reshape(b, n, -1)
        out_pt_g = torch.einsum("bhij,bjhpd->bihpd", att, v_pt_g)
        # back to local frames
        out_pt = torch.einsum("bnji,bnhpj->bnhpi", rot, out_pt_g - trans[:, :, None, None, :])
        norm = out_pt.norm(dim=-1).reshape(b, n, -1)
        out = torch.cat([out_scalar, out_pair, out_pt.reshape(b, n, -1), norm], dim=-1)
        return self.proj(out)


class BackboneUpdate(nn.Module):
    """Predict a frame update: quaternion-style rotation (b, c, d) plus a translation."""

    def __init__(self, c_s: int):
        super().__init__()
        self.linear = nn.Linear(c_s, 6)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, s, rot, trans):
        out = self.linear(s)
        bcd, t = out[..., :3], out[..., 3:]
        ones = torch.ones_like(bcd[..., :1])
        quat = torch.cat([ones, bcd], dim=-1)
        quat = quat / quat.norm(dim=-1, keepdim=True)
        a, bq, c, d = quat.unbind(-1)
        upd = torch.stack([
            a * a + bq * bq - c * c - d * d, 2 * (bq * c - a * d), 2 * (bq * d + a * c),
            2 * (bq * c + a * d), a * a - bq * bq + c * c - d * d, 2 * (c * d - a * bq),
            2 * (bq * d - a * c), 2 * (c * d + a * bq), a * a - bq * bq - c * c + d * d,
        ], dim=-1).view(*s.shape[:-1], 3, 3)
        new_rot = torch.einsum("bnij,bnjk->bnik", rot, upd)
        new_trans = trans + torch.einsum("bnij,bnj->bni", rot, t)
        return new_rot, new_trans


class AtomFlow(nn.Module):
    """x_hat_1: noisy token positions + conditioning -> predicted token frames."""

    def __init__(self, c_s: int = 256, c_z: int = 128, n_blocks: int = 8, n_ipa: int = 4,
                 n_head: int = 8, token_feat_dim: int = 0, pair_feat_dim: int = 0,
                 triangle: bool = True, n_dist_bins: int = 64):
        super().__init__()
        self.n_ipa = n_ipa
        bins = distance_bins(n_dense=24, n_sparse=n_dist_bins - 24)
        self.register_buffer("dist_bins", bins)
        n_bin = len(bins) + 1

        self.t_embed = FourierEmbedding(64)
        self.s_in = nn.Linear(token_feat_dim + 64, c_s)
        self.z_token_left = nn.Linear(token_feat_dim, c_z)
        self.z_token_right = nn.Linear(token_feat_dim, c_z)
        self.z_pair_in = nn.Linear(pair_feat_dim, c_z)
        self.z_dist_in = nn.Linear(n_bin, c_z)
        self.z_t_in = nn.Linear(64, c_z)

        self.blocks = nn.ModuleList(
            [EvoformerBlock(c_s, c_z, n_head, triangle) for _ in range(n_blocks)])
        self.ipa = InvariantPointAttention(c_s, c_z, n_head)   # shared weights across blocks
        self.ipa_norm = nn.LayerNorm(c_s)
        self.ipa_transition = Transition(c_s)
        self.bb_update = BackboneUpdate(c_s)
        self.aux_head = nn.Linear(c_z, n_bin)
        # Metal-protein coordination head. The protein is being designed, so coordination
        # cannot be given as an input; the model has to decide which residue coordinates the
        # metal and how far away it sits. Two outputs per pair: a contact logit and a
        # distance in Angstrom.
        self.coord_head = nn.Linear(c_z, 2)

    def encode_distances(self, pos, mask):
        d = torch.cdist(pos, pos)
        idx = torch.bucketize(d, self.dist_bins)
        onehot = Fn.one_hot(idx, len(self.dist_bins) + 1).to(pos.dtype)
        pair_mask = (mask[:, :, None] * mask[:, None, :])[..., None]
        return self.z_dist_in(onehot) * pair_mask

    def forward(self, pos, t, token_feat, pair_feat, mask, triplets, is_ligand):
        """Returns dict(frames=[(rot, trans) per IPA block], positions=..., aux_logits=...)."""
        temb = self.t_embed(t)
        s = self.s_in(torch.cat([token_feat, temb[:, None, :].expand(-1, pos.shape[1], -1)],
                                dim=-1)) * mask[..., None]
        z = (self.z_token_left(token_feat)[:, :, None, :]
             + self.z_token_right(token_feat)[:, None, :, :]
             + self.z_pair_in(pair_feat)
             + self.encode_distances(pos, mask)
             + self.z_t_in(temb)[:, None, None, :])
        z = z * (mask[:, :, None] * mask[:, None, :])[..., None]

        for block in self.blocks:
            s, z = block(s, z, mask)
        aux_logits = self.aux_head(z)
        aux_logits = 0.5 * (aux_logits + aux_logits.transpose(1, 2))   # symmetric distogram
        coord_out = self.coord_head(z)
        coord_out = 0.5 * (coord_out + coord_out.transpose(1, 2))      # symmetric in (i, j)

        # IPA stack: start from identity rotations at the current (noisy) positions.
        rot = torch.eye(3, device=pos.device, dtype=pos.dtype)
        rot = rot.expand(pos.shape[0], pos.shape[1], 3, 3).contiguous()
        trans = pos
        frames = []
        for _ in range(self.n_ipa):
            s = s + self.ipa(s, z, rot, trans, mask)
            s = self.ipa_norm(s)
            s = s + self.ipa_transition(s)
            rot, trans = self.bb_update(s, rot.detach(), trans)   # stop-grad on rotations (AF2)
            frames.append((rot, trans * mask[..., None]))

        # Note: ligand-atom rotations are NOT the ones predicted here -- they are defined by
        # the atom triplet of the predicted positions (paper sec. 4.3 / App. A.2). That
        # substitution is done in flow.resolve_frames, in float32, because normalising a
        # frame in bfloat16 costs more precision than an Angstrom-scale loss can afford.
        return dict(frames=frames, positions=frames[-1][1], aux_logits=aux_logits,
                    coord_logits=coord_out[..., 0], coord_dist=coord_out[..., 1])


def build_model(cfg: dict, token_feat_dim: int, pair_feat_dim: int) -> AtomFlow:
    return AtomFlow(c_s=cfg["c_s"], c_z=cfg["c_z"], n_blocks=cfg["n_blocks"],
                    n_ipa=cfg["n_ipa"], n_head=cfg["n_head"],
                    token_feat_dim=token_feat_dim, pair_feat_dim=pair_feat_dim,
                    triangle=cfg.get("triangle", True),
                    n_dist_bins=cfg.get("n_dist_bins", 64))
