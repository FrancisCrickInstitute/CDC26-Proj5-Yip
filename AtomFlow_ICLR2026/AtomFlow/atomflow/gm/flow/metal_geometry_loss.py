"""Differentiable reference geometry losses on represented atoms only.

Each record is supervised separately; no reference distances enter model inputs.
Indices refer to final representative-atom coordinates [N,3], or [...,N,3].
Protein side-chain atoms must not be substituted with C-alpha coordinates.
"""
import torch
import torch.nn.functional as F


def metal_geometry_loss(pred, reference, sites):
    if pred.shape != reference.shape or pred.shape[-1] != 3:
        raise ValueError('Prediction and reference must have matching [..., N, 3] shapes.')
    if not torch.isfinite(reference).all() or not torch.isfinite(pred).all():
        raise ValueError('Nonfinite coordinates in geometry loss.')
    zero = pred.sum() * 0.0
    distances, angles, planes = [], [], []
    n = pred.shape[-2]
    for site in sites:
        if not site.get('reviewed') or not site.get('source'):
            raise ValueError('Geometry targets need reviewed=true and source.')
        indices = [site['metal']] + site['donors']
        if len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < n for i in indices):
            raise ValueError('Invalid or duplicated geometry site indices.')
        if not site['donors']:
            continue
        m, donors = site['metal'], site['donors']
        p = pred[..., donors, :] - pred[..., m:m+1, :]
        r = reference[..., donors, :] - reference[..., m:m+1, :]
        rd = torch.linalg.vector_norm(r, dim=-1)
        if torch.any(rd < 1e-4):
            raise ValueError('Degenerate reference metal-donor distance.')
        distances.append(F.smooth_l1_loss(torch.linalg.vector_norm(p, dim=-1), rd))
        if len(donors) >= 2:
            pn, rn = F.normalize(p, dim=-1, eps=1e-6), F.normalize(r, dim=-1, eps=1e-6)
            i, j = torch.triu_indices(len(donors), len(donors), 1, device=pred.device)
            angles.append(F.mse_loss((pn @ pn.transpose(-1, -2))[..., i, j],
                                     (rn @ rn.transpose(-1, -2))[..., i, j]))
        if site.get('geometry') == 'square_planar':
            if len(donors) != 4:
                raise ValueError('square_planar requires four explicitly mapped donors.')
            # Smallest singular value gives squared RMS distance to the best-fit plane.
            # svdvals avoids unstable gradients through arbitrary singular vectors.
            psite = pred[..., indices, :]
            centered = psite - psite.mean(dim=-2, keepdim=True)
            planes.append((torch.linalg.svdvals(centered)[..., -1].square() / 5).mean())
    mean = lambda xs: torch.stack(xs).mean() if xs else zero
    result = {'metal_distance': mean(distances), 'metal_angle': mean(angles),
              'metal_planarity': mean(planes)}
    result['metal_geometry'] = sum(result.values())
    return result
