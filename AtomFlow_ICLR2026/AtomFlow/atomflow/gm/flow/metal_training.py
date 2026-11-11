"""Experimental adapter fine-tuning objective, not the paper's training recipe.

Noise follows the existing t=1 noise -> t=0 clean convention. Targets remain
outside the neural-network input dictionary. Batch size is one, with no crop.
"""
import torch
import torch.nn.functional as F

from entity import entity_constants as ec
from gm.flow.flow import rmsdalign
from gm.flow.metal_geometry_loss import metal_geometry_loss
from gm.flow.utils import compute_backbone
from openfold.utils.rigid_utils import Rigid
from utils.funcs import generate_Cbeta


MODEL_INPUT_KEYS = (
    'token_index', 'token_type', 'seq_mask', 'extra_feat', 'pair_feat',
    'entity_type', 'metal_atom_feat', 'metal_pair_feat', 'input_pos', 't',
    'fixed_mask', 'diffused_mask', 'sc_cb_pos', 'hint_pos', 'hint_mask',
)


def make_noisy_batch(fm, clean, t):
    if not 0 < t <= 1:
        raise ValueError('Training t must be in (0, 1].')
    # Existing postprocess is unbatched. Override its fixed-ligand mask for joint training.
    batch = fm.data_postprocess({k: v.clone() for k, v in clean.items()}, 0, 'train', t=t)
    batch['fixed_mask'].zero_()
    batch['diffused_mask'] = batch['seq_mask'].clone()
    return {k: batch[k].unsqueeze(0) for k in MODEL_INPUT_KEYS}


def predicted_atoms(output, batch):
    return compute_backbone(Rigid.from_tensor_7(output['final_rigids']),
                            output['psi'], batch['entity_type'].argmax(-1))[0]


def self_condition_positions(output, batch):
    atoms = predicted_atoms(output, batch)
    cb = generate_Cbeta(N=atoms[..., ec.atom_order['N'], :],
                        Ca=atoms[..., ec.atom_order['CA'], :],
                        C=atoms[..., ec.atom_order['C'], :])
    mol = batch['entity_type'][..., ec.entity_type_order['molecule']] == 1
    return torch.where(mol[..., None], atoms[..., ec.atom_order['*MolAtom'], :], cb).detach()


def training_loss(output, batch, clean, sites, geometry_weight=1., pair_weight=.1):
    """Aligned N/CA/C + ligand denoising, representative distances and metal geometry.

    Protein C-alpha and ligand atom coordinates are representative coordinates;
    they must not be confused with the pseudo-Cbeta coordinates used for noise.
    Alignment is detached, allowing a global rigid transform without fitting scale.
    Protein side-chain coordination is not modeled.
    """
    atoms = predicted_atoms(output, batch)[0]
    ref = clean['all_atom_positions']
    prot = clean['entity_type'][:, ec.entity_type_order['protein']] == 1
    mol = clean['entity_type'][:, ec.entity_type_order['molecule']] == 1
    mask = torch.zeros_like(clean['all_atom_mask'], dtype=torch.bool)
    for name in ('N', 'CA', 'C'):
        mask[:, ec.atom_order[name]] = prot
    mask[:, ec.atom_order['*MolAtom']] = mol
    mask &= clean['all_atom_mask'].bool()
    p, r = atoms[mask], ref[mask]
    with torch.no_grad():
        aligned = rmsdalign(p.detach(), r, eps=0.)
    is_protein = prot[:, None].expand_as(mask)[mask]
    # Coordinate losses use 10 A normalization; geometry loss uses A and cosines.
    backbone = F.smooth_l1_loss(p[is_protein] / 10., aligned[is_protein] / 10.)
    ligand = F.smooth_l1_loss(p[~is_protein] / 10., aligned[~is_protein] / 10.)
    rp = output['final_rigids'][0, :, 4:]
    rr = torch.where(mol[:, None], ref[:, ec.atom_order['*MolAtom'], :],
                     ref[:, ec.atom_order['CA'], :])
    i, j = torch.triu_indices(len(rp), len(rp), 1, device=rp.device)
    dp = torch.linalg.vector_norm(rp[i] - rp[j], dim=-1)
    dr = torch.linalg.vector_norm(rr[i] - rr[j], dim=-1)
    groups = (prot[i] & prot[j], mol[i] & mol[j], prot[i] != prot[j])
    pair_terms = [F.smooth_l1_loss(dp[g] / 10., dr[g] / 10.) for g in groups if g.any()]
    pair = torch.stack(pair_terms).mean()
    geometry = metal_geometry_loss(rp, rr, sites)
    result = dict(backbone_denoising=backbone, ligand_denoising=ligand, pair_distance=pair, **geometry)
    result['total'] = backbone + ligand + pair_weight * pair + geometry_weight * geometry['metal_geometry']
    return result
