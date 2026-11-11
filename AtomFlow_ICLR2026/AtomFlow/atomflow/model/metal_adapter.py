"""Additive, zero-initialized feature projections; fine-tuning is required."""
import torch
from torch import nn
from entity.metal_features import ATOM_FEATURE_DIM
from entity.coordination_features import PAIR_FEATURE_DIM


class MetalAdapter(nn.Module):
    def __init__(self, c_s, c_z):
        super().__init__()
        self.atom_s = nn.Linear(ATOM_FEATURE_DIM, c_s, bias=False)
        self.atom_zi = nn.Linear(ATOM_FEATURE_DIM, c_z, bias=False)
        self.atom_zj = nn.Linear(ATOM_FEATURE_DIM, c_z, bias=False)
        self.pair_z = nn.Linear(PAIR_FEATURE_DIM, c_z, bias=False)
        for parameter in self.parameters():
            nn.init.zeros_(parameter)

    def forward(self, atom_feat, pair_feat):
        dtype = self.atom_s.weight.dtype
        a, p = atom_feat.to(dtype), pair_feat.to(dtype)
        s = self.atom_s(a)
        z = self.atom_zi(a)[..., :, None, :] + self.atom_zj(a)[..., None, :, :]
        return s, z + self.pair_z(p)


def load_compatible_checkpoint(module, state):
    """Only missing adapter weights may be initialized; all other keys must match.

    Return True when loading an original checkpoint with a fresh (untrained) adapter.
    Shape mismatches and partial adapter checkpoints are errors.
    """
    expected = module.state_dict()
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    adapter = {k for k in expected if '.metal_adapter.' in k or k.startswith('metal_adapter.')}
    if extra or (missing and missing != adapter):
        raise RuntimeError(f'Checkpoint mismatch: missing={sorted(missing)}, extra={sorted(extra)}')
    complete = dict(state)
    for key in missing:
        complete[key] = torch.zeros_like(expected[key])
    module.load_state_dict(complete, strict=True)
    return bool(missing)
