"""Versioned, explicit atom features; no element-to-geometry assumptions."""
import numpy as np
from rdkit import Chem

FEATURE_VERSION = 1
ATOM_FEATURE_DIM = 127
METAL_ATOMIC_NUMBERS = frozenset(
    [3, 4, 11, 12, 13, 19, 20, 31, 37, 38, 49, 50, 55, 56, 81, 82, 83, 87, 88]
    + list(range(21, 31)) + list(range(39, 49))
    + list(range(57, 81)) + list(range(89, 117))
)


def is_metal(atomic_number):
    return int(atomic_number) in METAL_ATOMIC_NUMBERS


def atom_features(mol, oxidation_states=None):
    """[N,127]: element onehot(0 unknown), metal, charge/value+mask,
    oxidation/value+mask, unspecified/square-planar/other stereo.

    Oxidation states are explicit annotations, NEVER inferred from formal charge.
    Square-planar permutations are encoded as pair relations in coordination_features.
    Protein tokens are zero padded by the complex assembler, not assigned an element.
    """
    oxidation_states = oxidation_states or {}
    features = np.zeros((mol.GetNumAtoms(), ATOM_FEATURE_DIM), np.float32)
    for atom in mol.GetAtoms():
        i, z = atom.GetIdx(), atom.GetAtomicNum()
        if not 1 <= z <= 118:
            raise ValueError('Dummy/unknown atoms require explicit preparation.')
        features[i, z] = 1
        features[i, 119] = is_metal(z)
        features[i, 120:122] = (atom.GetFormalCharge() / 8.0, 1)
        oxidation = oxidation_states.get(str(i), oxidation_states.get(i))
        if oxidation is not None:
            if not is_metal(z) or not isinstance(oxidation, int) or not -8 <= oxidation <= 8:
                raise ValueError('Invalid explicitly annotated metal oxidation state.')
            features[i, 122:124] = (oxidation / 8.0, 1)
        tag = atom.GetChiralTag()
        stereo = 0 if tag == Chem.ChiralType.CHI_UNSPECIFIED else (
            1 if tag == Chem.ChiralType.CHI_SQUAREPLANAR else 2)
        features[i, 124 + stereo] = 1
    return features
