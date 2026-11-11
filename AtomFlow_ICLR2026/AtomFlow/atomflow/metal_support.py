"""Configuration and annotation boundary for the optional metal extension."""
from entity.metal_features import ATOM_FEATURE_DIM, atom_features
from entity.coordination_features import PAIR_FEATURE_DIM, coordination_features


def configure_metal_mode(cfg):
    cfg.model.enable_metal = True
    names = ['metal_atom_feat', 'metal_pair_feat']
    for name in names:
        if name not in cfg.data.common.unsupervised_features:
            cfg.data.common.unsupervised_features.append(name)
    cfg.data.common.feat['metal_atom_feat'] = ['NUM_TOKEN', ATOM_FEATURE_DIM]
    cfg.data.common.feat['metal_pair_feat'] = ['NUM_TOKEN', 'NUM_TOKEN', PAIR_FEATURE_DIM]
    return cfg


def annotate_molecule_features(mol, features, annotations=None):
    annotations = annotations or {}
    # Reject unknown keys instead of accidentally feeding supervision as conditioning.
    allowed = {'oxidation_states', 'coordination', 'stereo_relations'}
    if set(annotations) - allowed:
        raise ValueError(f'Unsupported input annotations: {set(annotations) - allowed}')
    for record in annotations.get('coordination', []) + annotations.get('stereo_relations', []):
        if record.get('role') != 'input':
            raise ValueError('Only role=input annotations may enter the feature encoder.')
    features['metal_atom_feat'] = atom_features(mol, annotations.get('oxidation_states'))
    features['metal_pair_feat'] = coordination_features(mol, annotations)
    return features
