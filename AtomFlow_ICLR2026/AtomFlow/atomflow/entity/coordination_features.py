"""Graph-derived coordination features, separated from measured target geometry."""
import numpy as np
from rdkit import Chem
from entity.metal_features import is_metal

PAIR_CHANNELS = ('donor_to_metal', 'metal_to_donor', 'metal_graph_bond',
                 'cis', 'trans', 'reviewed_coordination')
PAIR_FEATURE_DIM = len(PAIR_CHANNELS)
DATIVE_TYPES = frozenset(t for name in ('DATIVE', 'DATIVEL', 'DATIVER', 'DATIVEONE')
                        if (t := getattr(Chem.BondType, name, None)) is not None)


def _index(value, n):
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < n:
        raise ValueError(f'Atom index {value!r} is outside the heavy-atom ordering.')
    return value


def coordination_features(mol, annotations=None):
    """No distances are read here. Annotations must be available at inference too.

    Ordinary metal graph bonds are distinct from DATIVE/reviewed coordination.
    SP1/SP2/SP3 refer to RDKit neighbor order; implicit ligands are unsupported.
    Protein-donor annotations belong to the dataset labels until donor tokens exist.
    """
    n = mol.GetNumAtoms()
    feat = np.zeros((n, n, PAIR_FEATURE_DIM), np.float32)
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        mi = is_metal(mol.GetAtomWithIdx(i).GetAtomicNum())
        mj = is_metal(mol.GetAtomWithIdx(j).GetAtomicNum())
        if mi or mj:
            feat[i, j, 2] = feat[j, i, 2] = 1
        if bond.GetBondType() in DATIVE_TYPES:
            if mi == mj:
                raise ValueError('DATIVE feature requires exactly one metal endpoint.')
            metal, donor = (i, j) if mi else (j, i)
            feat[donor, metal, 0] = feat[metal, donor, 1] = 1
    across = {1: {(0, 2), (1, 3)}, 2: {(0, 1), (2, 3)}, 3: {(0, 3), (1, 2)}}
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() != Chem.ChiralType.CHI_SQUAREPLANAR:
            continue
        neighbors = [a.GetIdx() for a in atom.GetNeighbors()]
        perm = atom.GetIntProp('_chiralPermutation') if atom.HasProp('_chiralPermutation') else 0
        if len(neighbors) != 4 or perm not in across:
            raise ValueError('Square-planar stereo requires four explicit neighbors and SP1/2/3.')
        for a in range(4):
            for b in range(a + 1, 4):
                i, j = neighbors[a], neighbors[b]
                channel = 4 if (a, b) in across[perm] else 3
                feat[i, j, channel] = feat[j, i, channel] = 1
    for record in (annotations or {}).get('coordination', []):
        if not record.get('reviewed') or not record.get('source'):
            raise ValueError('Coordination inputs require reviewed=true and a source.')
        m, d = _index(record['metal'], n), _index(record['donor'], n)
        if not is_metal(mol.GetAtomWithIdx(m).GetAtomicNum()) or is_metal(mol.GetAtomWithIdx(d).GetAtomicNum()):
            raise ValueError('Coordination endpoints must be metal then nonmetal donor.')
        feat[d, m, 0] = feat[m, d, 1] = 1
        feat[d, m, 5] = feat[m, d, 5] = 1
    for record in (annotations or {}).get('stereo_relations', []):
        if not record.get('reviewed') or not record.get('source'):
            raise ValueError('Stereo inputs require reviewed=true and a source.')
        m = _index(record['metal'], n)
        i, j = (_index(x, n) for x in record['donors'])
        if len({m, i, j}) != 3 or not is_metal(mol.GetAtomWithIdx(m).GetAtomicNum()):
            raise ValueError('Invalid stereo center/donor indices.')
        for d in (i, j):
            if not (feat[m, d, 2] or feat[m, d, 1]):
                raise ValueError('Stereo relation references an unconnected donor.')
        relation = record['relation']
        if relation not in ('cis', 'trans'):
            raise ValueError('Relation must be cis or trans.')
        c = 3 if relation == 'cis' else 4
        if feat[i, j, 7 - c]:
            raise ValueError('Conflicting cis/trans annotations.')
        feat[i, j, c] = feat[j, i, c] = 1
    return feat
