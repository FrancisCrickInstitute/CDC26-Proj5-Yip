import dataclasses
from rdkit import Chem
from rdkit.Chem.rdchem import BondType as BT
from rdkit.Chem import AllChem, GetPeriodicTable, RemoveHs
from rdkit.Geometry import Point3D
import logging
import numpy as np
from entity.molecule_constants import *
import entity.entity_constants as ec
import networkx as nx
logger = logging.getLogger(__name__)


def safe_index_one_hot(l, e):
    """ Return index of element e in list l. If e is not present, return the last index """
    res = [0 for i in range(len(l))]
    try:
        idx = l.index(e)
    except:
        idx = len(l) - 1
    res[idx] = 1
    return res


def mol_from_file(input_file: str, sanitize=True, calc_charges=True, remove_hs=True):
    if input_file.endswith('.mol2'):
        mol = Chem.MolFromMol2File(input_file, sanitize=sanitize, removeHs=remove_hs)
    elif input_file.endswith('.sdf'):
        supplier = Chem.SDMolSupplier(input_file, sanitize=sanitize, removeHs=remove_hs)
        mol = supplier[0]
        if mol is None and sanitize:
            # PATCHED-METAL-SANITIZE: metal-donor bonds written as plain bonds push
            # donor atoms over their permitted valence (HEM/HEC/B12/MOS). Retry with
            # the valence check disabled rather than discarding the molecule.
            from rdkit.Chem import SanitizeFlags as _SF
            mol = Chem.SDMolSupplier(input_file, sanitize=False,
                                     removeHs=False)[0]
            if mol is not None:
                Chem.SanitizeMol(mol, sanitizeOps=_SF.SANITIZE_ALL ^
                                 _SF.SANITIZE_PROPERTIES)
                mol.SetProp('_metal_lenient_sanitize', '1')
                logger.warning(
                    'lenient sanitization (valence check skipped) for %s; derived '
                    'per-atom properties on donor atoms are unreliable', input_file)
    elif input_file.endswith('.smiles'):
        smiles = input_file.replace('.smiles', '')
        mol = Chem.MolFromSmiles(smiles)
        mol = Chem.AddHs(mol)
        AllChem.EmbedMolecule(mol, randomSeed=42)
        AllChem.UFFOptimizeMolecule(mol)
    elif input_file.endswith('.pdbqt'):
        with open(input_file) as file:
            pdbqt_data = file.readlines()
        pdb_block = ''
        for line in pdbqt_data:
            pdb_block += '{}\n'.format(line[:66])
        mol = Chem.MolFromPDBBlock(pdb_block, sanitize=sanitize, removeHs=remove_hs)
    elif input_file.endswith('.pdb'):
        mol = Chem.MolFromPDBFile(input_file, sanitize=sanitize, removeHs=remove_hs)
    else:
        raise ValueError('Expect the format of the molecule_file to be '
                         'one of .mol2, .sdf, .pdbqt, .smiles, and .pdb, got {}'.format(input_file))

    try:
        if (sanitize or calc_charges) and not mol.HasProp('_metal_lenient_sanitize'):
            Chem.SanitizeMol(mol)

        if calc_charges:
            # Compute Gasteiger charges on the molecule.
            try:
                AllChem.ComputeGasteigerCharges(mol)
            except:
                logger.warning('Unable to compute charges for the molecule.')

        if remove_hs:
            _lenient = mol.HasProp('_metal_lenient_sanitize')
            mol = Chem.RemoveHs(mol, sanitize=sanitize and not _lenient)
            if _lenient:
                mol.SetProp('_metal_lenient_sanitize', '1')
                # RemoveHs without sanitization leaves RingInfo uninitialised,
                # which mol_extra_featurizer needs (GetRingInfo().NumAtomRings).
                # FastFindRings restores it without the valence check.
                Chem.FastFindRings(mol)
    except Exception as e:
        logger.warning(e)
        logger.warning("RDKit was unable to read the molecule.")
        return None

    return mol


def mol_extra_featurizer(mol):
    ringinfo = mol.GetRingInfo()
    atom_features_list = []
    for idx, atom in enumerate(mol.GetAtoms()):
        atom_features_list.append(
            safe_index_one_hot(allowable_features['possible_chirality_list'], str(atom.GetChiralTag())) + \
            safe_index_one_hot(allowable_features['possible_degree_list'], atom.GetTotalDegree()) + \
            safe_index_one_hot(allowable_features['possible_formal_charge_list'], atom.GetFormalCharge()) + \
            safe_index_one_hot(allowable_features['possible_implicit_valence_list'], atom.GetImplicitValence()) + \
            safe_index_one_hot(allowable_features['possible_numH_list'], atom.GetTotalNumHs()) + \
            safe_index_one_hot(allowable_features['possible_number_radical_e_list'], atom.GetNumRadicalElectrons()) + \
            safe_index_one_hot(allowable_features['possible_hybridization_list'], str(atom.GetHybridization())) + \
            safe_index_one_hot(allowable_features['possible_is_aromatic_list'], atom.GetIsAromatic()) + \
            safe_index_one_hot(allowable_features['possible_numring_list'], ringinfo.NumAtomRings(idx)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring3_list'], ringinfo.IsAtomInRingOfSize(idx, 3)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring4_list'], ringinfo.IsAtomInRingOfSize(idx, 4)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring5_list'], ringinfo.IsAtomInRingOfSize(idx, 5)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring6_list'], ringinfo.IsAtomInRingOfSize(idx, 6)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring7_list'], ringinfo.IsAtomInRingOfSize(idx, 7)) + \
            safe_index_one_hot(allowable_features['possible_is_in_ring8_list'], ringinfo.IsAtomInRingOfSize(idx, 8))
        )

    return np.array(atom_features_list, dtype=np.float32)


def mol_pair_featurizer(mol): 
    mol_num_atoms = mol.GetNumAtoms()
    pair_feat = np.zeros((mol_num_atoms, mol_num_atoms, pair_feat_num), dtype=np.float32)
    edges = np.zeros((mol_num_atoms, mol_num_atoms, ec.edge_type_num), dtype=np.float32)
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        # PATCHED-METAL: total lookup. RDKit DATIVE (HEM/HEC/CLA/B12) and any future
        # bond type fall back to slot 0 (UNSPECIFIED). Do NOT add keys to bond_types:
        # pair_feat_num = len(bond_types) would grow pair_dim beyond the checkpoint.
        edge_type = bond_types.get(bond.GetBondType(), 0)
        pair_feat[start, end, edge_type] = 1
        pair_feat[end, start, edge_type] = 1
        edges[start, end, ec.edge_type_order["lig_bond"]] = 1
        edges[end, start, ec.edge_type_order["lig_bond"]] = 1
    return pair_feat, edges

def mol_make_fape_frame_idx(mol):
    def find_possible_frames(G, node):
        paths = []
        neighbors = list(G.neighbors(node))
        degree = len(neighbors)
        
        if degree == 1:
            neighbor = neighbors[0]
            for second_neighbor in G.neighbors(neighbor):
                if second_neighbor != node:
                    paths.append((neighbor, node, second_neighbor))
        else:
            for i in range(degree):
                for j in range(i + 1, degree):
                    neighbor1 = neighbors[i]
                    neighbor2 = neighbors[j]
                    paths.append((neighbor1, node, neighbor2))
                    paths.append((neighbor2, node, neighbor1))
                    
        return paths
    canonical_rank = Chem.CanonicalRankAtoms(mol)
    G = nx.Graph()
    G.add_nodes_from(canonical_rank)
    rank2id = np.zeros(len(canonical_rank), dtype=np.int32)
    for idx in range(len(canonical_rank)):
        rank2id[canonical_rank[idx]] = idx
    for bond in mol.GetBonds():
        start, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        G.add_edge(canonical_rank[start], canonical_rank[end])
    fape_frame_idx = []
    for idx in range(len(canonical_rank)):
        paths = find_possible_frames(G, canonical_rank[idx])
        paths.sort()
        if not paths:
            # PATCHED-METAL: fewer than two graph-reachable neighbours (bare metal
            # ion, single-atom fragment) means no (u,x,v) triplet exists. Emit a
            # self-triple sentinel rather than raising IndexError; make_mol_rigid
            # detects it and leaves the token on its identity rotation.
            #
            # Why [i,i,i] and not -1: make_complex_feature (data_pipeline.py:160)
            # stores `entity_feat["fape_frame_idx"] + pos` when it concatenates
            # entities, so a -1 becomes pos-1 -- a VALID index into the preceding
            # entity. It would gather a real token and build a plausible wrong
            # frame, which is precisely the silent failure we are removing. A
            # self-triple is invariant under that uniform offset, so it stays
            # detectable after concatenation, which is where make_mol_rigid runs.
            fape_frame_idx.append([idx, idx, idx])
            continue
        fape_frame_idx.append(list(rank2id[x] for x in paths[0]))
        # print(idx, list(rank2id[x] for x in paths[0]))
    return np.array(fape_frame_idx, dtype=np.int32)
