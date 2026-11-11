"""Prepare one mapped protein/metal-ligand reference for local fine-tuning.

The SDF heavy-atom order is authoritative. A required mapping joins it to a chosen
PDB/mmCIF MODEL and altloc. Experimental coordinates are never re-embedded.
No proximity-based contacts are promoted to coordination labels automatically.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'atomflow'))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_selected_structure(path, model_index=0, altloc='A', chains=None):
    from Bio.PDB import PDBParser, MMCIFParser, PDBIO, Select
    from entity.residue_constants import restype_3to1
    parser = MMCIFParser(QUIET=True) if Path(path).suffix.lower() in ('.cif', '.mmcif') else PDBParser(QUIET=True)
    models = list(parser.get_structure('source', str(path)).get_models())
    if not 0 <= model_index < len(models):
        raise ValueError('model_index outside available MODELs.')
    model = models[model_index]
    atoms, residue_ids = {}, []
    for chain in model:
        if chains and chain.id not in chains:
            continue
        for residue in chain:
            for atom in residue.get_unpacked_list():
                selected_altloc = atom.get_altloc().strip()
                if selected_altloc and selected_altloc != altloc:
                    continue
                key = (chain.id, residue.resname, residue.id[1], residue.id[2].strip(), atom.name)
                if key in atoms:
                    raise ValueError(f'Ambiguous atom selector: {key}')
                atoms[key] = atom
            if residue.id[0] == ' ' and residue.resname in restype_3to1 and 'CA' in residue:
                residue_ids.append([chain.id, residue.resname, residue.id[1], residue.id[2].strip()])
    class ProteinSelection(Select):
        def accept_chain(self, chain):
            return not chains or chain.id in chains
        def accept_residue(self, residue):
            return residue.id[0] == ' ' and residue.resname in restype_3to1
        def accept_atom(self, atom):
            return not atom.get_altloc().strip() or atom.get_altloc().strip() == altloc
    writer, stream = PDBIO(), io.StringIO()
    writer.set_structure(model)
    writer.save(stream, select=ProteinSelection())
    return atoms, residue_ids, stream.getvalue()


def prepare(structure, ligand_sdf, atom_map, out, annotations=None, model_index=0,
            altloc='A', chains=None, source_kind='experimental', tolerance=0.05):
    from rdkit import Chem
    from entity import entity
    from entity.metal_features import is_metal, FEATURE_VERSION
    from data.data_pipeline import make_entity_features, make_complex_feature
    from metal_support import annotate_molecule_features
    from gm.flow.metal_geometry_loss import metal_geometry_loss
    import torch
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'Refusing to overwrite prepared dataset: {out}')
    mapping = json.loads(Path(atom_map).read_text())
    ann = json.loads(Path(annotations).read_text()) if annotations else {}
    if set(ann) - {'inputs', 'geometry_sites', 'protein_coordination_labels'}:
        raise ValueError('Unrecognized annotation sections.')
    # Reject explicit H so the mapping can never silently change when H is removed.
    mols = list(Chem.SDMolSupplier(str(ligand_sdf), removeHs=False))
    if len(mols) != 1 or mols[0] is None:
        raise ValueError('Supply exactly one valid SDF molecule.')
    mol = mols[0]
    if any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        raise ValueError('Use a heavy-atom-only mapped SDF.')
    if mol.GetNumConformers() != 1:
        raise ValueError('SDF must contain one bound conformer.')
    if not any(is_metal(a.GetAtomicNum()) for a in mol.GetAtoms()):
        raise ValueError('Reference ligand contains no metal.')
    n = mol.GetNumAtoms()
    if len(mapping) != n or sorted(r['ligand_index'] for r in mapping) != list(range(n)):
        raise ValueError('atom_map must cover each SDF atom exactly once.')
    atoms, residue_ids, protein_pdb = read_selected_structure(structure, model_index, altloc, chains)
    reference = np.asarray(mol.GetConformer().GetPositions())
    if not np.isfinite(reference).all():
        raise ValueError('Nonfinite ligand coordinates.')
    seen, mapped_ids = set(), set()
    for record in mapping:
        i = record['ligand_index']
        key = (record['chain'], record['resname'], record['resid'], record.get('icode', ''), record['atom'])
        if key in seen or key not in atoms:
            raise ValueError(f'Missing/duplicate atom mapping: {key}')
        seen.add(key)
        atom = atoms[key]
        if atom.element.upper() != mol.GetAtomWithIdx(i).GetSymbol().upper():
            raise ValueError(f'Element mismatch at ligand atom {i}.')
        if (atom.occupancy or 0) <= 0:
            raise ValueError(f'Mapped atom {i} has zero/unknown occupancy.')
        error = np.linalg.norm(reference[i] - atom.coord)
        if error > tolerance:
            raise ValueError(f'Coordinate-frame mismatch at atom {i}: {error:.3f} A.')
        mapped_ids.add(key)
    proteins = entity.entity_from_pdb_string(protein_pdb)
    if len(proteins) != 1 or len(proteins[0].token_type) == 0:
        raise ValueError('No supported protein residues in selected MODEL/chains.')
    protein = make_entity_features(proteins[0])
    ligand = make_entity_features(entity.entity_from_mol(mol))
    annotate_molecule_features(mol, ligand, ann.get('inputs'))
    raw = make_complex_feature([protein, ligand])
    offset = len(protein['target_feat'])
    sites = ann.get('geometry_sites', [])
    # Validate labels against the ligand atom order before applying the token offset.
    metal_geometry_loss(torch.tensor(reference), torch.tensor(reference), sites)
    for site in sites:
        if not is_metal(mol.GetAtomWithIdx(site['metal']).GetAtomicNum()):
            raise ValueError('Geometry site center is not a metal.')
        if site.get('geometry') == 'square_planar':
            points = reference[[site['metal']] + site['donors']]
            rms = np.linalg.svd(points-points.mean(0), compute_uv=False)[-1] / np.sqrt(len(points))
            if rms > 0.20:
                raise ValueError('square_planar reference is not planar within 0.20 A.')
    global_sites = [dict(s, metal=s['metal']+offset, donors=[d+offset for d in s['donors']]) for s in sites]
    candidates = []
    for a in mol.GetAtoms():
        if not is_metal(a.GetAtomicNum()):
            continue
        for key, atom in atoms.items():
            if key in mapped_ids or atom.element.upper() not in ('N','O','S','SE'):
                continue
            distance = float(np.linalg.norm(reference[a.GetIdx()] - atom.coord))
            if distance <= 3.5:
                candidates.append({'metal_ligand_index': a.GetIdx(), 'atom_selector': list(key),
                                   'distance_A': distance, 'status': 'candidate_only'})
    metadata = {
        'feature_version': FEATURE_VERSION, 'source_kind': source_kind,
        'structure': str(Path(structure).resolve()), 'structure_sha256': sha256(structure),
        'ligand_sdf_sha256': sha256(ligand_sdf), 'atom_map_sha256': sha256(atom_map),
        'annotations_sha256': sha256(annotations) if annotations else None,
        'model_index': model_index, 'altloc': altloc, 'chains': chains,
        'ligand_token_offset': offset, 'protein_residues': residue_ids,
        'atom_map': mapping, 'inputs': ann.get('inputs', {}),
        'geometry_sites': global_sites, 'candidate_contacts': candidates,
        'protein_coordination_labels': ann.get('protein_coordination_labels', []),
        'limitations': ['Protein side-chain donor labels are retained but NOT represented by this backbone model.',
                        'Contacts within 3.5 A are candidates, not bond labels.',
                        'No assembly/symmetry expansion is performed; supply the intended assembly.'],
    }
    out.mkdir(parents=True)
    np.savez_compressed(out/'features.npz', **raw)
    (out/'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (out/'protein.pdb').write_text(protein_pdb)
    with Chem.SDWriter(str(out/'ligand.sdf')) as writer:
        writer.write(mol)
    print(f'Prepared {offset} protein tokens + {n} ligand atoms at {out}')
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('structure', 'ligand-sdf', 'atom-map', 'out'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--annotations')
    p.add_argument('--model-index', type=int, default=0)
    p.add_argument('--altloc', default='A')
    p.add_argument('--chains', nargs='+')
    p.add_argument('--source-kind', choices=['experimental','synthetic','generated'], default='experimental')
    args = p.parse_args()
    prepare(**vars(args))


if __name__ == '__main__':
    main()
