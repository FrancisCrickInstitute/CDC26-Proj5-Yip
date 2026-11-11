"""Optional xyz2mol_tm bridge: emit a chemical-graph PROPOSAL, never training labels."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path


def propose(xyz, charge, out):
    from rdkit import Chem
    try:
        from xyz2mol_tm.huckel_to_smiles.xyz2mol_tmc import get_tmc_mol
    except ImportError as exc:
        raise RuntimeError('Install jensengroup/xyz2mol_tm and its documented dependencies in a separate preparation environment.') from exc
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    lines = Path(xyz).read_text().splitlines()
    try:
        n = int(lines[0])
        symbols = [row.split()[0] for row in lines[2:2+n]]
        if len(symbols) != n:
            raise ValueError('Atom count mismatch')
        for row in lines[2:2+n]:
            if len(row.split()) != 4:
                raise ValueError('XYZ rows must contain element x y z')
            [float(v) for v in row.split()[1:]]
    except (IndexError, ValueError) as exc:
        raise ValueError('Invalid XYZ file.') from exc
    # Upstream code chooses a single TMC center. Do not silently process clusters.
    transition = set(range(21,31)) | set(range(39,49)) | set(range(72,81))
    centers = [s for s in symbols if Chem.GetPeriodicTable().GetAtomicNumber(s) in transition]
    if len(centers) != 1:
        raise ValueError('This bridge supports one transition-metal center per capped complex.')
    mol = get_tmc_mol(str(Path(xyz).resolve()), int(charge), with_stereo=False)
    if mol is None:
        raise RuntimeError('xyz2mol_tm produced no molecule.')
    Chem.SanitizeMol(mol)
    try:
        version = importlib.metadata.version('xyz2mol_tm')
    except importlib.metadata.PackageNotFoundError:
        version = 'source_checkout'
    result = {
        'status': 'proposal_requires_review', 'smiles': Chem.MolToSmiles(mol),
        'overall_charge_input': charge, 'xyz_sha256': hashlib.sha256(Path(xyz).read_bytes()).hexdigest(),
        'tool': 'https://github.com/jensengroup/xyz2mol_tm', 'version': version,
        'limitations': ['Atom order and coordinates are not preserved by the upstream SMILES roundtrip.',
                        'Create and verify an explicit atom map before transferring to the bound structure.',
                        'Check protonation, total charge, donor identities and stereochemistry.',
                        'Use a chemically capped local complex, not an entire protein or an uncapped fragment.'],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--xyz', required=True)
    parser.add_argument('--charge', type=int, required=True)
    parser.add_argument('--out', required=True)
    print(json.dumps(propose(**vars(parser.parse_args())), indent=2))
