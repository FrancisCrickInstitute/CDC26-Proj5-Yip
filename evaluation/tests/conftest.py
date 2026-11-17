"""Synthetic fixtures: an ideal-geometry backbone and small 3D ligands."""

from __future__ import annotations

import numpy as np
import pytest

# Ideal protein backbone internal coordinates (Engh & Huber).
BOND_N_CA = 1.458
BOND_CA_C = 1.525
BOND_C_N = 1.329
ANGLE_N_CA_C = 111.2
ANGLE_CA_C_N = 116.2
ANGLE_C_N_CA = 121.7
HELIX_PHI = -57.0
HELIX_PSI = -47.0
SHEET_PHI = -139.0
SHEET_PSI = 135.0


def place_atom(a, b, c, bond_length, bond_angle_deg, torsion_deg):
    """Natural extension reference frame: place ``d`` given ``a, b, c``.

    The returned point satisfies ``|c - d| = bond_length``, angle ``b-c-d =
    bond_angle_deg`` and torsion ``a-b-c-d = torsion_deg``.
    """
    theta = np.radians(bond_angle_deg)
    chi = np.radians(torsion_deg)
    bc = c - b
    bc = bc / np.linalg.norm(bc)
    normal = np.cross(b - a, bc)
    normal = normal / np.linalg.norm(normal)
    frame = np.stack([bc, np.cross(normal, bc), normal])
    local = np.array([
        -bond_length * np.cos(theta),
        bond_length * np.sin(theta) * np.cos(chi),
        bond_length * np.sin(theta) * np.sin(chi),
    ])
    return c + local @ frame


def build_backbone(n_residues: int, phi: float = HELIX_PHI, psi: float = HELIX_PSI,
                   omega: float = 180.0):
    """Ideal-geometry backbone with constant torsions; returns ``(N, CA, C)``."""
    n = [np.array([0.0, 0.0, 0.0])]
    ca = [np.array([BOND_N_CA, 0.0, 0.0])]
    c = [place_atom(np.array([0.0, 1.0, 0.0]), n[0], ca[0], BOND_CA_C, ANGLE_N_CA_C, 0.0)]
    for _ in range(n_residues - 1):
        next_n = place_atom(n[-1], ca[-1], c[-1], BOND_C_N, ANGLE_CA_C_N, psi)
        next_ca = place_atom(ca[-1], c[-1], next_n, BOND_N_CA, ANGLE_C_N_CA, omega)
        next_c = place_atom(c[-1], next_n, next_ca, BOND_CA_C, ANGLE_N_CA_C, phi)
        n.append(next_n)
        ca.append(next_ca)
        c.append(next_c)
    return np.stack(n), np.stack(ca), np.stack(c)


def write_backbone_pdb(path, n, ca, c, res_name: str = "ALA", chain: str = "A",
                       first_res: int = 1):
    """Write N/CA/C records as a minimal PDB file."""
    lines = []
    serial = 1
    for index in range(n.shape[0]):
        for name, coord in (("N", n[index]), ("CA", ca[index]), ("C", c[index])):
            lines.append(
                f"ATOM  {serial:5d}  {name:<3s}{res_name:>4s} {chain}{first_res + index:4d}    "
                f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00  0.00          "
                f"{name[0]:>2s}"
            )
            serial += 1
    lines.append("TER")
    lines.append("END")
    from pathlib import Path

    Path(path).write_text("\n".join(lines) + "\n")
    return path


@pytest.fixture(scope="session")
def helix():
    """``(N, CA, C)`` of a 30-residue ideal alpha helix."""
    return build_backbone(30)


@pytest.fixture(scope="session")
def helix_pdb(tmp_path_factory, helix):
    path = tmp_path_factory.mktemp("structures") / "helix.pdb"
    return write_backbone_pdb(path, *helix)


@pytest.fixture(scope="session")
def sheet_pdb(tmp_path_factory):
    path = tmp_path_factory.mktemp("structures") / "sheet.pdb"
    return write_backbone_pdb(path, *build_backbone(30, SHEET_PHI, SHEET_PSI))


@pytest.fixture(scope="session")
def ligand():
    """Ethanol with an MMFF-relaxed 3D conformer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    AllChem.EmbedMolecule(mol, randomSeed=2026)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


@pytest.fixture(scope="session")
def benzene():
    """Benzene with an embedded 3D conformer."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles("c1ccccc1"))
    AllChem.EmbedMolecule(mol, randomSeed=2026)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


@pytest.fixture
def rng():
    return np.random.default_rng(2026)
