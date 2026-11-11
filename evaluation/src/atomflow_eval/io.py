"""Loading protein structures and ligand conformers.

Ligand SDFs produced by the ATOMFLOW data pipeline are heavy-atom only and do
not sanitize, so :func:`load_ligand` defaults to ``sanitize=False,
removeHs=False`` and sanitizes only on request.
"""

from __future__ import annotations

import gzip
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROTEIN_BACKBONE = ("N", "CA", "C")

_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V",
}


@dataclass
class Structure:
    """Flat, atom-indexed view of one model of a protein structure."""

    coords: np.ndarray      # (A, 3) float64, angstrom
    atom_name: np.ndarray   # (A,) <U4
    element: np.ndarray     # (A,) <U2, upper case
    res_name: np.ndarray    # (A,) <U3
    res_seq: np.ndarray     # (A,) int
    chain_id: np.ndarray    # (A,) <U4
    hetero: np.ndarray      # (A,) bool, True for HETATM records

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def select(self, mask: np.ndarray) -> "Structure":
        mask = np.asarray(mask, dtype=bool)
        return Structure(
            coords=self.coords[mask], atom_name=self.atom_name[mask],
            element=self.element[mask], res_name=self.res_name[mask],
            res_seq=self.res_seq[mask], chain_id=self.chain_id[mask],
            hetero=self.hetero[mask],
        )

    def polymer(self) -> "Structure":
        """Standard amino-acid residues only."""
        keep = np.isin(self.res_name, list(_THREE_TO_ONE)) & ~self.hetero
        return self.select(keep)

    def heavy(self) -> "Structure":
        return self.select(self.element != "H")

    def ca_coords(self) -> np.ndarray:
        """(L, 3) CA coordinates of standard residues, in file order."""
        poly = self.polymer()
        return poly.coords[poly.atom_name == "CA"]

    def sequence(self) -> str:
        poly = self.polymer()
        sel = poly.atom_name == "CA"
        return "".join(_THREE_TO_ONE.get(r, "X") for r in poly.res_name[sel])


@dataclass
class Backbone:
    """Per-residue N/CA/C coordinates with chain bookkeeping."""

    n: np.ndarray         # (L, 3)
    ca: np.ndarray        # (L, 3)
    c: np.ndarray         # (L, 3)
    chain_id: np.ndarray  # (L,)
    res_seq: np.ndarray   # (L,)

    def __len__(self) -> int:
        return int(self.ca.shape[0])


def _open(path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "r")


def load_structure(path, model: int = 0) -> Structure:
    """Read a PDB or mmCIF file (optionally gzipped) into a :class:`Structure`."""
    from Bio.PDB import MMCIFParser, PDBParser

    path = Path(path)
    stem = path.name[:-3] if path.name.endswith(".gz") else path.name
    is_cif = stem.lower().endswith((".cif", ".mmcif"))
    parser = MMCIFParser(QUIET=True) if is_cif else PDBParser(QUIET=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with _open(path) as handle:
            entity = parser.get_structure("s", handle)
    models = list(entity)
    if not models:
        raise ValueError(f"no models in {path}")
    return from_biopython(models[model])


def from_biopython(model) -> Structure:
    """Convert a Bio.PDB model to a :class:`Structure` (altloc A/blank only)."""
    coords, names, elems, resn, resi, chains, het = [], [], [], [], [], [], []
    for chain in model:
        for residue in chain:
            flag = residue.id[0]
            for atom in residue:
                if atom.get_altloc() not in (" ", "", "A"):
                    continue
                coords.append(atom.get_coord())
                names.append(atom.get_name())
                element = (atom.element or atom.get_name()[0]).strip().upper()
                elems.append(element)
                resn.append(residue.get_resname().strip())
                resi.append(int(residue.id[1]))
                chains.append(chain.id)
                het.append(flag.strip() not in ("", "W"))
    if not coords:
        raise ValueError("structure contains no atoms")
    return Structure(
        coords=np.asarray(coords, dtype=np.float64),
        atom_name=np.asarray(names, dtype="<U4"),
        element=np.asarray(elems, dtype="<U2"),
        res_name=np.asarray(resn, dtype="<U3"),
        res_seq=np.asarray(resi, dtype=int),
        chain_id=np.asarray(chains, dtype="<U4"),
        hetero=np.asarray(het, dtype=bool),
    )


def backbone(structure: Structure) -> Backbone:
    """Extract per-residue N/CA/C, dropping residues missing any of the three."""
    poly = structure.polymer()
    keys: list = []
    seen: dict = {}
    for i in range(len(poly)):
        name = str(poly.atom_name[i])
        if name not in PROTEIN_BACKBONE:
            continue
        key = (str(poly.chain_id[i]), int(poly.res_seq[i]))
        if key not in seen:
            seen[key] = {}
            keys.append(key)
        seen[key].setdefault(name, poly.coords[i])
    keys = [k for k in keys if len(seen[k]) == 3]
    if not keys:
        raise ValueError("no complete N/CA/C residues found")
    return Backbone(
        n=np.stack([seen[k]["N"] for k in keys]),
        ca=np.stack([seen[k]["CA"] for k in keys]),
        c=np.stack([seen[k]["C"] for k in keys]),
        chain_id=np.asarray([k[0] for k in keys], dtype="<U4"),
        res_seq=np.asarray([k[1] for k in keys], dtype=int),
    )


def load_ligand(path, sanitize: bool = False, remove_hs: bool = False):
    """Load a ligand from SDF/MOL/MOL2/PDB."""
    from rdkit import Chem

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".sdf", ".mol"):
        mol = Chem.MolFromMolFile(str(path), sanitize=sanitize, removeHs=remove_hs)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), sanitize=sanitize, removeHs=remove_hs)
    elif suffix in (".pdb", ".ent"):
        mol = Chem.MolFromPDBFile(str(path), sanitize=sanitize, removeHs=remove_hs)
    else:
        raise ValueError(f"unsupported ligand format: {path.suffix}")
    if mol is None:
        raise ValueError(f"RDKit could not parse {path}")
    return mol


def load_ligands(path, sanitize: bool = False, remove_hs: bool = False) -> list:
    """Load every record of an SDF as a list of molecules."""
    from rdkit import Chem

    supplier = Chem.SDMolSupplier(str(path), sanitize=sanitize, removeHs=remove_hs)
    return [m for m in supplier if m is not None]


def ligand_coords(mol, conf_id: int = -1) -> np.ndarray:
    """(A, 3) conformer coordinates."""
    return np.asarray(mol.GetConformer(conf_id).GetPositions(), dtype=np.float64)


def ligand_elements(mol) -> np.ndarray:
    return np.asarray([a.GetSymbol().upper() for a in mol.GetAtoms()], dtype="<U2")
