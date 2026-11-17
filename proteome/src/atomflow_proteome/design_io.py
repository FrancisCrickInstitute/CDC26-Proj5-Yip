"""Read ATOMFLOW generation PDBs and write clean structural queries.

``atomflow_utils.get_generation_pdb`` writes the designed protein as chain A
``ATOM`` records -- residue name ALA at every position, because the released
checkpoint predicts frames, not residue identity -- and the ligand as chain B
``HETATM``/``LIG`` records with ``CONECT`` bonds.  Residue numbering starts at
0 and occupancy/B-factor columns are written flush against each other.

A structure search wants the protein backbone alone: ligand records stripped,
one chain, residues numbered from 1, columns PDB-conformant.
"""

from __future__ import annotations

import gzip
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: Atoms kept in a query structure.  Foldseek needs N, CA and C (it derives a
#: virtual CB when absent); O and CB are kept because they cost nothing and
#: help TM-align-free consumers of the same file.
BACKBONE_ATOMS = ("N", "CA", "C", "O", "CB")


def _open(path: Path):
    path = Path(path)
    if path.suffix == ".gz":
        return gzip.open(path, "rt")
    return open(path, "r")


def _first_model(lines):
    """Yield the records of the first MODEL only.

    ATOMFLOW can write one MODEL per flow-trajectory frame; the released
    ``get_generation_pdb`` returns after the first, but trajectory dumps do
    contain several and only the final/first structure should be searched.
    """
    seen_model = False
    for line in lines:
        tag = line[:6]
        if tag == "MODEL ":
            if seen_model:
                return
            seen_model = True
            continue
        if tag == "ENDMDL":
            return
        yield line


@dataclass
class Design:
    """One ATOMFLOW generation: a protein backbone plus (optionally) a ligand."""

    name: str
    path: Path
    chain: str
    #: ``(n_res, 5, 3)`` backbone coordinates, NaN where an atom is absent.
    coords: np.ndarray
    #: PDB residue sequence numbers as written by ATOMFLOW (0-based in its output).
    resids: list[int] = field(default_factory=list)
    #: ``(n_lig, 3)`` ligand heavy-atom coordinates from the HETATM records.
    ligand_coords: np.ndarray | None = None
    ligand_elements: list[str] = field(default_factory=list)

    @property
    def n_residues(self) -> int:
        return int(self.coords.shape[0])

    @property
    def n_ligand_atoms(self) -> int:
        return 0 if self.ligand_coords is None else int(self.ligand_coords.shape[0])

    @property
    def ca_coords(self) -> np.ndarray:
        """``(n_res, 3)`` C-alpha coordinates."""
        return self.coords[:, BACKBONE_ATOMS.index("CA"), :]

    @property
    def sequence(self) -> str:
        """Poly-alanine placeholder: ATOMFLOW assigns no residue identities."""
        return "A" * self.n_residues

    def write_query_pdb(self, path: str | Path) -> Path:
        """Write the backbone as a single-chain, 1-indexed, ligand-free PDB."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        serial = 0
        out = []
        for i in range(self.n_residues):
            for j, atom in enumerate(BACKBONE_ATOMS):
                xyz = self.coords[i, j]
                if not np.all(np.isfinite(xyz)):
                    continue
                serial += 1
                element = atom[0]
                # Columns follow the PDB spec: 13-16 atom name (element
                # right-justified in 13-14), 17 altLoc, 18-20 residue name,
                # 22 chain, 23-26 residue sequence number.
                name = f" {atom:<3s}" if len(atom) < 4 else atom
                out.append(
                    f"ATOM  {serial:5d} {name} ALA A{i + 1:4d}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                    f"{1.00:6.2f}{0.00:6.2f}          {element:>2s}"
                )
        out.append(f"TER   {serial + 1:5d}      ALA A{self.n_residues:4d}")
        out.append("END")
        path.write_text("\n".join(out) + "\n")
        return path


def read_design(path: str | Path, chain: str | None = None) -> Design:
    """Parse an ATOMFLOW output PDB.

    Parameters
    ----------
    path
        ``.pdb`` or ``.pdb.gz`` written by ATOMFLOW inference.
    chain
        Protein chain to take.  Default: the chain carrying the most residues,
        which is the designed protein (the ligand sits in HETATM records and is
        never a candidate).
    """
    path = Path(path)
    per_chain: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    lig_xyz: list[np.ndarray] = []
    lig_elem: list[str] = []

    with _open(path) as handle:
        for line in _first_model(handle):
            tag = line[:6]
            if tag not in ("ATOM  ", "HETATM"):
                continue
            try:
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=float,
                )
            except ValueError:
                continue
            if tag == "HETATM":
                element = line[76:78].strip() or line[12:16].strip()[:1]
                if element.upper() == "H":
                    continue
                lig_xyz.append(xyz)
                lig_elem.append(element)
                continue
            atom = line[12:16].strip()
            if atom not in BACKBONE_ATOMS:
                continue
            ch = line[21]
            resid = int(line[22:26])
            per_chain.setdefault(ch, {}).setdefault(resid, {})[atom] = xyz

    if not per_chain:
        raise ValueError(f"no protein ATOM records in {path}")
    if chain is None:
        chain = max(per_chain, key=lambda c: len(per_chain[c]))
    elif chain not in per_chain:
        raise ValueError(f"chain {chain!r} not in {path}; have {sorted(per_chain)}")

    residues = per_chain[chain]
    resids = sorted(residues)
    coords = np.full((len(resids), len(BACKBONE_ATOMS), 3), np.nan)
    for i, resid in enumerate(resids):
        for j, atom in enumerate(BACKBONE_ATOMS):
            if atom in residues[resid]:
                coords[i, j] = residues[resid][atom]

    return Design(
        name=path.name.split(".pdb")[0],
        path=path,
        chain=chain,
        coords=coords,
        resids=resids,
        ligand_coords=np.asarray(lig_xyz) if lig_xyz else None,
        ligand_elements=lig_elem,
    )


def read_designs(source: str | Path, pattern: str = "*.pdb") -> list[Design]:
    """Read one PDB file, or every ``pattern`` match in a directory."""
    source = Path(source)
    if source.is_file():
        return [read_design(source)]
    paths = sorted(p for p in source.glob(pattern) if p.is_file())
    if not paths:
        raise SystemExit(f"no files matching {pattern!r} under {source}")
    return [read_design(p) for p in paths]
