#!/usr/bin/env python3
"""
convert_to_mol2.py

Converts molecular structure files (.pdb, .ent, .pdbqt, .sdf, .mol, .xyz,
.cif/.mmcif, and .smi/.smiles) into Tripos Sybyl .mol2 format while preserving
all characteristics of organometallic complexes and metalloproteins:

  1. Direct Metal-Carbon sigma bonds (M-alkyl, M-aryl, M-CO carbonyls, M-CN,
     M-NHC carbenes, M-alkynyls) and pi-haptic eta^n coordination (ferrocene
     eta^5-Cp, eta^6-arene, eta^2-alkene/alkyne, eta^3-allyl).
  2. Metal-Hydride (M-H, terminal & mu-bridging) and Metal-Metal (M-M) bonds
     across s-, p-, d-, and f-block metals using Cordero covalent radii.
  3. Separate handling of sigma vs pi-haptic coordination so eta^5-Cp / eta^6-arene
     carbons stay aromatic (`C.ar`) while sigma M-CH3 stays `C.3` and terminal
     M-C#O carbonyls get `C.1` + triple bond `3`.
  4. 3D planar 5- and 6-membered ring aromaticity perception (Cp-, indenyl,
     phenyl/PPh3, bipyridine, porphyrin, NHC) even from bondless .pdb/.xyz/.cif.
  5. Electroneutrality-aware charge handling (`--charge-mode auto`) so neutral
     organometallics (e.g. ferrocene, Fe(CO)5, cisplatin in .xyz/.pdb) are not
     given uncompensated +2 charges while protein-bound ions (Zn2+, Mg2+) keep
     their ionic charges.

Examples:
  python convert_to_mol2.py ferrocene.pdb -o ferrocene.mol2
  python convert_to_mol2.py complex.pdb --haptic-bond-type du -o complex.mol2
  python convert_to_mol2.py docked.pdbqt -o docked.mol2
  python convert_to_mol2.py structures_dir/ -o mol2_out_dir/
"""

from __future__ import annotations

import argparse
import math
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

WATER_RESNAMES: Set[str] = {"HOH", "WAT", "TIP", "TIP3", "SOL", "DOD", "H2O"}

POLYMER_RESNAMES: Set[str] = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "CYX", "GLN", "GLU", "GLY", "HIS",
    "HID", "HIE", "HIP", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL", "SEC", "PYL",
    "A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU",
}

AROMATIC_RES_ATOMS: Dict[str, Set[str]] = {
    "PHE": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TYR": {"CG", "CD1", "CD2", "CE1", "CE2", "CZ"},
    "TRP": {"CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2"},
    "HIS": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HID": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIE": {"CG", "ND1", "CD2", "CE1", "NE2"},
    "HIP": {"CG", "ND1", "CD2", "CE1", "NE2"},
}

METAL_ELEMENTS: Set[str] = {
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR", "MN",
    "FE", "CO", "NI", "CU", "ZN", "GA", "RB", "SR", "Y", "ZR", "NB", "MO",
    "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "CS", "BA", "LA", "CE",
    "PR", "ND", "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
    "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB",
    "BI", "TH", "PA", "U", "NP", "PU",
}

DEFAULT_METAL_CHARGES: Dict[str, float] = {
    "LI": 1.0, "NA": 1.0, "K": 1.0, "RB": 1.0, "CS": 1.0, "AG": 1.0,
    "MG": 2.0, "CA": 2.0, "SR": 2.0, "BA": 2.0, "MN": 2.0, "FE": 2.0,
    "CO": 2.0, "NI": 2.0, "CU": 2.0, "ZN": 2.0, "CD": 2.0, "HG": 2.0,
    "PT": 2.0, "PD": 2.0, "RU": 2.0, "PB": 2.0,
    "AL": 3.0, "GA": 3.0, "IN": 3.0, "RH": 3.0, "IR": 3.0,
    "LA": 3.0, "GD": 3.0, "EU": 3.0, "YB": 3.0, "LU": 3.0,
}

# Cordero et al. (Dalton Trans. 2008) covalent radii in Angstroms
COVALENT_RADII: Dict[str, float] = {
    # Non-metals & metalloids
    "H": 0.31, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66, "F": 0.57,
    "SI": 1.11, "P": 1.07, "S": 1.05, "CL": 1.02, "GE": 1.20, "AS": 1.19,
    "SE": 1.20, "BR": 1.20, "SB": 1.39, "TE": 1.38, "I": 1.39,
    # Alkali & alkaline earth
    "LI": 1.28, "BE": 0.96, "NA": 1.66, "MG": 1.41, "K": 2.03, "CA": 1.76,
    "RB": 2.20, "SR": 1.95, "CS": 2.44, "BA": 2.15,
    # 3d transition metals
    "SC": 1.70, "TI": 1.60, "V": 1.53, "CR": 1.39, "MN": 1.39, "FE": 1.32,
    "CO": 1.26, "NI": 1.24, "CU": 1.32, "ZN": 1.22,
    # 4d transition metals
    "Y": 1.90, "ZR": 1.75, "NB": 1.64, "MO": 1.54, "TC": 1.47, "RU": 1.46,
    "RH": 1.42, "PD": 1.39, "AG": 1.45, "CD": 1.44,
    # 5d transition metals
    "HF": 1.75, "TA": 1.70, "W": 1.62, "RE": 1.51, "OS": 1.44, "IR": 1.41,
    "PT": 1.36, "AU": 1.36, "HG": 1.32,
    # Post-transition metals
    "AL": 1.21, "GA": 1.22, "IN": 1.42, "SN": 1.39, "TL": 1.45, "PB": 1.46, "BI": 1.48,
    # Lanthanides & Actinides
    "LA": 2.07, "CE": 2.04, "PR": 2.03, "ND": 2.01, "PM": 1.99, "SM": 1.98,
    "EU": 1.98, "GD": 1.96, "TB": 1.94, "DY": 1.92, "HO": 1.92, "ER": 1.89,
    "TM": 1.90, "YB": 1.87, "LU": 1.87,
    "TH": 2.06, "PA": 2.00, "U": 1.96, "NP": 1.90, "PU": 1.87,
}

ORGANOMETALLIC_LIGAND_ELEMENTS: Set[str] = {
    "H", "B", "C", "SI", "GE", "N", "P", "AS", "SB", "O", "S", "SE", "TE",
    "F", "CL", "BR", "I",
}

PDBQT_TYPE_MAP: Dict[str, Tuple[str, Optional[str]]] = {
    "H": ("H", "H"), "HD": ("H", "H"), "HS": ("H", "H"),
    "C": ("C", None), "A": ("C", "C.ar"),
    "N": ("N", None), "NA": ("N", None), "NS": ("N", None),
    "OA": ("O", None), "OS": ("O", None), "O": ("O", None),
    "SA": ("S", None), "S": ("S", None),
    "P": ("P", "P.3"),
    "F": ("F", "F"), "CL": ("CL", "Cl"), "BR": ("BR", "Br"), "I": ("I", "I"),
}

SUPPORTED_EXTENSIONS: Set[str] = {
    ".pdb", ".ent", ".pdbqt", ".sdf", ".mol", ".xyz", ".cif", ".mmcif", ".smi", ".smiles"
}


@dataclass
class MolAtom:
    index: int  # 1-based sequential index in output
    orig_serial: int
    name: str
    element: str
    x: float
    y: float
    z: float
    res_name: str = "UNL"
    res_seq: int = 1
    chain_id: str = "A"
    is_hetatm: bool = True
    charge: float = 0.0
    has_explicit_charge: bool = False
    sybyl_hint: Optional[str] = None

    @property
    def is_metal(self) -> bool:
        return self.element.upper() in METAL_ELEMENTS

    @property
    def is_water(self) -> bool:
        return self.res_name.strip().upper() in WATER_RESNAMES

    @property
    def res_key(self) -> Tuple[str, int, str]:
        return (self.chain_id.strip() or "A", self.res_seq, self.res_name.strip() or "UNL")

    def distance_to(self, other: "MolAtom") -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )


@dataclass
class MolBond:
    a1: int  # 1-based index into MoleculeData.atoms
    a2: int  # 1-based index into MoleculeData.atoms
    bond_type: str = "1"  # "1", "2", "3", "ar", "am", "du"
    # "covalent" | "metal_sigma" | "metal_haptic" | "metal_metal"
    bond_kind: str = "covalent"

    @property
    def involves_metal(self) -> bool:
        return self.bond_kind != "covalent"


@dataclass
class MoleculeData:
    name: str
    atoms: List[MolAtom] = field(default_factory=list)
    bonds: List[MolBond] = field(default_factory=list)
    charge_type: str = "NO_CHARGES"


# ---------------------------------------------------------------------------
# Element & Charge Helpers
# ---------------------------------------------------------------------------

def parse_pdb_charge(chg_str: str) -> Optional[float]:
    """Parse PDB columns 79-80 (e.g., '2+', '1-', '+2', '-1', '0')."""
    s = chg_str.strip()
    if not s:
        return None
    if s.endswith("+") and s[:-1].isdigit():
        return float(int(s[:-1]))
    if s.endswith("-") and s[:-1].isdigit():
        return -float(int(s[:-1]))
    try:
        return float(s)
    except ValueError:
        return None


def infer_element_from_names(atom_name: str, res_name: str, is_hetatm: bool) -> str:
    res_clean = res_name.strip().upper()
    name_clean = "".join(ch for ch in atom_name if ch.isalpha()).upper()
    res_alpha = "".join(ch for ch in res_clean if ch.isalpha())

    if res_alpha in METAL_ELEMENTS and name_clean.startswith(res_alpha):
        return res_alpha

    if len(atom_name) >= 2 and atom_name[0].isalpha() and atom_name[:2].strip().upper() in METAL_ELEMENTS:
        if is_hetatm or res_clean not in POLYMER_RESNAMES:
            return atom_name[:2].strip().upper()

    if is_hetatm and name_clean[:2] in {"CL", "BR", "SE", "SI", "GE", "AS", "SB", "TE"}:
        return name_clean[:2]

    return name_clean[0] if name_clean else "C"


def parse_serial(text: str) -> Optional[int]:
    s = text.strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(s, 16)
        except ValueError:
            return None


# ---------------------------------------------------------------------------
# Format Readers (.pdb, .pdbqt, .sdf/.mol, .xyz, .cif/.mmcif, .smi)
# ---------------------------------------------------------------------------

def read_pdb_or_pdbqt(path: Path, is_pdbqt: bool = False, keep_water: bool = False) -> List[MoleculeData]:
    raw_lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    global_conect: Set[Tuple[int, int]] = set()
    model_chunks: List[Tuple[str, List[str]]] = []
    current_chunk: List[str] = []
    current_model_name = path.stem
    in_model = False

    for raw in raw_lines:
        rec = raw[:6].strip().upper()
        if rec == "MODEL":
            in_model = True
            current_chunk = []
            parts = raw.split()
            model_num = parts[1] if len(parts) > 1 else str(len(model_chunks) + 1)
            current_model_name = f"{path.stem}_model_{model_num}"
        elif rec == "ENDMDL":
            if current_chunk:
                model_chunks.append((current_model_name, current_chunk))
            current_chunk = []
            in_model = False
        elif rec == "CONECT":
            src = parse_serial(raw[6:11])
            if src is not None:
                for offset in range(11, len(raw), 5):
                    dst = parse_serial(raw[offset : offset + 5])
                    if dst is not None and dst != src:
                        global_conect.add((min(src, dst), max(src, dst)))
            if in_model:
                current_chunk.append(raw)
        else:
            current_chunk.append(raw)

    if not model_chunks and current_chunk:
        model_chunks.append((path.stem, current_chunk))

    molecules: List[MoleculeData] = []
    for mol_name, chunk_lines in model_chunks:
        atoms: List[MolAtom] = []
        serial_to_idx: Dict[int, int] = {}
        local_conect: Set[Tuple[int, int]] = set(global_conect)
        has_any_charge = False

        for line in chunk_lines:
            rec = line[:6].strip().upper()
            if rec in ("ATOM", "HETATM"):
                padded = line.ljust(80)
                orig_serial = parse_serial(padded[6:11]) or (len(atoms) + 1)
                raw_name = padded[12:16]
                res_name = padded[17:20].strip() or ("UNL" if rec == "HETATM" else "UNK")
                if res_name.upper() in WATER_RESNAMES and not keep_water:
                    continue

                chain_id = padded[21:22].strip() or "A"
                try:
                    res_seq = int(padded[22:26].strip())
                except ValueError:
                    res_seq = 1

                x = float(padded[30:38].strip())
                y = float(padded[38:46].strip())
                z = float(padded[46:54].strip())

                is_het = (rec == "HETATM") or (res_name.upper() not in POLYMER_RESNAMES)
                sybyl_hint: Optional[str] = None
                charge = 0.0
                explicit_chg = False

                if is_pdbqt:
                    q_tokens = padded[66:76].split()
                    ad_type = padded[76:80].strip()
                    if q_tokens:
                        try:
                            charge = float(q_tokens[-1])
                            explicit_chg = True
                            has_any_charge = True
                        except ValueError:
                            pass
                    ad_upper = ad_type.upper()
                    if ad_upper in PDBQT_TYPE_MAP:
                        elem, sybyl_hint = PDBQT_TYPE_MAP[ad_upper]
                    elif ad_upper in METAL_ELEMENTS:
                        elem = ad_upper
                    else:
                        elem = infer_element_from_names(raw_name, res_name, is_het)
                else:
                    elem_col = padded[76:78].strip().upper()
                    chg_col = padded[78:80].strip()
                    elem = elem_col if elem_col else infer_element_from_names(raw_name, res_name, is_het)
                    parsed_q = parse_pdb_charge(chg_col)
                    if parsed_q is not None:
                        charge = parsed_q
                        explicit_chg = True
                        has_any_charge = True

                idx = len(atoms) + 1
                atoms.append(
                    MolAtom(
                        index=idx,
                        orig_serial=orig_serial,
                        name=raw_name.strip() or f"{elem}{idx}",
                        element=elem.upper(),
                        x=x,
                        y=y,
                        z=z,
                        res_name=res_name,
                        res_seq=res_seq,
                        chain_id=chain_id,
                        is_hetatm=is_het,
                        charge=charge,
                        has_explicit_charge=explicit_chg,
                        sybyl_hint=sybyl_hint,
                    )
                )
                serial_to_idx[orig_serial] = idx

            elif rec == "CONECT":
                src = parse_serial(line[6:11])
                if src is None:
                    continue
                for offset in range(11, len(line), 5):
                    dst = parse_serial(line[offset : offset + 5])
                    if dst is not None and dst != src:
                        local_conect.add((min(src, dst), max(src, dst)))

        if not atoms:
            continue

        mol = MoleculeData(
            name=mol_name,
            atoms=atoms,
            charge_type="USER_CHARGES" if has_any_charge else "NO_CHARGES",
        )

        for s1, s2 in sorted(local_conect):
            if s1 in serial_to_idx and s2 in serial_to_idx:
                i1, i2 = serial_to_idx[s1], serial_to_idx[s2]
                m1, m2 = atoms[i1 - 1].is_metal, atoms[i2 - 1].is_metal
                if m1 and m2:
                    bkind = "metal_metal"
                elif m1 or m2:
                    bkind = "metal_sigma"
                else:
                    bkind = "covalent"
                mol.bonds.append(MolBond(a1=min(i1, i2), a2=max(i1, i2), bond_type="1", bond_kind=bkind))

        molecules.append(mol)

    return molecules


def read_sdf_or_mol(path: Path) -> List[MoleculeData]:
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = [b for b in text.split("$$$$") if b.strip()]
    molecules: List[MoleculeData] = []

    for block_idx, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 4:
            continue
        mol_name = lines[0].strip() or f"{path.stem}_{block_idx}"
        if "V3000" in lines[3]:
            mol = _parse_v3000_block(mol_name, lines)
        else:
            mol = _parse_v2000_block(mol_name, lines)
        molecules.append(mol)

    return molecules


def _map_sdf_bond(btype: int, m1: bool, m2: bool) -> Tuple[str, str]:
    if m1 and m2:
        bt = "2" if btype == 2 else ("3" if btype == 3 else "1")
        return (bt, "metal_metal")
    if m1 or m2 or btype == 9:  # V3000 type 9 = coordination/dative/haptic bond
        bt = "2" if btype == 2 else ("3" if btype == 3 else "1")
        return (bt, "metal_sigma")
    if btype == 2:
        return ("2", "covalent")
    if btype == 3:
        return ("3", "covalent")
    if btype == 4:
        return ("ar", "covalent")
    return ("1", "covalent")


def _parse_v2000_block(mol_name: str, lines: List[str]) -> MoleculeData:
    counts_line = lines[3]
    num_atoms = int(counts_line[0:3].strip())
    num_bonds = int(counts_line[3:6].strip())

    atoms: List[MolAtom] = []
    elem_counts: Dict[str, int] = {}
    has_chg = False

    atom_start = 4
    for i in range(num_atoms):
        aline = lines[atom_start + i]
        x = float(aline[0:10].strip())
        y = float(aline[10:20].strip())
        z = float(aline[20:30].strip())
        elem = aline[31:34].strip().upper()
        chg_code = int(aline[36:39].strip() or "0")
        chg_map = {1: 3.0, 2: 2.0, 3: 1.0, 5: -1.0, 6: -2.0, 7: -3.0}
        q = chg_map.get(chg_code, 0.0)
        if q != 0.0:
            has_chg = True

        elem_counts[elem] = elem_counts.get(elem, 0) + 1
        idx = i + 1
        atoms.append(
            MolAtom(
                index=idx,
                orig_serial=idx,
                name=f"{elem.capitalize()}{elem_counts[elem]}",
                element=elem,
                x=x,
                y=y,
                z=z,
                res_name="LIG",
                res_seq=1,
                chain_id="A",
                is_hetatm=True,
                charge=q,
                has_explicit_charge=(q != 0.0),
            )
        )

    bond_start = atom_start + num_atoms
    bonds: List[MolBond] = []
    for j in range(num_bonds):
        bline = lines[bond_start + j]
        a1 = int(bline[0:3].strip())
        a2 = int(bline[3:6].strip())
        btype = int(bline[6:9].strip())
        mol2_bt, bkind = _map_sdf_bond(btype, atoms[a1 - 1].is_metal, atoms[a2 - 1].is_metal)
        bonds.append(MolBond(a1=min(a1, a2), a2=max(a1, a2), bond_type=mol2_bt, bond_kind=bkind))

    first_m_chg = True
    for prop_line in lines[bond_start + num_bonds :]:
        if prop_line.startswith("M  CHG"):
            if first_m_chg:
                for a in atoms:
                    a.charge = 0.0
                    a.has_explicit_charge = False
                first_m_chg = False
                has_chg = False
            parts = prop_line.split()
            n_entries = int(parts[2])
            for k in range(n_entries):
                a_idx = int(parts[3 + 2 * k])
                q_val = float(parts[4 + 2 * k])
                atoms[a_idx - 1].charge = q_val
                atoms[a_idx - 1].has_explicit_charge = True
                has_chg = True

    return MoleculeData(
        name=mol_name,
        atoms=atoms,
        bonds=bonds,
        charge_type="USER_CHARGES" if has_chg else "NO_CHARGES",
    )


def _parse_v3000_block(mol_name: str, lines: List[str]) -> MoleculeData:
    atoms: List[MolAtom] = []
    v3_id_to_idx: Dict[int, int] = {}
    bonds: List[MolBond] = []
    elem_counts: Dict[str, int] = {}
    has_chg = False

    section: Optional[str] = None
    merged_lines: List[str] = []
    buf = ""
    for raw in lines[4:]:
        s = raw.rstrip()
        if s.startswith("M  V30 "):
            body = s[7:]
            if body.endswith("-"):
                buf += body[:-1]
            else:
                merged_lines.append(buf + body)
                buf = ""

    for entry in merged_lines:
        if entry.startswith("BEGIN ATOM"):
            section = "ATOM"
            continue
        if entry.startswith("END ATOM"):
            section = None
            continue
        if entry.startswith("BEGIN BOND"):
            section = "BOND"
            continue
        if entry.startswith("END BOND"):
            section = None
            continue

        if section == "ATOM":
            parts = entry.split()
            v3_id = int(parts[0])
            elem = parts[1].upper()
            x, y, z = float(parts[2]), float(parts[3]), float(parts[4])
            q = 0.0
            explicit_q = False
            for tok in parts[6:]:
                if tok.startswith("CHG="):
                    q = float(tok.split("=", 1)[1])
                    explicit_q = True
                    has_chg = True
            elem_counts[elem] = elem_counts.get(elem, 0) + 1
            idx = len(atoms) + 1
            v3_id_to_idx[v3_id] = idx
            atoms.append(
                MolAtom(
                    index=idx,
                    orig_serial=v3_id,
                    name=f"{elem.capitalize()}{elem_counts[elem]}",
                    element=elem,
                    x=x,
                    y=y,
                    z=z,
                    res_name="LIG",
                    res_seq=1,
                    chain_id="A",
                    is_hetatm=True,
                    charge=q,
                    has_explicit_charge=explicit_q,
                )
            )

        elif section == "BOND":
            parts = entry.split()
            btype = int(parts[1])
            a1 = v3_id_to_idx[int(parts[2])]
            a2 = v3_id_to_idx[int(parts[3])]
            mol2_bt, bkind = _map_sdf_bond(btype, atoms[a1 - 1].is_metal, atoms[a2 - 1].is_metal)
            bonds.append(MolBond(a1=min(a1, a2), a2=max(a1, a2), bond_type=mol2_bt, bond_kind=bkind))

    return MoleculeData(
        name=mol_name,
        atoms=atoms,
        bonds=bonds,
        charge_type="USER_CHARGES" if has_chg else "NO_CHARGES",
    )


def read_xyz(path: Path) -> List[MoleculeData]:
    lines = [l.rstrip() for l in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    molecules: List[MoleculeData] = []
    cursor = 0
    frame = 1

    while cursor < len(lines):
        if not lines[cursor].strip():
            cursor += 1
            continue
        num_atoms = int(lines[cursor].strip())
        title = lines[cursor + 1].strip() if (cursor + 1) < len(lines) else ""
        mol_name = title.split()[0] if title else f"{path.stem}_{frame}"
        atoms: List[MolAtom] = []
        elem_counts: Dict[str, int] = {}

        for i in range(num_atoms):
            parts = lines[cursor + 2 + i].split()
            elem = parts[0].upper()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            elem_counts[elem] = elem_counts.get(elem, 0) + 1
            idx = i + 1
            atoms.append(
                MolAtom(
                    index=idx,
                    orig_serial=idx,
                    name=f"{elem.capitalize()}{elem_counts[elem]}",
                    element=elem,
                    x=x,
                    y=y,
                    z=z,
                    res_name="MOL",
                    res_seq=1,
                    chain_id="A",
                    is_hetatm=True,
                )
            )

        molecules.append(MoleculeData(name=mol_name, atoms=atoms, charge_type="NO_CHARGES"))
        cursor += 2 + num_atoms
        frame += 1

    return molecules


def read_mmcif(path: Path, keep_water: bool = False) -> List[MoleculeData]:
    """Lightweight mmCIF reader supporting _atom_site and _struct_conn (metalc/covale)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    atoms: List[MolAtom] = []
    key_to_idx: Dict[Tuple[str, int, str, str], int] = {}
    conn_rows: List[Tuple[List[str], Dict[str, int]]] = []
    has_chg = False

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped == "loop_":
            i += 1
            headers: List[str] = []
            while i < len(lines) and lines[i].strip().startswith("_"):
                headers.append(lines[i].strip())
                i += 1
            col_map = {h: idx for idx, h in enumerate(headers)}
            is_atom_loop = any(h.startswith("_atom_site.") for h in headers)
            is_conn_loop = any(h.startswith("_struct_conn.") for h in headers)

            while i < len(lines):
                row_str = lines[i].strip()
                if not row_str or row_str.startswith("#") or row_str == "loop_" or row_str.startswith("_"):
                    break
                tokens = shlex.split(row_str)
                if len(tokens) >= len(headers):
                    if is_atom_loop:
                        rec = tokens[col_map.get("_atom_site.group_PDB", 0)].upper()
                        res = tokens[
                            col_map.get("_atom_site.auth_comp_id", col_map.get("_atom_site.label_comp_id", 0))
                        ]
                        if res.upper() in WATER_RESNAMES and not keep_water:
                            i += 1
                            continue
                        name = tokens[
                            col_map.get("_atom_site.auth_atom_id", col_map.get("_atom_site.label_atom_id", 0))
                        ]
                        elem = tokens[col_map.get("_atom_site.type_symbol", 0)].upper()
                        chain = tokens[
                            col_map.get("_atom_site.auth_asym_id", col_map.get("_atom_site.label_asym_id", 0))
                        ]
                        seq_raw = tokens[
                            col_map.get("_atom_site.auth_seq_id", col_map.get("_atom_site.label_seq_id", 0))
                        ]
                        res_seq = int(seq_raw) if seq_raw.lstrip("-").isdigit() else 1
                        x = float(tokens[col_map["_atom_site.Cartn_x"]])
                        y = float(tokens[col_map["_atom_site.Cartn_y"]])
                        z = float(tokens[col_map["_atom_site.Cartn_z"]])

                        q = 0.0
                        exp_q = False
                        if "_atom_site.pdbx_formal_charge" in col_map:
                            q_tok = tokens[col_map["_atom_site.pdbx_formal_charge"]]
                            if q_tok not in (".", "?"):
                                q = float(q_tok)
                                exp_q = True
                                has_chg = True

                        idx = len(atoms) + 1
                        atoms.append(
                            MolAtom(
                                index=idx,
                                orig_serial=idx,
                                name=name,
                                element="".join(c for c in elem if c.isalpha()),
                                x=x,
                                y=y,
                                z=z,
                                res_name=res,
                                res_seq=res_seq,
                                chain_id=chain,
                                is_hetatm=(rec == "HETATM"),
                                charge=q,
                                has_explicit_charge=exp_q,
                            )
                        )
                        key_to_idx[(chain, res_seq, res, name)] = idx

                    elif is_conn_loop:
                        conn_rows.append((tokens, col_map))
                i += 1
            continue
        i += 1

    bonds: List[MolBond] = []
    for tokens, cmap in conn_rows:
        ctype = tokens[cmap.get("_struct_conn.conn_type_id", 0)].lower()
        if ctype not in ("metalc", "covale"):
            continue

        def _lookup(prefix: str) -> Optional[int]:
            ch = tokens[cmap.get(f"{prefix}_auth_asym_id", cmap.get(f"{prefix}_label_asym_id", 0))]
            rs_tok = tokens[cmap.get(f"{prefix}_auth_seq_id", cmap.get(f"{prefix}_label_seq_id", 0))]
            rs = int(rs_tok) if rs_tok.lstrip("-").isdigit() else 1
            comp = tokens[cmap.get(f"{prefix}_auth_comp_id", cmap.get(f"{prefix}_label_comp_id", 0))]
            aname = tokens[cmap.get(f"{prefix}_auth_atom_id", cmap.get(f"{prefix}_label_atom_id", 0))]
            return key_to_idx.get((ch, rs, comp, aname))

        i1 = _lookup("_struct_conn.ptnr1")
        i2 = _lookup("_struct_conn.ptnr2")
        if i1 and i2 and i1 != i2:
            m1, m2 = atoms[i1 - 1].is_metal, atoms[i2 - 1].is_metal
            if m1 and m2:
                bkind = "metal_metal"
            elif ctype == "metalc" or m1 or m2:
                bkind = "metal_sigma"
            else:
                bkind = "covalent"
            bonds.append(MolBond(a1=min(i1, i2), a2=max(i1, i2), bond_type="1", bond_kind=bkind))

    return [
        MoleculeData(
            name=path.stem,
            atoms=atoms,
            bonds=bonds,
            charge_type="USER_CHARGES" if has_chg else "NO_CHARGES",
        )
    ]


def read_smiles_via_toolkit(path: Path) -> List[MoleculeData]:
    """Convert organometallic/organic .smi/.smiles to 3D via RDKit or OpenBabel CLI."""
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
    molecules: List[MoleculeData] = []

    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem

        for idx, line in enumerate(lines, start=1):
            parts = line.split()
            smi = parts[0]
            name = parts[1] if len(parts) > 1 else f"{path.stem}_{idx}"
            mol = Chem.MolFromSmiles(smi, sanitize=False)
            if mol is None:
                continue

            # Convert hypervalent ligand-to-metal single bonds into dative bonds so RDKit embeds cleanly
            rw = Chem.RWMol(mol)
            for bond in list(rw.GetBonds()):
                u, v = bond.GetBeginAtom(), bond.GetEndAtom()
                u_m = u.GetSymbol().upper() in METAL_ELEMENTS
                v_m = v.GetSymbol().upper() in METAL_ELEMENTS
                if (u_m ^ v_m) and bond.GetBondType() == Chem.BondType.SINGLE:
                    donor_idx = v.GetIdx() if u_m else u.GetIdx()
                    metal_idx = u.GetIdx() if u_m else v.GetIdx()
                    donor_sym = rw.GetAtomWithIdx(donor_idx).GetSymbol().upper()
                    if donor_sym in {"N", "P", "O", "S"}:
                        rw.RemoveBond(u.GetIdx(), v.GetIdx())
                        rw.AddBond(donor_idx, metal_idx, Chem.BondType.DATIVE)

            mol = rw.GetMol()
            mol.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(
                mol,
                Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES,
            )
            mol = Chem.AddHs(mol, explicitOnly=False)
            mol.UpdatePropertyCache(strict=False)
            params = AllChem.ETKDGv3()
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mol, params)
            sdf_block = Chem.MolToMolBlock(mol, forceV3000=True)
            tmp_sdf = Path(tempfile.mktemp(suffix=".sdf"))
            try:
                tmp_sdf.write_text(sdf_block + "\n$$$$\n", encoding="utf-8")
                parsed = read_sdf_or_mol(tmp_sdf)
                if parsed:
                    parsed[0].name = name
                    molecules.extend(parsed)
            finally:
                tmp_sdf.unlink(missing_ok=True)
        return molecules
    except ImportError:
        pass

    obabel_bin = shutil.which("obabel")
    if obabel_bin:
        tmp_sdf = Path(tempfile.mktemp(suffix=".sdf"))
        try:
            subprocess.run(
                [obabel_bin, str(path), "-O", str(tmp_sdf), "--gen3d"],
                check=True,
                capture_output=True,
                text=True,
            )
            return read_sdf_or_mol(tmp_sdf)
        finally:
            tmp_sdf.unlink(missing_ok=True)

    raise RuntimeError(
        "Converting 1D SMILES (.smi) requires 3D coordinate generation via either RDKit "
        "(`pip install rdkit`) or OpenBabel (`obabel` on PATH). All 3D formats (.pdb, "
        ".pdbqt, .sdf, .mol, .xyz, .cif) work natively with zero dependencies."
    )


# ---------------------------------------------------------------------------
# Organometallic Bond Perception, Hapticity, Ring Aromaticity & Sybyl Typing
# ---------------------------------------------------------------------------

def perceive_missing_bonds(mol: MoleculeData, metal_cutoff: float = 2.8) -> None:
    """
    Perceive covalent bonds, direct organometallic M-C / M-H / M-M bonds,
    pi-haptic eta^n coordination, and classical M-L coordination while
    filtering bystander alpha-atoms and avoiding non-covalent ligand-protein clashes.
    """
    existing: Set[Tuple[int, int]] = {(min(b.a1, b.a2), max(b.a1, b.a2)) for b in mol.bonds}
    atoms = mol.atoms

    cell_size = max(3.5, metal_cutoff + 0.6)
    grid: Dict[Tuple[int, int, int], List[MolAtom]] = {}
    for a in atoms:
        cell = (int(math.floor(a.x / cell_size)), int(math.floor(a.y / cell_size)), int(math.floor(a.z / cell_size)))
        grid.setdefault(cell, []).append(a)

    # Pass 1: Non-metal covalent bond perception & Metal-Metal bonds
    for a1 in atoms:
        cx, cy, cz = (
            int(math.floor(a1.x / cell_size)),
            int(math.floor(a1.y / cell_size)),
            int(math.floor(a1.z / cell_size)),
        )
        r1 = COVALENT_RADII.get(a1.element.upper(), 0.77)

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for a2 in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if a2.index <= a1.index:
                            continue
                        pair = (a1.index, a2.index)
                        if pair in existing:
                            continue

                        dist = a1.distance_to(a2)
                        if dist < 0.40:
                            continue

                        # Metal-Metal bonds (bimetallic complexes, clusters, paddlewheels)
                        if a1.is_metal and a2.is_metal:
                            if metal_cutoff > 0:
                                r2 = COVALENT_RADII.get(a2.element.upper(), 1.40)
                                if dist <= (r1 + r2 + 0.45):
                                    mol.bonds.append(
                                        MolBond(a1=a1.index, a2=a2.index, bond_type="1", bond_kind="metal_metal")
                                    )
                                    existing.add(pair)
                            continue

                        if a1.is_metal or a2.is_metal:
                            continue

                        same_res = a1.res_key == a2.res_key
                        both_polymer_same_chain = (
                            not a1.is_hetatm
                            and not a2.is_hetatm
                            and a1.chain_id == a2.chain_id
                            and abs(a1.res_seq - a2.res_seq) <= 1
                        )
                        is_disulfide = (
                            a1.element == "S"
                            and a2.element == "S"
                            and a1.res_name.upper() in {"CYS", "CYX"}
                            and a2.res_name.upper() in {"CYS", "CYX"}
                            and dist <= 2.25
                        )
                        if not (same_res or both_polymer_same_chain or is_disulfide):
                            continue

                        r2 = COVALENT_RADII.get(a2.element.upper(), 0.77)
                        if dist <= (r1 + r2 + 0.40):
                            mol.bonds.append(MolBond(a1=a1.index, a2=a2.index, bond_type="1", bond_kind="covalent"))
                            existing.add(pair)

    if metal_cutoff <= 0:
        classify_haptic_bonds(mol)
        return

    # Build non-metal covalent adjacency to distinguish hydrides, carbonyls, and alpha-bystanders
    covalent_adj: Dict[int, List[MolAtom]] = {a.index: [] for a in atoms}
    for b in mol.bonds:
        if b.bond_kind == "covalent":
            covalent_adj[b.a1].append(atoms[b.a2 - 1])
            covalent_adj[b.a2].append(atoms[b.a1 - 1])

    # Pass 2: Organometallic M-C, M-H, and heteroatom M-L bond perception
    metals = [a for a in atoms if a.is_metal]
    for metal in metals:
        r_m = COVALENT_RADII.get(metal.element.upper(), 1.40)
        cx, cy, cz = (
            int(math.floor(metal.x / cell_size)),
            int(math.floor(metal.y / cell_size)),
            int(math.floor(metal.z / cell_size)),
        )

        candidates: List[Tuple[MolAtom, float]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for cand in grid.get((cx + dx, cy + dy, cz + dz), ()):
                        if cand.is_metal or cand.index == metal.index:
                            continue
                        elem = cand.element.upper()
                        if elem not in ORGANOMETALLIC_LIGAND_ELEMENTS:
                            continue
                        dist = metal.distance_to(cand)
                        if dist < 0.50:
                            continue
                        r_x = COVALENT_RADII.get(elem, 0.77)

                        if elem == "H":
                            heavy_nbrs = [nb for nb in covalent_adj[cand.index] if nb.element.upper() != "H"]
                            if not heavy_nbrs and dist <= (r_m + r_x + 0.38):
                                candidates.append((cand, dist))
                        elif elem == "C":
                            max_mc = max(metal_cutoff - 0.15, r_m + r_x + 0.58)
                            if dist <= max_mc:
                                candidates.append((cand, dist))
                        else:
                            max_ml = max(metal_cutoff, r_m + r_x + 0.55)
                            if dist <= max_ml:
                                candidates.append((cand, dist))

        cand_dist: Dict[int, float] = {c.index: d for c, d in candidates}
        for cand, dist in candidates:
            pair = (min(metal.index, cand.index), max(metal.index, cand.index))
            if pair in existing:
                continue

            elem = cand.element.upper()
            r_x = COVALENT_RADII.get(elem, 0.77)
            closer_hetero_bonded = False
            for nb in covalent_adj[cand.index]:
                nb_d = cand_dist.get(nb.index)
                if nb_d is not None and nb.element.upper() != elem and nb_d + 0.20 < dist:
                    if dist > (r_m + r_x + 0.15):
                        closer_hetero_bonded = True
                        break
            if closer_hetero_bonded:
                continue

            mol.bonds.append(MolBond(a1=pair[0], a2=pair[1], bond_type="1", bond_kind="metal_sigma"))
            existing.add(pair)

    classify_haptic_bonds(mol)


def classify_haptic_bonds(mol: MoleculeData) -> None:
    """
    Identify pi-haptic (eta^2, eta^3, eta^4, eta^5-Cp, eta^6-arene) metal-ligand
    bonds: when a metal is bonded to >= 2 covalently connected ligand atoms,
    mark those bonds as `metal_haptic` so pi-coordination does not corrupt sp2/ar typing.
    """
    atoms = mol.atoms
    covalent_pairs: Set[Tuple[int, int]] = {
        (min(b.a1, b.a2), max(b.a1, b.a2)) for b in mol.bonds if b.bond_kind == "covalent"
    }

    metal_to_bonds: Dict[int, List[Tuple[int, MolBond]]] = {}
    for b in mol.bonds:
        if b.bond_kind in ("metal_sigma", "metal_haptic"):
            u, v = atoms[b.a1 - 1], atoms[b.a2 - 1]
            if u.is_metal and not v.is_metal:
                metal_to_bonds.setdefault(u.index, []).append((v.index, b))
            elif v.is_metal and not u.is_metal:
                metal_to_bonds.setdefault(v.index, []).append((u.index, b))

    for _, lig_list in metal_to_bonds.items():
        lig_indices = [idx for idx, _ in lig_list]
        haptic_set: Set[int] = set()
        for i in range(len(lig_indices)):
            for j in range(i + 1, len(lig_indices)):
                u_idx, v_idx = lig_indices[i], lig_indices[j]
                if (min(u_idx, v_idx), max(u_idx, v_idx)) in covalent_pairs:
                    haptic_set.add(u_idx)
                    haptic_set.add(v_idx)
        for lig_idx, bond_obj in lig_list:
            if lig_idx in haptic_set:
                bond_obj.bond_kind = "metal_haptic"


def _is_ring_planar(ring_atoms: List[MolAtom], max_dev: float = 0.12) -> bool:
    """Check whether a 5- or 6-membered cycle is planar within `max_dev` Angstroms."""
    if len(ring_atoms) < 4:
        return True
    p0, p1, p2 = ring_atoms[0], ring_atoms[1], ring_atoms[2]
    v1 = (p1.x - p0.x, p1.y - p0.y, p1.z - p0.z)
    v2 = (p2.x - p0.x, p2.y - p0.y, p2.z - p0.z)
    nx = v1[1] * v2[2] - v1[2] * v2[1]
    ny = v1[2] * v2[0] - v1[0] * v2[2]
    nz = v1[0] * v2[1] - v1[1] * v2[0]
    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-5:
        return False
    for pk in ring_atoms[3:]:
        dev = abs(nx * (pk.x - p0.x) + ny * (pk.y - p0.y) + nz * (pk.z - p0.z)) / norm
        if dev > max_dev:
            return False
    return True


def detect_planar_aromatic_rings(
    atoms: List[MolAtom],
    adj_covalent: Dict[int, List[MolBond]],
) -> Tuple[Set[int], Set[Tuple[int, int]]]:
    """
    Detect planar sp2 5- and 6-membered aromatic rings (including eta^5-Cp-,
    indenyl, eta^6-arene, phenyl/PPh3, pyridine/bipyridine, NHC, porphyrin).
    """
    ring_allowed_elems = {"C", "N", "O", "S", "P", "B", "SE", "AS"}
    nbr_map: Dict[int, List[int]] = {}
    for idx, blist in adj_covalent.items():
        if atoms[idx - 1].element.upper() in ring_allowed_elems and len(blist) in (2, 3):
            nbr_map[idx] = [b.a2 if b.a1 == idx else b.a1 for b in blist]

    aromatic_atoms: Set[int] = set()
    aromatic_bonds: Set[Tuple[int, int]] = set()
    seen_rings: Set[frozenset[int]] = set()

    for start in sorted(nbr_map):
        # Bounded DFS for 5- and 6-membered rings where `start` is the smallest index
        stack: List[Tuple[int, List[int]]] = [(start, [start])]
        while stack:
            curr, path = stack.pop()
            for nxt in nbr_map.get(curr, ()):
                if nxt == start and len(path) in (5, 6):
                    ring_key = frozenset(path)
                    if ring_key in seen_rings:
                        continue
                    seen_rings.add(ring_key)

                    # Reject non-chordless cycles
                    chords = 0
                    for u in path:
                        chords += sum(1 for w in nbr_map.get(u, ()) if w in ring_key)
                    if chords != 2 * len(path):
                        continue

                    ring_objs = [atoms[k - 1] for k in path]
                    if not _is_ring_planar(ring_objs, max_dev=0.12):
                        continue

                    # Exclude rings containing saturated sp3 carbons (4 non-metal neighbors, e.g. C5H6 or proline)
                    if any(len(adj_covalent[k]) >= 4 for k in path):
                        continue

                    # Exclude quinone/cyclic imide rings with >= 2 exocyclic carbonyls
                    exo_carbonyls = 0
                    for k in path:
                        if atoms[k - 1].element.upper() == "C":
                            for b in adj_covalent[k]:
                                other = b.a2 if b.a1 == k else b.a1
                                if other not in ring_key and atoms[other - 1].element.upper() == "O":
                                    if len(adj_covalent[other]) == 1 and atoms[k - 1].distance_to(atoms[other - 1]) < 1.28:
                                        exo_carbonyls += 1
                    if exo_carbonyls >= 2:
                        continue

                    aromatic_atoms.update(path)
                    for r_i in range(len(path)):
                        u_id = path[r_i]
                        v_id = path[(r_i + 1) % len(path)]
                        aromatic_bonds.add((min(u_id, v_id), max(u_id, v_id)))

                elif nxt > start and nxt not in path and len(path) < 6:
                    stack.append((nxt, path + [nxt]))

    return aromatic_atoms, aromatic_bonds


def apply_charge_policy(mol: MoleculeData, charge_mode: str = "auto") -> None:
    """
    Assign metal formal charges according to `charge_mode`:
      - 'preserve' / 'zero': keep input charges as-is (0.0 when absent).
      - 'ionic': assign DEFAULT_METAL_CHARGES to any metal lacking an explicit charge.
      - 'auto' (default): preserve explicit input charges; for uncharged inputs,
        keep neutral (0.0) on organometallic complexes (M-C, eta^n, M-H, M-M, M-P)
        so ferrocene / Fe(CO)5 / cisplatin stay electroneutral, while assigning
        ionic charges (+2, +1, +3) to classical protein/hydrated metal ions.
    """
    if charge_mode in ("preserve", "zero"):
        return

    atoms = mol.atoms
    metal_bonds: Dict[int, List[Tuple[MolAtom, MolBond]]] = {a.index: [] for a in atoms if a.is_metal}
    for b in mol.bonds:
        if b.involves_metal:
            u, v = atoms[b.a1 - 1], atoms[b.a2 - 1]
            if u.is_metal:
                metal_bonds[u.index].append((v, b))
            if v.is_metal:
                metal_bonds[v.index].append((u, b))

    any_assigned = any(a.has_explicit_charge for a in atoms)
    any_ligand_charged = any(not a.is_metal and a.charge != 0.0 for a in atoms)

    for a in atoms:
        if not a.is_metal or a.has_explicit_charge:
            continue

        if charge_mode == "ionic":
            a.charge = DEFAULT_METAL_CHARGES.get(a.element.upper(), 2.0)
            a.has_explicit_charge = True
            any_assigned = True
            continue

        # 'auto' mode: check if this metal is an organometallic center in an uncharged ligand environment
        partners = metal_bonds.get(a.index, [])
        has_organometallic_motif = any(
            b.bond_kind in ("metal_haptic", "metal_metal")
            or p.element.upper() in {"C", "H", "P", "B", "SI", "AS"}
            for p, b in partners
        )
        has_uncompensated_halide = (
            not any_ligand_charged
            and any(p.element.upper() in {"F", "CL", "BR", "I"} for p, _ in partners)
        )

        if (has_organometallic_motif or has_uncompensated_halide) and not any_ligand_charged:
            # Keep 0.0000 so neutral organometallic/coordination molecules remain electroneutral
            a.charge = 0.0
        else:
            a.charge = DEFAULT_METAL_CHARGES.get(a.element.upper(), 2.0)
            a.has_explicit_charge = True
            any_assigned = True

    if any_assigned and mol.charge_type == "NO_CHARGES":
        mol.charge_type = "USER_CHARGES"


def assign_sybyl_types_and_bond_orders(mol: MoleculeData) -> List[str]:
    """
    Assign Tripos Sybyl atom types and bond orders with full awareness of
    organometallic bonding (M-C#O carbonyls, M-CN, NHC carbenes, sigma-alkyl/aryl,
    eta^5-Cp / eta^6-arene haptic rings, and eta^2-alkenes/alkynes).
    """
    atoms = mol.atoms
    adj_covalent: Dict[int, List[MolBond]] = {a.index: [] for a in atoms}
    sigma_metal_nbrs: Dict[int, List[MolAtom]] = {a.index: [] for a in atoms}
    haptic_metal_nbrs: Dict[int, List[MolAtom]] = {a.index: [] for a in atoms}

    for b in mol.bonds:
        if b.bond_kind == "covalent":
            adj_covalent[b.a1].append(b)
            adj_covalent[b.a2].append(b)
        elif b.bond_kind == "metal_sigma":
            u, v = atoms[b.a1 - 1], atoms[b.a2 - 1]
            if u.is_metal and not v.is_metal:
                sigma_metal_nbrs[v.index].append(u)
            elif v.is_metal and not u.is_metal:
                sigma_metal_nbrs[u.index].append(v)
        elif b.bond_kind == "metal_haptic":
            u, v = atoms[b.a1 - 1], atoms[b.a2 - 1]
            if u.is_metal and not v.is_metal:
                haptic_metal_nbrs[v.index].append(u)
            elif v.is_metal and not u.is_metal:
                haptic_metal_nbrs[u.index].append(v)

    def _cov_neighbors(idx: int) -> List[MolAtom]:
        return [atoms[(b.a2 if b.a1 == idx else b.a1) - 1] for b in adj_covalent[idx]]

    aromatic_atoms, aromatic_bonds = detect_planar_aromatic_rings(atoms, adj_covalent)

    # Upgrade bond orders on covalent framework (aromatic rings, M-C#O carbonyls, C#N, alkenes, amides)
    for b in mol.bonds:
        if b.bond_kind != "covalent" or b.bond_type != "1":
            continue
        pair = (min(b.a1, b.a2), max(b.a1, b.a2))
        u, v = atoms[b.a1 - 1], atoms[b.a2 - 1]
        dist = u.distance_to(v)
        elems = {u.element.upper(), v.element.upper()}

        if pair in aromatic_bonds:
            b.bond_type = "ar"
            continue

        if u.res_key == v.res_key:
            arom_set = AROMATIC_RES_ATOMS.get(u.res_name.upper())
            if arom_set and u.name.upper() in arom_set and v.name.upper() in arom_set:
                b.bond_type = "ar"
                continue
            if not u.is_hetatm and {u.name.upper(), v.name.upper()} == {"C", "O"}:
                b.bond_type = "2"
                continue

        if not u.is_hetatm and not v.is_hetatm and {u.name.upper(), v.name.upper()} == {"C", "N"}:
            b.bond_type = "am"
            continue

        # Metal carbonyl (M-C#O or mu-CO) & cyanide/isocyanide (M-C#N-R)
        if elems == {"C", "O"}:
            c_atom = u if u.element.upper() == "C" else v
            o_atom = v if c_atom is u else u
            n_m_sigma = len(sigma_metal_nbrs[c_atom.index])
            if len(adj_covalent[c_atom.index]) == 1 and len(adj_covalent[o_atom.index]) == 1 and n_m_sigma >= 1:
                b.bond_type = "3" if (n_m_sigma == 1 and dist < 1.19) else "2"
                continue
            if len(adj_covalent[o_atom.index]) == 1 and dist < 1.28:
                b.bond_type = "2"
                continue

        if elems in ({"C"}, {"C", "N"}):
            # Triple bond (alkyne, nitrile, cyanide, eta^2-alkyne ~1.14-1.24 A)
            if dist < 1.24 and len(adj_covalent[u.index]) <= 2 and len(adj_covalent[v.index]) <= 2:
                b.bond_type = "3"
                continue
            # Double bond (alkene, eta^2-alkene, imine ~1.25-1.38 A when sp2)
            if elems == {"C"} and dist < 1.40 and len(adj_covalent[u.index]) <= 3 and len(adj_covalent[v.index]) <= 3:
                # Eta^2-alkene or unfunctionalized C=C
                if (haptic_metal_nbrs[u.index] and haptic_metal_nbrs[v.index]) or dist < 1.36:
                    b.bond_type = "2"
                    continue

    sybyl_types: List[str] = []
    for a in atoms:
        if a.sybyl_hint:
            sybyl_types.append(a.sybyl_hint)
            continue

        elem = a.element.upper()
        if a.is_metal:
            sybyl_types.append(elem.capitalize())
            continue

        bonds = adj_covalent[a.index]
        nbrs = _cov_neighbors(a.index)
        cov_deg = len(nbrs)
        sig_m_deg = len(sigma_metal_nbrs[a.index])
        is_haptic = len(haptic_metal_nbrs[a.index]) > 0

        has_ar = any(b.bond_type == "ar" for b in bonds) or (a.index in aromatic_atoms)
        has_double = any(b.bond_type == "2" for b in bonds)
        has_triple = any(b.bond_type == "3" for b in bonds)
        has_am = any(b.bond_type == "am" for b in bonds)

        if elem == "H":
            sybyl_types.append("H")
        elif elem == "C":
            # Terminal carbonyl M-C#O or sigma-alkynyl / cyanide M-C#N -> C.1
            if has_triple or (cov_deg == 1 and sig_m_deg == 1 and nbrs[0].element.upper() in {"O", "N", "C"} and a.distance_to(nbrs[0]) < 1.24):
                sybyl_types.append("C.1")
            elif has_ar or (a.res_name.upper() in AROMATIC_RES_ATOMS and a.name.upper() in AROMATIC_RES_ATOMS[a.res_name.upper()]):
                sybyl_types.append("C.ar")
            elif a.res_name.upper() == "ARG" and a.name.upper() == "CZ":
                sybyl_types.append("C.cat")
            elif cov_deg == 2 and sig_m_deg == 0 and any(nb.element.upper() in {"C", "N"} and a.distance_to(nb) < 1.24 for nb in nbrs):
                sybyl_types.append("C.1")
            # Bridging carbonyl mu-CO, Fischer/Schrock carbene M=CR2, NHC, sigma-vinyl/aryl, or eta^2/eta^3/eta^4 pi-carbon
            elif has_double or has_am or is_haptic or (cov_deg + sig_m_deg == 3 and cov_deg <= 3):
                # Distinguish sp3 methyl/alkyl M-CH3 (cov_deg=3, sig_m_deg=1 -> sum=4 -> C.3!) from sp2 (sum=3 -> C.2)
                sybyl_types.append("C.2")
            else:
                sybyl_types.append("C.3")
        elif elem == "N":
            if has_ar:
                sybyl_types.append("N.ar")
            elif has_triple or (cov_deg == 1 and nbrs and a.distance_to(nbrs[0]) < 1.20):
                sybyl_types.append("N.1")
            elif has_am or any(
                nb.element.upper() == "C"
                and any(
                    o.element.upper() == "O" and len(adj_covalent[o.index]) == 1 and nb.distance_to(o) < 1.30
                    for o in _cov_neighbors(nb.index)
                )
                for nb in nbrs
            ):
                sybyl_types.append("N.am")
            elif cov_deg >= 4:
                sybyl_types.append("N.4")
            elif has_double:
                sybyl_types.append("N.2")
            elif a.res_name.upper() == "ARG" and a.name.upper() in {"NE", "NH1", "NH2"}:
                sybyl_types.append("N.pl3")
            else:
                sybyl_types.append("N.3")
        elif elem == "O":
            is_co2 = False
            if cov_deg == 1 and nbrs[0].element.upper() == "C":
                c_nb = nbrs[0]
                term_os = [
                    x for x in _cov_neighbors(c_nb.index)
                    if x.element.upper() == "O" and len(adj_covalent[x.index]) == 1 and c_nb.distance_to(x) < 1.32
                ]
                if len(term_os) == 2:
                    is_co2 = True
            if is_co2:
                sybyl_types.append("O.co2")
            elif has_triple or has_double or (cov_deg == 1 and nbrs and a.distance_to(nbrs[0]) < 1.28):
                sybyl_types.append("O.2")
            else:
                sybyl_types.append("O.3")
        elif elem == "S":
            o_term = sum(1 for nb in nbrs if nb.element.upper() == "O" and len(adj_covalent[nb.index]) == 1)
            if o_term >= 2:
                sybyl_types.append("S.O2")
            elif o_term == 1:
                sybyl_types.append("S.O")
            elif has_double or (cov_deg == 1 and nbrs and a.distance_to(nbrs[0]) < 1.72):
                sybyl_types.append("S.2")
            else:
                sybyl_types.append("S.3")
        elif elem == "P":
            sybyl_types.append("P.3")
        else:
            sybyl_types.append(elem.capitalize())

    return sybyl_types


# ---------------------------------------------------------------------------
# Tripos .mol2 Writer
# ---------------------------------------------------------------------------

def format_mol2_block(
    mol: MoleculeData,
    sybyl_types: List[str],
    metal_bond_type: str = "1",
    haptic_bond_type: str = "1",
    mol_type_override: Optional[str] = None,
) -> str:
    emitted_bonds: List[Tuple[int, int, str]] = []
    for b in sorted(mol.bonds, key=lambda x: (x.a1, x.a2)):
        if b.bond_kind == "metal_haptic":
            if haptic_bond_type.lower() == "none":
                continue
            bt = haptic_bond_type
        elif b.bond_kind in ("metal_sigma", "metal_metal"):
            if metal_bond_type.lower() == "none":
                continue
            bt = b.bond_type if (metal_bond_type == "1" and b.bond_type in ("2", "3")) else metal_bond_type
        else:
            bt = b.bond_type
        emitted_bonds.append((b.a1, b.a2, bt))

    subst_map: Dict[Tuple[str, int, str], int] = {}
    subst_entries: List[Tuple[int, str, int, str, str]] = []
    atom_subst_info: List[Tuple[int, str]] = []

    for a in mol.atoms:
        key = a.res_key
        if key not in subst_map:
            s_id = len(subst_map) + 1
            subst_map[key] = s_id
            chain, seq, rname = key
            s_name = f"{rname}{seq}"
            subst_entries.append((s_id, s_name, a.index, chain, rname))
        s_id = subst_map[key]
        s_name = f"{key[2]}{key[1]}"
        atom_subst_info.append((s_id, s_name))

    has_polymer = any(not a.is_hetatm for a in mol.atoms)
    mol_type = mol_type_override or ("BIOPOLYMER" if has_polymer else "SMALL")

    out: List[str] = [
        "@<TRIPOS>MOLECULE",
        mol.name or "MOLECULE",
        f"{len(mol.atoms):5d} {len(emitted_bonds):5d} {len(subst_entries):5d}     0     0",
        mol_type,
        mol.charge_type,
        "",
        "@<TRIPOS>ATOM",
    ]

    for a, stype, (sub_id, sub_name) in zip(mol.atoms, sybyl_types, atom_subst_info):
        out.append(
            f"{a.index:7d} {a.name:<8s} {a.x:10.4f} {a.y:10.4f} {a.z:10.4f} "
            f"{stype:<7s} {sub_id:4d} {sub_name:<8s} {a.charge:9.4f}"
        )

    out.append("@<TRIPOS>BOND")
    for b_idx, (a1, a2, bt) in enumerate(emitted_bonds, start=1):
        out.append(f"{b_idx:6d} {a1:6d} {a2:6d} {bt}")

    out.append("@<TRIPOS>SUBSTRUCTURE")
    for s_id, s_name, root_atom, chain, rname in subst_entries:
        out.append(f"{s_id:6d} {s_name:<8s} {root_atom:6d} RESIDUE           1 {chain:<3s}   {rname}")

    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Conversion Dispatcher & CLI
# ---------------------------------------------------------------------------

def convert_file(
    input_path: Path,
    output_path: Path,
    keep_water: bool = False,
    metal_cutoff: float = 2.8,
    metal_bond_type: str = "1",
    haptic_bond_type: str = "1",
    charge_mode: str = "auto",
    mol_type: Optional[str] = None,
) -> Tuple[int, int, int]:
    ext = input_path.suffix.lower()
    if ext in (".pdb", ".ent"):
        mols = read_pdb_or_pdbqt(input_path, is_pdbqt=False, keep_water=keep_water)
    elif ext == ".pdbqt":
        mols = read_pdb_or_pdbqt(input_path, is_pdbqt=True, keep_water=keep_water)
    elif ext in (".sdf", ".mol"):
        mols = read_sdf_or_mol(input_path)
    elif ext == ".xyz":
        mols = read_xyz(input_path)
    elif ext in (".cif", ".mmcif"):
        mols = read_mmcif(input_path, keep_water=keep_water)
    elif ext in (".smi", ".smiles"):
        mols = read_smiles_via_toolkit(input_path)
    else:
        raise ValueError(
            f"Unsupported extension '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    mol2_blocks: List[str] = []
    total_atoms = 0
    total_metals = 0
    for mol in mols:
        perceive_missing_bonds(mol, metal_cutoff=metal_cutoff)
        apply_charge_policy(mol, charge_mode=charge_mode)
        sybyl_types = assign_sybyl_types_and_bond_orders(mol)
        mol2_blocks.append(
            format_mol2_block(
                mol,
                sybyl_types=sybyl_types,
                metal_bond_type=metal_bond_type,
                haptic_bond_type=haptic_bond_type,
                mol_type_override=mol_type,
            )
        )
        total_atoms += len(mol.atoms)
        total_metals += sum(1 for a in mol.atoms if a.is_metal)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(mol2_blocks), encoding="utf-8")
    return len(mols), total_atoms, total_metals


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Convert .pdb, .pdbqt, .sdf, .mol, .xyz, .cif/.mmcif, or .smi files into "
            "Tripos .mol2 format while preserving organometallic motifs (M-C, eta^n Cp/arene, "
            "M-CO, M-H, M-M), charges, and coordination geometry."
        )
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input structure file OR directory of structure files for batch conversion.",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output .mol2 file path (or output directory when input is a directory).",
    )
    parser.add_argument(
        "--keep-water",
        action="store_true",
        help="Keep crystallographic water (HOH/WAT) molecules in PDB/mmCIF inputs.",
    )
    parser.add_argument(
        "--metal-cutoff",
        type=float,
        default=2.8,
        help="Base coordination distance cutoff in Angstroms (combined with covalent radii; 0 for explicit CONECT only, default: 2.8).",
    )
    parser.add_argument(
        "--metal-bond-type",
        choices=["1", "du", "ar", "none"],
        default="1",
        help="MOL2 bond type for sigma metal-ligand and M-M bonds: '1' (default), 'du' (dummy), 'ar', or 'none'.",
    )
    parser.add_argument(
        "--haptic-bond-type",
        choices=["1", "du", "ar", "none"],
        default="1",
        help="MOL2 bond type for pi-haptic eta^n (Cp, arene, alkene, allyl) metal bonds: '1' (default), 'du' (Tripos dummy bond), 'ar', or 'none'.",
    )
    parser.add_argument(
        "--charge-mode",
        choices=["auto", "preserve", "ionic", "zero"],
        default="auto",
        help=(
            "Charge handling when formal charges are absent: 'auto' (default, keeps neutral "
            "organometallics neutral while assigning ionic charges to uncomplexed/protein metal ions), "
            "'ionic' (always assign default oxidation charge), or 'preserve'/'zero'."
        ),
    )
    parser.add_argument(
        "--mol-type",
        choices=["SMALL", "BIOPOLYMER", "PROTEIN"],
        default=None,
        help="Override @<TRIPOS>MOLECULE type (auto-detected by default).",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    in_path: Path = args.input
    if not in_path.exists():
        parser.error(f"Input path does not exist: {in_path}")

    if in_path.is_dir():
        out_dir = args.output or (in_path / "mol2_converted")
        files = sorted(
            p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if not files:
            print(f"No supported structure files found in {in_path}")
            return 1
        for f in files:
            target = out_dir / f"{f.stem}.mol2"
            n_mols, n_atoms, n_metals = convert_file(
                f,
                target,
                keep_water=args.keep_water,
                metal_cutoff=args.metal_cutoff,
                metal_bond_type=args.metal_bond_type,
                haptic_bond_type=args.haptic_bond_type,
                charge_mode=args.charge_mode,
                mol_type=args.mol_type,
            )
            print(f"Converted {f.name} -> {target} ({n_mols} record(s), {n_atoms} atoms, {n_metals} metal(s))")
        return 0

    out_file = args.output or in_path.with_suffix(".mol2")
    n_mols, n_atoms, n_metals = convert_file(
        in_path,
        out_file,
        keep_water=args.keep_water,
        metal_cutoff=args.metal_cutoff,
        metal_bond_type=args.metal_bond_type,
        haptic_bond_type=args.haptic_bond_type,
        charge_mode=args.charge_mode,
        mol_type=args.mol_type,
    )
    print(f"Saved {out_file} | Molecules: {n_mols} | Atoms: {n_atoms} | Metals preserved: {n_metals}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
