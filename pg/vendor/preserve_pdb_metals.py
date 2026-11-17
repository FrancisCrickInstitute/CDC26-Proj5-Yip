#!/usr/bin/env python3
"""
preserve_pdb_metals.py

Adapts PDB files so metal ions, cofactors/ligands (HETATM), and coordination
bonds (CONECT) conform strictly to the PDB v3.3 standard and survive external
preprocessing tools (e.g., pdbfixer, pdb4amber, reduce, OpenBabel, PyMOL)
even when atoms are stripped or serial numbers are renumbered.

Usage modes:
  1. Adapt / fix a single PDB (fixes metal column alignment, element/charge
     columns, TER placement, and auto-generates missing metal CONECT records):
       python preserve_pdb_metals.py original.pdb -o adapted.pdb

  2. Restore HETATM & CONECT into an already-preprocessed PDB (matches atoms
     by 3D coordinates so renumbered atom serials do not break CONECT bonds):
       python preserve_pdb_metals.py original.pdb --preprocessed cleaned.pdb -o final.pdb

  3. Wrap any preprocessing command in one step:
       python preserve_pdb_metals.py original.pdb \
           --preprocess-cmd "pdbfixer {input} --output={output} --add-atoms=all" \
           -o final.pdb
"""

from __future__ import annotations

import argparse
import math
import shlex
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

WATER_RESNAMES: Set[str] = {"HOH", "WAT", "TIP", "TIP3", "SOL", "DOD", "H2O"}

METAL_ELEMENTS: Set[str] = {
    "LI", "BE", "NA", "MG", "AL", "K", "CA", "SC", "TI", "V", "CR", "MN",
    "FE", "CO", "NI", "CU", "ZN", "GA", "RB", "SR", "Y", "ZR", "NB", "MO",
    "TC", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "CS", "BA", "LA", "CE",
    "PR", "ND", "PM", "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB",
    "LU", "HF", "TA", "W", "RE", "OS", "IR", "PT", "AU", "HG", "TL", "PB",
    "BI",
}

DEFAULT_METAL_CHARGES: Dict[str, str] = {
    "LI": "1+", "NA": "1+", "K": "1+", "RB": "1+", "CS": "1+", "AG": "1+",
    "MG": "2+", "CA": "2+", "SR": "2+", "BA": "2+", "MN": "2+", "FE": "2+",
    "CO": "2+", "NI": "2+", "CU": "2+", "ZN": "2+", "CD": "2+", "HG": "2+",
    "PT": "2+", "PD": "2+", "PB": "2+",
    "AL": "3+", "GA": "3+", "IN": "3+", "FE3": "3+", "LA": "3+", "GD": "3+",
}

COORDINATING_DONOR_ELEMENTS: Set[str] = {"N", "O", "S", "SE", "F", "CL", "BR", "I", "P", "C"}


@dataclass
class AtomRecord:
    record_type: str  # "ATOM" or "HETATM"
    serial: int
    name: str
    alt_loc: str
    res_name: str
    chain_id: str
    res_seq: int
    i_code: str
    x: float
    y: float
    z: float
    occupancy: float = 1.00
    temp_factor: float = 0.00
    seg_id: str = ""
    element: str = ""
    charge: str = ""

    def __post_init__(self) -> None:
        if not self.element:
            self.element = infer_element(self.name, self.res_name, self.record_type)

    @property
    def is_metal(self) -> bool:
        return self.element.upper() in METAL_ELEMENTS

    @property
    def is_water(self) -> bool:
        return self.res_name.strip().upper() in WATER_RESNAMES

    def distance_to(self, other: "AtomRecord") -> float:
        dx = self.x - other.x
        dy = self.y - other.y
        dz = self.z - other.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def normalize_metal_fields(self, assign_default_charge: bool = True) -> None:
        """Ensure strict PDB v3.3 alignment for metal ions."""
        if not self.is_metal:
            return
        elem = self.element.upper()
        self.record_type = "HETATM"
        self.element = elem

        # Standardize atom name alignment: 2-letter metals MUST start at col 13 (e.g. "ZN  ")
        # so parsers never confuse "CA  " (Calcium) with " CA " (alpha-carbon).
        stripped_name = self.name.strip().upper()
        if stripped_name == elem:
            if len(elem) == 2:
                self.name = f"{elem:<4s}"
            else:
                self.name = f" {elem:<3s}"

        if assign_default_charge and not self.charge.strip():
            key = "FE3" if (elem == "FE" and self.res_name.strip().upper() in {"FE", "FE3"}) else elem
            self.charge = DEFAULT_METAL_CHARGES.get(key, DEFAULT_METAL_CHARGES.get(elem, ""))

    def format_pdb_line(self) -> str:
        rec = f"{self.record_type:<6s}"[:6]
        serial_str = format_serial(self.serial)

        # Format 4-char atom name according to PDB v3.3 rules if unpadded
        if len(self.name) == 4:
            name_str = self.name
        else:
            elem = self.element.strip().upper()
            raw = self.name.strip()
            if len(elem) == 2 and raw.upper().startswith(elem):
                name_str = f"{raw:<4s}"[:4]
            elif len(raw) == 4:
                name_str = raw
            else:
                name_str = f" {raw:<3s}"[:4]

        alt = (self.alt_loc or " ")[0]
        res = f"{self.res_name.strip():>3s}"[:3]
        chain = (self.chain_id or " ")[0]
        res_seq_str = f"{self.res_seq:4d}"[-4:]
        icode = (self.i_code or " ")[0]
        seg = f"{self.seg_id:<4s}"[:4]
        elem_str = f"{self.element.strip().upper():>2s}"[:2]
        chg_str = f"{self.charge.strip():<2s}"[:2]

        return (
            f"{rec}{serial_str} {name_str}{alt}{res} {chain}{res_seq_str}{icode}   "
            f"{self.x:8.3f}{self.y:8.3f}{self.z:8.3f}"
            f"{self.occupancy:6.2f}{self.temp_factor:6.2f}      "
            f"{seg}{elem_str}{chg_str}"
        )


@dataclass
class ParsedPDB:
    header_lines: List[str] = field(default_factory=list)
    atoms: List[AtomRecord] = field(default_factory=list)
    conect: Dict[int, Set[int]] = field(default_factory=dict)


def format_serial(serial: int) -> str:
    """Format atom serial in 5 columns (falls back to hex above 99999)."""
    if serial <= 99999:
        return f"{serial:5d}"
    return f"{serial:05X}"[-5:]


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


def infer_element(atom_name: str, res_name: str, record_type: str) -> str:
    """Infer chemical element when columns 77-78 are missing."""
    res_clean = res_name.strip().upper()
    name_clean = "".join(ch for ch in atom_name if ch.isalpha()).upper()
    res_alpha = "".join(ch for ch in res_clean if ch.isalpha())

    # If both residue and atom name denote a known metal ion (even if misaligned or marked ATOM)
    if res_alpha in METAL_ELEMENTS and (name_clean == res_alpha or name_clean.startswith(res_alpha)):
        return res_alpha

    # Respect col 13 vs col 14 convention in 4-char atom field (e.g. "ZN  " vs " CA ")
    if len(atom_name) >= 2 and atom_name[0].isalpha() and atom_name[:2].strip().upper() in METAL_ELEMENTS:
        if record_type == "HETATM" or res_clean in METAL_ELEMENTS:
            return atom_name[:2].strip().upper()

    # Halogens in HETATM ligands (CL, BR)
    if record_type == "HETATM" and name_clean[:2] in {"CL", "BR", "SE"}:
        return name_clean[:2]

    if not name_clean:
        return "C"
    return name_clean[0]


def parse_atom_line(line: str) -> AtomRecord:
    padded = line.rstrip("\r\n").ljust(80)
    record_type = padded[0:6].strip().upper()
    serial = parse_serial(padded[6:11]) or 0
    name = padded[12:16]
    alt_loc = padded[16:17]
    res_name = padded[17:20].strip()
    chain_id = padded[21:22]
    try:
        res_seq = int(padded[22:26].strip())
    except ValueError:
        res_seq = 1
    i_code = padded[26:27]
    x = float(padded[30:38].strip())
    y = float(padded[38:46].strip())
    z = float(padded[46:54].strip())

    occ_str = padded[54:60].strip()
    bfac_str = padded[60:66].strip()
    occupancy = float(occ_str) if occ_str else 1.00
    temp_factor = float(bfac_str) if bfac_str else 0.00
    seg_id = padded[72:76].strip()
    element = padded[76:78].strip().upper()
    charge = padded[78:80].strip()

    return AtomRecord(
        record_type=record_type,
        serial=serial,
        name=name,
        alt_loc=alt_loc,
        res_name=res_name,
        chain_id=chain_id,
        res_seq=res_seq,
        i_code=i_code,
        x=x,
        y=y,
        z=z,
        occupancy=occupancy,
        temp_factor=temp_factor,
        seg_id=seg_id,
        element=element,
        charge=charge,
    )


def parse_pdb(path: Path) -> ParsedPDB:
    parsed = ParsedPDB()
    header_prefixes = ("HEADER", "TITLE ", "COMPND", "SOURCE", "KEYWDS", "EXPDTA", "REMARK", "CRYST1")

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")
            rec = line[:6].strip().upper()
            if rec in ("ATOM", "HETATM"):
                parsed.atoms.append(parse_atom_line(line))
            elif rec == "CONECT":
                # Fixed 5-column fields starting at col 7: [6:11], [11:16], [16:21], [21:26], [26:31]
                src = parse_serial(line[6:11])
                if src is None:
                    continue
                for offset in range(11, len(line), 5):
                    dst = parse_serial(line[offset : offset + 5])
                    if dst is not None and dst != src:
                        parsed.conect.setdefault(src, set()).add(dst)
                        parsed.conect.setdefault(dst, set()).add(src)
            elif line.startswith(header_prefixes):
                parsed.header_lines.append(line)

    return parsed


def detect_metal_coordination(
    atoms: List[AtomRecord],
    cutoff: float = 2.8,
) -> Dict[int, Set[int]]:
    """Auto-detect coordination bonds between metal ions and nearby donor atoms."""
    bonds: Dict[int, Set[int]] = {}
    metals = [a for a in atoms if a.is_metal]
    if not metals:
        return bonds

    for metal in metals:
        for candidate in atoms:
            if candidate.serial == metal.serial or candidate.is_metal:
                continue
            if candidate.element.upper() not in COORDINATING_DONOR_ELEMENTS:
                continue
            dist = metal.distance_to(candidate)
            if 0.5 <= dist <= cutoff:
                bonds.setdefault(metal.serial, set()).add(candidate.serial)
                bonds.setdefault(candidate.serial, set()).add(metal.serial)
    return bonds


def match_atom_in_target(
    ref_atom: AtomRecord,
    target_atoms: List[AtomRecord],
    coord_tol: float = 0.5,
    exclude_ids: Optional[Set[int]] = None,
) -> Optional[AtomRecord]:
    """Find the corresponding atom in a preprocessed PDB by 3D coordinates & element."""
    best: Optional[AtomRecord] = None
    best_score: Tuple[float, int] = (coord_tol + 1.0, 1)
    ref_elem = ref_atom.element.upper()

    for cand in target_atoms:
        if exclude_ids and id(cand) in exclude_ids:
            continue
        if cand.element.upper() != ref_elem:
            continue
        d = ref_atom.distance_to(cand)
        if d <= coord_tol:
            # Prefer exact residue/atom/altLoc match when coordinates are nearly identical
            meta_penalty = 0 if (
                cand.name.strip() == ref_atom.name.strip()
                and cand.alt_loc == ref_atom.alt_loc
            ) else 1
            score = (round(d, 3), meta_penalty)
            if best is None or score < best_score:
                best_score = score
                best = cand
    return best


def merge_and_preserve(
    original: ParsedPDB,
    preprocessed: Optional[ParsedPDB],
    metals_only: bool = False,
    keep_water: bool = False,
    auto_conect_cutoff: float = 2.8,
    coord_tol: float = 0.5,
    assign_charges: bool = True,
) -> Tuple[List[str], List[AtomRecord], Dict[int, Set[int]]]:
    """
    Preserve HETATM and CONECT records from `original` into `preprocessed`
    (or adapt `original` in-place when `preprocessed` is None).
    """
    orig_by_serial: Dict[int, AtomRecord] = {a.serial: a for a in original.atoms}

    # Combine explicit CONECT from original with auto-detected metal coordination
    orig_bonds: Dict[int, Set[int]] = {k: set(v) for k, v in original.conect.items()}
    if auto_conect_cutoff > 0:
        inferred = detect_metal_coordination(original.atoms, cutoff=auto_conect_cutoff)
        for src, dsts in inferred.items():
            orig_bonds.setdefault(src, set()).update(dsts)

    if preprocessed is None:
        # In-place adaptation mode
        kept_atoms: List[AtomRecord] = []
        old_to_new: Dict[int, int] = {}
        for atom in original.atoms:
            if atom.is_water and not keep_water:
                continue
            atom_copy = AtomRecord(**atom.__dict__)
            atom_copy.normalize_metal_fields(assign_default_charge=assign_charges)
            new_serial = len(kept_atoms) + 1
            old_to_new[atom.serial] = new_serial
            atom_copy.serial = new_serial
            kept_atoms.append(atom_copy)

        new_bonds: Dict[int, Set[int]] = {}
        for old_src, old_dsts in orig_bonds.items():
            if old_src not in old_to_new:
                continue
            for old_dst in old_dsts:
                if old_dst in old_to_new:
                    s, d = old_to_new[old_src], old_to_new[old_dst]
                    new_bonds.setdefault(s, set()).add(d)
                    new_bonds.setdefault(d, set()).add(s)

        return original.header_lines, kept_atoms, new_bonds

    # Restoration mode: start with preprocessed atoms and re-inject missing HETATMs
    base_atoms: List[AtomRecord] = []
    for atom in preprocessed.atoms:
        if atom.is_water and not keep_water:
            continue
        atom_copy = AtomRecord(**atom.__dict__)
        atom_copy.normalize_metal_fields(assign_default_charge=assign_charges)
        base_atoms.append(atom_copy)

    # Select which HETATMs from the original file must be preserved
    hetatms_to_preserve: List[AtomRecord] = []
    for atom in original.atoms:
        if atom.record_type != "HETATM" and not atom.is_metal:
            continue
        if atom.is_water and not keep_water:
            continue
        if metals_only and not atom.is_metal:
            continue
        hetatms_to_preserve.append(atom)

    # Map original atom serials -> atom objects in merged list
    orig_serial_to_merged_atom: Dict[int, AtomRecord] = {}

    # First, match existing base_atoms back to original atoms (protein + any surviving HETATMs)
    claimed_ids: Set[int] = set()
    for orig_atom in original.atoms:
        matched = match_atom_in_target(
            orig_atom, base_atoms, coord_tol=coord_tol, exclude_ids=claimed_ids
        )
        if matched is not None:
            claimed_ids.add(id(matched))
            # If the preprocessor kept a metal ion but corrupted its charge/alignment, fix it
            if orig_atom.is_metal:
                matched.charge = orig_atom.charge or matched.charge
                matched.normalize_metal_fields(assign_default_charge=assign_charges)
            orig_serial_to_merged_atom[orig_atom.serial] = matched

    # Append any missing HETATMs that the preprocessor stripped
    for het in hetatms_to_preserve:
        if het.serial in orig_serial_to_merged_atom:
            continue
        restored = AtomRecord(**het.__dict__)
        restored.record_type = "HETATM"
        restored.normalize_metal_fields(assign_default_charge=assign_charges)
        base_atoms.append(restored)
        orig_serial_to_merged_atom[het.serial] = restored

    # Order polymer ATOM records first, then HETATM records, and assign clean serials 1..N
    polymer_atoms = [a for a in base_atoms if a.record_type == "ATOM" and not a.is_metal]
    hetero_atoms = [a for a in base_atoms if a.record_type != "ATOM" or a.is_metal]
    ordered_atoms = polymer_atoms + hetero_atoms

    for idx, atom in enumerate(ordered_atoms, start=1):
        atom.serial = idx

    # Rebuild CONECT table using the new renumbered serials
    rebuilt_bonds: Dict[int, Set[int]] = {}

    # Preserve any CONECT records already emitted by the preprocessor
    pre_by_old_serial = {a.serial: a for a in preprocessed.atoms}
    for src_old, dsts_old in preprocessed.conect.items():
        src_ref = pre_by_old_serial.get(src_old)
        if not src_ref:
            continue
        src_match = match_atom_in_target(src_ref, ordered_atoms, coord_tol=1e-2)
        if not src_match:
            continue
        for dst_old in dsts_old:
            dst_ref = pre_by_old_serial.get(dst_old)
            if not dst_ref:
                continue
            dst_match = match_atom_in_target(dst_ref, ordered_atoms, coord_tol=1e-2)
            if dst_match and dst_match.serial != src_match.serial:
                rebuilt_bonds.setdefault(src_match.serial, set()).add(dst_match.serial)
                rebuilt_bonds.setdefault(dst_match.serial, set()).add(src_match.serial)

    # Restore original CONECT records (remapped via 3D coordinate matching)
    for orig_src, orig_dsts in orig_bonds.items():
        merged_src = orig_serial_to_merged_atom.get(orig_src)
        if merged_src is None:
            continue
        # Only restore bonds involving at least one HETATM or metal
        src_orig_obj = orig_by_serial.get(orig_src)
        for orig_dst in orig_dsts:
            merged_dst = orig_serial_to_merged_atom.get(orig_dst)
            if merged_dst is None or merged_dst.serial == merged_src.serial:
                continue
            dst_orig_obj = orig_by_serial.get(orig_dst)
            involves_het = (
                (src_orig_obj and (src_orig_obj.record_type == "HETATM" or src_orig_obj.is_metal))
                or (dst_orig_obj and (dst_orig_obj.record_type == "HETATM" or dst_orig_obj.is_metal))
            )
            if involves_het:
                rebuilt_bonds.setdefault(merged_src.serial, set()).add(merged_dst.serial)
                rebuilt_bonds.setdefault(merged_dst.serial, set()).add(merged_src.serial)

    # Also detect coordination to any newly added/repositioned donor atoms around restored metals
    if auto_conect_cutoff > 0:
        fresh_metal_bonds = detect_metal_coordination(ordered_atoms, cutoff=auto_conect_cutoff)
        for s, dsts in fresh_metal_bonds.items():
            rebuilt_bonds.setdefault(s, set()).update(dsts)

    headers = preprocessed.header_lines or original.header_lines
    return headers, ordered_atoms, rebuilt_bonds


def write_pdb(
    output_path: Path,
    headers: List[str],
    atoms: List[AtomRecord],
    bonds: Dict[int, Set[int]],
) -> None:
    lines: List[str] = list(headers)

    serial_cursor = 1
    prev_atom: Optional[AtomRecord] = None

    # Map logical atom index -> final serial (accounting for TER serial increments per PDB spec)
    old_serial_to_final: Dict[int, int] = {}

    for atom in atoms:
        # Insert TER card when transitioning between polymer chains or from ATOM -> HETATM
        if prev_atom is not None and prev_atom.record_type == "ATOM":
            chain_changed = atom.chain_id != prev_atom.chain_id
            entering_het = atom.record_type == "HETATM"
            if chain_changed or entering_het:
                ter_serial = format_serial(serial_cursor)
                res = f"{prev_atom.res_name.strip():>3s}"[:3]
                chain = (prev_atom.chain_id or " ")[0]
                res_seq = f"{prev_atom.res_seq:4d}"[-4:]
                icode = (prev_atom.i_code or " ")[0]
                lines.append(f"TER   {ter_serial}      {res} {chain}{res_seq}{icode}")
                serial_cursor += 1

        old_serial_to_final[atom.serial] = serial_cursor
        atom.serial = serial_cursor
        lines.append(atom.format_pdb_line())
        serial_cursor += 1
        prev_atom = atom

    if prev_atom is not None and prev_atom.record_type == "ATOM":
        ter_serial = format_serial(serial_cursor)
        res = f"{prev_atom.res_name.strip():>3s}"[:3]
        chain = (prev_atom.chain_id or " ")[0]
        res_seq = f"{prev_atom.res_seq:4d}"[-4:]
        icode = (prev_atom.i_code or " ")[0]
        lines.append(f"TER   {ter_serial}      {res} {chain}{res_seq}{icode}")

    # Emit standard PDB CONECT records (max 4 bonded partners per line, sorted by serial)
    remapped_bonds: Dict[int, List[int]] = {}
    for old_src, old_dsts in bonds.items():
        if old_src not in old_serial_to_final:
            continue
        final_src = old_serial_to_final[old_src]
        mapped_dsts = sorted(
            old_serial_to_final[d] for d in old_dsts if d in old_serial_to_final
        )
        if mapped_dsts:
            remapped_bonds[final_src] = mapped_dsts

    for src in sorted(remapped_bonds):
        dsts = remapped_bonds[src]
        for i in range(0, len(dsts), 4):
            chunk = dsts[i : i + 4]
            partner_fields = "".join(format_serial(d) for d in chunk)
            lines.append(f"CONECT{format_serial(src)}{partner_fields}")

    lines.append("END")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_preprocessor(cmd_template: str, input_pdb: Path) -> Path:
    """Run an external preprocessing CLI command and return the temporary output PDB path."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="pdb_prep_"))
    tmp_out = tmp_dir / "preprocessed.pdb"
    if "{input}" not in cmd_template or "{output}" not in cmd_template:
        raise ValueError(
            "--preprocess-cmd must include both '{input}' and '{output}' placeholders."
        )
    formatted_cmd = cmd_template.format(input=str(input_pdb), output=str(tmp_out))
    args = shlex.split(formatted_cmd, posix=(sys.platform != "win32"))
    result = subprocess.run(args, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"Preprocessor failed (exit {result.returncode}):\n{result.stderr or result.stdout}"
        )
    if not tmp_out.exists():
        raise FileNotFoundError(f"Preprocessor did not create output file: {tmp_out}")
    return tmp_out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preserve metal ions, HETATM cofactors, and CONECT records across PDB preprocessing."
    )
    parser.add_argument("original_pdb", type=Path, help="Original input PDB file (with HETATM/metals).")
    parser.add_argument(
        "-p",
        "--preprocessed",
        type=Path,
        default=None,
        help="Already-preprocessed PDB file whose stripped HETATM/CONECT records should be restored.",
    )
    parser.add_argument(
        "-c",
        "--preprocess-cmd",
        type=str,
        default=None,
        help=(
            "External preprocessing command template using {input} and {output}, e.g. "
            "\"pdbfixer {input} --output={output} --add-atoms=all\"."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="Path to write the adapted/preserved PDB file.",
    )
    parser.add_argument(
        "--metals-only",
        action="store_true",
        help="Only restore metal HETATM ions (skip organic ligands/cofactors).",
    )
    parser.add_argument(
        "--keep-water",
        action="store_true",
        help="Keep crystallographic water (HOH/WAT) HETATM records (default: stripped).",
    )
    parser.add_argument(
        "--cutoff",
        type=float,
        default=2.8,
        help="Distance cutoff in Angstroms for auto-detecting metal coordination CONECT bonds (0 to disable, default: 2.8).",
    )
    parser.add_argument(
        "--coord-tol",
        type=float,
        default=0.5,
        help="3D coordinate tolerance in Angstroms for matching renumbered atoms after preprocessing (default: 0.5).",
    )
    parser.add_argument(
        "--no-default-charges",
        action="store_true",
        help="Do not auto-populate default formal charges (e.g. ZN -> 2+) in cols 79-80 when missing.",
    )
    return parser


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if args.preprocessed and args.preprocess_cmd:
        parser.error("Use either --preprocessed or --preprocess-cmd, not both.")

    original_pdb = parse_pdb(args.original_pdb)
    preprocessed_pdb: Optional[ParsedPDB] = None

    if args.preprocess_cmd:
        tmp_preprocessed_path = run_preprocessor(args.preprocess_cmd, args.original_pdb)
        preprocessed_pdb = parse_pdb(tmp_preprocessed_path)
    elif args.preprocessed:
        preprocessed_pdb = parse_pdb(args.preprocessed)

    headers, merged_atoms, merged_bonds = merge_and_preserve(
        original=original_pdb,
        preprocessed=preprocessed_pdb,
        metals_only=args.metals_only,
        keep_water=args.keep_water,
        auto_conect_cutoff=args.cutoff,
        coord_tol=args.coord_tol,
        assign_charges=not args.no_default_charges,
    )

    write_pdb(args.output, headers, merged_atoms, merged_bonds)

    metal_count = sum(1 for a in merged_atoms if a.is_metal)
    het_count = sum(1 for a in merged_atoms if a.record_type == "HETATM")
    conect_pairs = sum(len(v) for v in merged_bonds.values()) // 2
    print(
        f"Saved {args.output} | Total atoms: {len(merged_atoms)} | "
        f"HETATMs: {het_count} (Metals: {metal_count}) | CONECT bonds: {conect_pairs}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
