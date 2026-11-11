"""mmCIF -> RDKit ligand, with connectivity from the Chemical Component Dictionary.

Why this exists: mmCIF is the archival truth for a deposited structure, but it carries
connectivity by REFERENCE - the atom_site loop has no bonds. Bond orders live in the CCD
(_chem_comp_bond). AtomFlow's loader has no .cif branch at all, so an mmCIF ligand cannot
reach the model without this step.

Deliberate choices, following DATA_REQUIREMENTS.md:
  * Observed coordinates are preserved; missing atoms are NEVER filled from the ideal
    conformer. A bond whose partner is unobserved is dropped and recorded.
  * Formal charge is read from the file; oxidation state is never inferred from it.
  * altloc and occupancy choices are recorded rather than silently applied.
  * Metal-donor bonds come through as whatever the CCD says (usually SING), which is why
    sanitization skips the valence check - the same reason the SDF path needs it.
"""
import gzip, json, os, re

DEFAULT_CCD = "/nemo/project/proj-datachallenge/2026/proj5-yip/data/ccd/components.cif.gz"
WATERS = {"HOH", "WAT", "DOD", "H2O"}
_ORDER = {"SING": 1, "DOUB": 2, "TRIP": 3, "QUAD": 4, "AROM": 12}


def ccd_block(comp_id, ccd_path=None, cache_dir=None):
    """Extract one component's text block from the gzipped CCD, cached on disk.

    Streams rather than parsing all 115 MB: finds `data_<COMP>` and stops at the next
    `data_`. Returns the block text.
    """
    comp_id = comp_id.strip().upper()
    ccd_path = ccd_path or os.environ.get("ATOMFLOW_CCD", DEFAULT_CCD)
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cpath = os.path.join(cache_dir, comp_id + ".cif")
        if os.path.isfile(cpath):
            return open(cpath).read()
    if not os.path.isfile(ccd_path):
        raise FileNotFoundError(f"CCD not found at {ccd_path}; set ATOMFLOW_CCD")
    want = "data_" + comp_id
    lines, grabbing = [], False
    with gzip.open(ccd_path, "rt") as fh:
        for line in fh:
            if line.startswith("data_"):
                if grabbing:
                    break
                grabbing = line.strip() == want
            if grabbing:
                lines.append(line)
    if not lines:
        raise KeyError(f"component {comp_id} not in CCD")
    text = "".join(lines)
    if cache_dir:
        open(os.path.join(cache_dir, comp_id + ".cif"), "w").write(text)
    return text


def ccd_bonds(comp_id, ccd_path=None, cache_dir=None):
    """[(atom_name_1, atom_name_2, rdkit_bond_order_int, aromatic_flag), ...]"""
    import gemmi
    doc = gemmi.cif.read_string(ccd_block(comp_id, ccd_path, cache_dir))
    blk = doc.sole_block()
    tab = blk.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order",
                                        "?pdbx_aromatic_flag"])
    out = []
    for row in tab:
        a1 = row.str(0).strip()
        a2 = row.str(1).strip()
        order = _ORDER.get(row.str(2).strip().upper(), 1)
        arom = (len(row) > 3 and row.has(3) and row.str(3).strip().upper() == "Y")
        out.append((a1, a2, order, arom))
    return out


def observed_atoms(cif_path, comp_id=None, altloc=None):
    """Observed ligand atoms from an mmCIF. Returns (atoms, meta)."""
    import gemmi
    st = gemmi.read_structure(cif_path)
    st.setup_entities()
    cands = {}
    for model in st:
        for chain in model:
            for res in chain:
                nm = res.name.strip().upper()
                if nm in WATERS:
                    continue
                if comp_id and nm != comp_id.strip().upper():
                    continue
                if not comp_id and res.het_flag != "H":
                    continue
                cands.setdefault(nm, []).append((chain.name, res.seqid.num, res))
        break  # first MODEL only
    if not cands:
        raise KeyError(f"no ligand residue {comp_id or '(any HETATM)'} in {cif_path}")
    if comp_id is None and len(cands) > 1:
        raise ValueError(f"{len(cands)} distinct components present "
                         f"({sorted(cands)}); pass comp_id explicitly")
    nm = comp_id.strip().upper() if comp_id else next(iter(cands))
    chain_name, seqid, res = cands[nm][0]
    atoms, altlocs, occs = [], set(), []
    for at in res:
        al = (at.altloc or "").strip()
        if al:
            altlocs.add(al)
            if altloc is None:
                altloc = al          # take the first altloc seen, and say so
            if al != altloc:
                continue
        atoms.append({"name": at.name.strip(), "element": at.element.name.upper(),
                      "charge": int(at.charge), "xyz": (at.pos.x, at.pos.y, at.pos.z),
                      "occ": float(at.occ), "bfactor": float(at.b_iso)})
        occs.append(float(at.occ))
    meta = {"comp_id": nm, "chain": chain_name, "seqid": seqid,
            "n_copies_in_file": len(cands[nm]), "altlocs_present": sorted(altlocs),
            "altloc_used": altloc, "min_occupancy": (min(occs) if occs else None),
            "source_file": os.path.abspath(cif_path)}
    return atoms, meta


def build_mol(atoms, bonds, meta):
    """RWMol from observed atoms + CCD bonds. Unobserved partners are dropped, not filled."""
    from rdkit import Chem
    from rdkit.Chem import SanitizeFlags
    from rdkit.Geometry import Point3D
    rw = Chem.RWMol()
    index = {}
    for i, a in enumerate(atoms):
        at = Chem.Atom(Chem.GetPeriodicTable().GetAtomicNumber(a["element"].capitalize()))
        at.SetFormalCharge(a["charge"])
        at.SetNoImplicit(True)
        at.SetProp("name", a["name"])
        index[a["name"]] = rw.AddAtom(at)
    dropped = []
    for a1, a2, order, arom in bonds:
        if a1 not in index or a2 not in index:
            dropped.append((a1, a2, "unobserved atom"))
            continue
        bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
              4: Chem.BondType.QUADRUPLE, 12: Chem.BondType.AROMATIC}[order]
        rw.AddBond(index[a1], index[a2], bt)
    mol = rw.GetMol()
    conf = Chem.Conformer(mol.GetNumAtoms())
    for a in atoms:
        x, y, z = a["xyz"]
        conf.SetAtomPosition(index[a["name"]], Point3D(x, y, z))
    mol.AddConformer(conf, assignId=True)
    # Valence check off: metal-donor bonds come through as plain bonds and would be
    # rejected, exactly as in the SDF path.
    Chem.SanitizeMol(mol, sanitizeOps=SanitizeFlags.SANITIZE_ALL ^
                     SanitizeFlags.SANITIZE_PROPERTIES)
    Chem.FastFindRings(mol)
    mol.SetProp("_metal_lenient_sanitize", "1")
    meta = dict(meta)
    meta["n_atoms_observed"] = len(atoms)
    meta["n_bonds_ccd"] = len(bonds)
    meta["n_bonds_dropped_unobserved"] = len(dropped)
    meta["dropped_bonds"] = dropped[:50]
    meta["missing_atoms_not_filled"] = True
    return mol, meta


def mmcif_to_sdf(cif_path, out_sdf, comp_id=None, ccd_path=None, cache_dir=None,
                 altloc=None):
    """Full conversion. Writes <out_sdf> and <out_sdf>.provenance.json. Returns meta."""
    from rdkit import Chem
    atoms, meta = observed_atoms(cif_path, comp_id, altloc)
    bonds = ccd_bonds(meta["comp_id"], ccd_path, cache_dir)
    mol, meta = build_mol(atoms, bonds, meta)
    mol.SetProp("_Name", meta["comp_id"])
    os.makedirs(os.path.dirname(os.path.abspath(out_sdf)), exist_ok=True)
    w = Chem.SDWriter(out_sdf)
    w.write(mol)
    w.close()
    meta["out_sdf"] = os.path.abspath(out_sdf)
    with open(out_sdf + ".provenance.json", "w") as fh:
        json.dump(meta, fh, indent=2)
    return meta
