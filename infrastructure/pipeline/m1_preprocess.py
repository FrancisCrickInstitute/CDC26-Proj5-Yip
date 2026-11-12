"""Module 1 - Data pre-processing.

Selects examples from the provided data under data/processed/ and emits one Item per
example, with its structure/ligand normalised to a chosen interchange FORMAT.

Choosing that format is a first-class experiment, not an implementation detail: the
training data is PDB/mmCIF, but formats differ in whether they can carry the
metal-relevant information downstream (element identity, formal charge, bond orders,
dative/coordination bonds, oxidation state, partial charges). FORMATS is the axis the
format study sweeps; retention is recorded per item so loss is visible, never silent.
"""
import csv, os
from .contracts import Item

# Candidate interchange formats. `retains` lists the metal-relevant facts each format can
# express AT ALL; whether a given writer populates them is what the study measures.
FORMATS = {
    "mmcif":  {"ext": ".cif",   "retains": ["element", "formal_charge", "coords", "occupancy", "altloc", "bond_orders_via_ccd"]},
    "pdb":    {"ext": ".pdb",   "retains": ["element", "formal_charge", "coords", "occupancy", "altloc", "conect"]},
    "sdf":    {"ext": ".sdf",   "retains": ["element", "formal_charge", "coords", "bond_orders"]},
    "mol2":   {"ext": ".mol2",  "retains": ["element", "formal_charge", "coords", "bond_orders", "partial_charges", "atom_types"]},
    "xyz":    {"ext": ".xyz",   "retains": ["element", "coords"]},
    "smiles": {"ext": ".smi",   "retains": ["element", "formal_charge", "bond_orders"]},
}

MANIFESTS = {
    "pdbbind":  "processed/pretrain/pdbbind.csv",
    "scope":    "processed/pretrain/scope.csv",
    "finetune": "processed/finetune/manifest.csv",
    "ligands":  "processed/ligands/ccd_metal_ligands.csv",
}


def _rows(data_root, source):
    with open(os.path.join(data_root, MANIFESTS[source])) as fh:
        return list(csv.DictReader(fh))


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "t")


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _i(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _to_item(row, source, split_col):
    """Map a manifest row onto the Item contract. Column names are the real ones."""
    if source == "finetune":
        metals = [m for m in (row.get("metals") or "").replace(";", ",").split(",") if m.strip()]
        return Item(
            item_id=f"finetune__{row['site_id']}", source=source, split=row.get(split_col, ""),
            protein_path=row.get("protein_path"), ligand_path=row.get("ligand_path"),
            comp_id=row.get("comp_id"), n_res=_i(row.get("n_res")),
            primary_seq=row.get("primary_seq"), n_lig_heavy=_i(row.get("n_lig_heavy")),
            has_metal=True, metals=[m.strip().upper() for m in metals],
            n_metal_atoms=_i(row.get("n_metal_atoms")) or 0,
            tier=row.get("tier"), a_subtype=row.get("a_subtype") or None,
            metal_protein_contacts=_i(row.get("metal_protein_contacts")),
            min_metal_protein_dist=_f(row.get("min_metal_protein_dist")),
            n_tokens=_i(row.get("n_tokens")), resolution=_f(row.get("resolution")),
            sample_weight=_f(row.get("sample_weight")), cluster=row.get("cluster"),
            contract_path=row.get("contract_path") or None,
            protein_pdb_path=row.get("protein_pdb_path") or None,
            metadata_path=row.get("metadata_path") or None,
            requires_charge_mask=_truthy(row.get("requires_charge_mask")),
            requires_donor_mask=_truthy(row.get("requires_donor_mask")))
    if source == "pdbbind":
        return Item(
            item_id=f"pdbbind__{row['pdb']}", source=source, split=row.get(split_col, ""),
            protein_path=row.get("protein_path"), ligand_path=row.get("ligand_path"),
            comp_id=row.get("ligand_code"), n_res=_i(row.get("n_res")),
            primary_seq=row.get("primary_seq"), n_lig_heavy=_i(row.get("n_lig_heavy")),
            has_metal=_truthy(row.get("has_metal")),
            n_metal_atoms=_i(row.get("n_metal_atoms")) or 0,
            n_tokens=_i(row.get("n_tokens")), resolution=_f(row.get("resolution")),
            sample_weight=_f(row.get("sample_weight")), cluster=row.get("cluster"))
    if source == "scope":
        return Item(
            item_id=f"scope__{row['sid']}", source=source, split=row.get(split_col, ""),
            protein_path=row.get("path"), n_res=_i(row.get("n_res")),
            primary_seq=row.get("primary_seq"),
            sample_weight=_f(row.get("sample_weight")), cluster=row.get("cluster"))
    if source == "ligands":
        metals = [m for m in (row.get("metals") or "").replace(";", ",").split(",") if m.strip()]
        return Item(
            item_id=f"ligand__{row['comp_id']}", source=source, split="n/a",
            ligand_path=row.get("sdf"), comp_id=row.get("comp_id"),
            smiles=row.get("smiles"), n_lig_heavy=_i(row.get("heavy_atoms")),
            has_metal=True, metals=[m.strip().upper() for m in metals],
            n_metal_atoms=_i(row.get("n_metal_atoms")) or 0, tier=row.get("tier"))
    raise ValueError(source)


def select(cfg):
    """Apply the configured filters and return the chosen Items."""
    c = cfg["m1_preprocess"]
    data_root = cfg["paths"]["data"]
    split_col = c.get("split_col", "split")
    out = []
    for source in c.get("sources", ["finetune"]):
        for row in _rows(data_root, source):
            it = _to_item(row, source, split_col)
            if c.get("splits") and it.split not in c["splits"]:
                continue
            if c.get("tiers") and (it.tier not in c["tiers"]):
                continue
            if c.get("a_subtypes") and (it.a_subtype not in c["a_subtypes"]):
                continue
            if c.get("require_metal") and not it.has_metal:
                continue
            if c.get("fits_512", True) and not _truthy(row.get("fits_512", "1")):
                continue
            if c.get("require_ligand_complete") and not _truthy(row.get("lig_complete", "1")):
                continue
            mr = c.get("max_resolution")
            if mr is not None and it.resolution is not None and it.resolution > mr:
                continue
            out.append(it)
    out.sort(key=lambda i: i.item_id)
    lim = c.get("limit")
    return out[:lim] if lim else out


def run(cfg, run_path):
    """Write the selected Items to <run>/m1/items/ and a summary."""
    fmt = cfg["m1_preprocess"].get("format", "sdf")
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {sorted(FORMATS)}")
    items = select(cfg)
    d = os.path.join(run_path, "m1", "items")
    os.makedirs(d, exist_ok=True)
    for it in items:
        it.ligand_format = fmt
        if it.contract_path or curation_required(cfg):
            from .curation_contract import load_for_item
            if fmt != "sdf":
                raise ValueError("Curated SDF inputs require format=sdf; m1 does not convert chemistry formats")
            contract = load_for_item(it, cfg["paths"]["data"])
            it.curation_schema = contract["schema"]
            it.curation_contract = contract
            it.notes.append("Curation masks preserved; downstream feature/loss consumption not yet implemented")
        it.to_json(os.path.join(d, f"{it.item_id}.json"))
    summary = {
        "n_items": len(items), "format": fmt,
        "curation_contracts_validated": sum(i.curation_contract is not None for i in items),
        "requires_charge_mask": sum(i.requires_charge_mask for i in items),
        "requires_donor_mask": sum(i.requires_donor_mask for i in items),
        "with_metal": sum(1 for i in items if i.has_metal),
        "by_source": {s: sum(1 for i in items if i.source == s)
                      for s in {i.source for i in items}},
        "by_tier": {t: sum(1 for i in items if i.tier == t)
                    for t in {i.tier for i in items if i.tier}},
    }
    return summary


def curation_required(cfg):
    return bool(cfg["m1_preprocess"].get("require_curation_contract", False))
