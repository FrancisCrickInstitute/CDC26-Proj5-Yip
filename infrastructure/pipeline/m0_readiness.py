"""Module 0 - data readiness and cleaning.

Answers two questions the later modules must not each answer differently:

  1. WHICH rows are fit to train on            -> `select()` / `Policy`
  2. WHERE the authoritative structure lives   -> `route_structure()`

Both are deliberately one implementation. m1 selecting rows one way and the trainer
filtering another way is how a reported count stops matching the data it describes.

Design notes
------------
* Stdlib only (csv, gzip, json, os, collections). This module is also the thing you
  run first on a fresh checkout, so it must not need the model environment.
* `resolution <= 3.0` is NOT a safe filter on finetune/manifest.csv: 183 rows carry
  the sentinel -1.0, which passes. pdbbind.csv encodes the same situation as an empty
  field, which fails. `Policy.strict_resolution` (default True) requires 0 < res <= max,
  making both manifests behave the same way.
* Every drop is counted by reason. A filter chain that reports only the surviving count
  cannot be debugged.
* On mmCIF: the PDBbind entries ARE PDB entries, so the archival mmCIF already exists in
  the local divided mirror. `route_structure()` prefers it and reports `convert` only for
  entries the mirror lacks. Converting a stripped PDB file into mmCIF yields a file with
  mmCIF syntax but none of the categories that make mmCIF worth having (entity,
  chem_comp_bond, struct_conn, resolution) - see `pdb_convertibility()`.
"""
import csv, gzip, json, os
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict

MANIFESTS = {
    "pdbbind":  "processed/pretrain/pdbbind.csv",
    "scope":    "processed/pretrain/scope.csv",
    "finetune": "processed/finetune/manifest.csv",
    "ligands":  "processed/ligands/ccd_metal_ligands.csv",
}
MMCIF_MIRROR = "pdb_mmcif"          # <root>/pdb_mmcif/<middle2>/<pdbid>.cif.gz
TIERS = ("A", "B", "C", "D")

# PDB fixed-column format limits. Exceeding one of these means the PDB file is already a
# lossy rendering of its entry, so converting it to mmCIF preserves the loss.
PDB_MAX_SERIAL = 99999
PDB_MAX_CHAINS = 62                 # single alphanumeric chainID column


# ---------------------------------------------------------------- policy / cleaning

@dataclass
class Policy:
    """The clean-data definition. Record it in the run config; do not inline it."""
    split_col: str = "split"            # 'split' (Tier-A-safe) | 'split_no_exclusion'
    split: str = "train"
    max_tokens: int = 512               # paper drops, never crops, above this
    require_lig_complete: bool = True
    max_resolution: float = 3.0
    strict_resolution: bool = True      # require 0 < res; rejects the -1.0 sentinel
    allow_missing_resolution: bool = False
    tiers: tuple = TIERS
    require_metal: bool = False         # finetune rows must have a modelled metal atom
    min_metal_protein_contacts: int = 0  # >0 keeps only directly coordinated metals

    def to_json(self, path):
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)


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


def _truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "t")


def drop_reason(row, source, policy):
    """Return None if the row is clean, else the single reason it was dropped.

    Order is fixed so counts are comparable between runs.
    """
    sc = policy.split_col if policy.split_col in row else "split"
    if row.get(sc) != policy.split:
        return "split"
    if source == "finetune":
        if row.get("tier") not in policy.tiers:
            return "tier"
        if policy.require_metal and (_i(row.get("n_metal_atoms")) or 0) < 1:
            return "no_metal_atom"
        if policy.min_metal_protein_contacts > 0:
            mpc = _i(row.get("metal_protein_contacts"))
            if mpc is None or mpc < policy.min_metal_protein_contacts:
                return "not_protein_coordinated"
    n_tok = _i(row.get("n_tokens"))
    if n_tok is not None and n_tok > policy.max_tokens:
        return "over_token_budget"
    if policy.require_lig_complete and "lig_complete" in row:
        if not _truthy(row.get("lig_complete")):
            return "ligand_incomplete"
    if policy.max_resolution is not None and "resolution" in row:
        res = _f(row.get("resolution"))
        if res is None:
            if not policy.allow_missing_resolution:
                return "resolution_missing"
        else:
            if policy.strict_resolution and res <= 0:
                return "resolution_sentinel"
            if res > policy.max_resolution:
                return "resolution_too_low"
    return None


def select(rows, source, policy):
    """Apply the clean filter. Returns (kept_rows, Counter of drop reasons)."""
    kept, dropped = [], Counter()
    for row in rows:
        why = drop_reason(row, source, policy)
        if why is None:
            kept.append(row)
        else:
            dropped[why] += 1
    return kept, dropped


def cluster_counts(rows, weight_col="sample_weight", cluster_col="cluster"):
    """Rows are not independent examples. Report clusters alongside any row count."""
    clusters = {r.get(cluster_col) for r in rows if r.get(cluster_col)}
    eff = sum(_f(r.get(weight_col)) or 0.0 for r in rows)
    return {"rows": len(rows), "clusters": len(clusters),
            "effective_weighted": round(eff, 1)}


# ---------------------------------------------------------------- structure routing

def mmcif_mirror_path(pdb_id, data_root):
    """Divided-mirror path for a PDB id: 3whw -> <root>/pdb_mmcif/hw/3whw.cif.gz"""
    pid = str(pdb_id).strip().lower()
    if len(pid) != 4:
        return None
    return os.path.join(data_root, MMCIF_MIRROR, pid[1:3], pid + ".cif.gz")


def resolve_path(rel, data_root):
    """Resolve a manifest path against the roots the manifests actually use.

    The manifests do NOT share a root: `pdbbind.csv` paths resolve against the PROJECT
    root (the parent of `data/`), while finetune / scope / ligands paths resolve against
    `data/`. Assuming one root silently reports every PDBbind file as missing, so the
    order below is load-bearing. Mirrors `resolve_path` in pg/atomflow/data.py.
    """
    if not rel:
        return None
    if os.path.isabs(rel):
        return rel if os.path.exists(rel) else None
    project_root = os.path.dirname(os.path.abspath(data_root))
    for root in (data_root, project_root, os.path.join(data_root, "processed")):
        p = os.path.join(root, rel)
        if os.path.exists(p):
            return p
    return None


def route_structure(pdb_id, data_root, pdb_path=None):
    """Where should the authoritative structure for this entry come from?

    'mirror'  : archival mmCIF present - use it, do not convert anything
    'convert' : no mirror entry - the local PDB file is all there is
    'absent'  : neither
    """
    cif = mmcif_mirror_path(pdb_id, data_root)
    if cif and os.path.exists(cif):
        return {"route": "mirror", "path": cif}
    if pdb_path and os.path.exists(pdb_path):
        return {"route": "convert", "path": pdb_path}
    return {"route": "absent", "path": None}


def pdb_convertibility(path, max_lines=None):
    """Measure whether a PDB file can be converted to mmCIF without silent loss.

    Reports the fixed-column limits that make a PDB file a lossy rendering of its
    entry, plus which mmCIF-only categories a converted file could never carry.
    """
    out = {"path": path, "n_atom": 0, "n_hetatm": 0, "chains": set(),
           "max_serial": 0, "serial_overflow": False, "hybrid36_serial": False,
           "insertion_codes": False, "altlocs": set(), "elements": set(),
           "has_conect": False, "has_cryst1": False, "blank_element": 0}
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        for i, line in enumerate(fh):
            if max_lines and i > max_lines:
                break
            rec = line[:6]
            if rec == "CONECT":
                out["has_conect"] = True
                continue
            if rec == "CRYST1":
                out["has_cryst1"] = True
                continue
            if rec not in ("ATOM  ", "HETATM"):
                continue
            out["n_atom" if rec == "ATOM  " else "n_hetatm"] += 1
            ser = line[6:11].strip()
            if ser.isdigit():
                out["max_serial"] = max(out["max_serial"], int(ser))
            elif ser:
                out["hybrid36_serial"] = True
            ch = line[21:22].strip()
            if ch:
                out["chains"].add(ch)
            if line[26:27].strip():
                out["insertion_codes"] = True
            alt = line[16:17].strip()
            if alt:
                out["altlocs"].add(alt)
            el = line[76:78].strip()
            if el:
                out["elements"].add(el.upper())
            else:
                out["blank_element"] += 1
    out["n_chains"] = len(out["chains"])
    out["serial_overflow"] = out["max_serial"] >= PDB_MAX_SERIAL
    out["chain_overflow"] = out["n_chains"] > PDB_MAX_CHAINS
    out["chains"] = sorted(out["chains"])
    out["altlocs"] = sorted(out["altlocs"])
    out["elements"] = sorted(out["elements"])
    # Categories a PDB->mmCIF conversion cannot invent, only the archival entry has them.
    out["uncarried_mmcif_categories"] = [
        "_entity / _entity_poly (label_* chain and entity identity)",
        "_chem_comp_bond (ligand connectivity, incl. metal-donor bonds)",
        "_struct_conn (explicit metal coordination links)",
        "_refine.ls_d_res_high (resolution)",
        "_pdbx_struct_assembly (biological assembly)",
    ]
    out["lossless_convertible"] = not (out["serial_overflow"] or out["chain_overflow"]
                                       or out["hybrid36_serial"])
    return out


# ---------------------------------------------------------------- metal coverage

def metal_coverage(rows, table_keys, metals_col="metals"):
    """Which metals in the data have no row in METAL_TABLE (-> near-zero feature vector)."""
    seen = Counter()
    for r in rows:
        for m in (r.get(metals_col) or "").replace(";", ",").split(","):
            m = m.strip().upper()
            if m:
                seen[m] += 1
    known = {m: n for m, n in seen.items() if m in table_keys}
    missing = {m: n for m, n in seen.items() if m not in table_keys}
    return {"distinct_metals": len(seen),
            "covered": len(known),
            "missing": dict(sorted(missing.items(), key=lambda kv: -kv[1])),
            "missing_site_rows": sum(missing.values()),
            "covered_site_rows": sum(known.values())}


# ---------------------------------------------------------------- audit

def read_manifest(data_root, source):
    with open(os.path.join(data_root, MANIFESTS[source]), newline="") as fh:
        return list(csv.DictReader(fh))


def audit(data_root, policy=None, mirror_check_limit=None, pdb_sample=25,
          table_keys=None):
    """Measure readiness. Returns a plain dict, JSON-serialisable."""
    policy = policy or Policy()
    if table_keys is None:
        try:
            from .metal_features import METAL_TABLE
            table_keys = set(METAL_TABLE)
        except Exception:
            table_keys = set()
    rep = {"data_root": data_root, "policy": asdict(policy), "sources": {}}

    for source in ("pdbbind", "scope", "finetune"):
        rows = read_manifest(data_root, source)
        kept, dropped = select(rows, source, policy)
        entry = {"total_rows": len(rows), "kept": cluster_counts(kept),
                 "dropped_by_reason": dict(dropped.most_common())}
        if source == "finetune":
            entry["by_tier"] = {t: cluster_counts([r for r in kept if r.get("tier") == t])
                                for t in TIERS}
            entry["resolution_sentinel_rows"] = sum(
                1 for r in rows if (_f(r.get("resolution")) or 0) < 0)
            entry["metal_coverage"] = metal_coverage(rows, table_keys)
            # Tier A: half of it has no protein coordination at all.
            a = [r for r in rows if r.get("tier") == "A"]
            coord = sum(1 for r in a if (_i(r.get("metal_protein_contacts")) or 0) > 0)
            entry["tierA_coordination"] = {
                "sites": len(a), "with_protein_contact": coord,
                "without_protein_contact": len(a) - coord}
        rep["sources"][source] = entry

    # --- structure routing: is the archival mmCIF there, or must we convert?
    routing = {}
    for source, id_col, path_col in (("pdbbind", "pdb", "protein_path"),
                                     ("finetune", "pdb", "protein_path")):
        rows = read_manifest(data_root, source)
        if mirror_check_limit:
            rows = rows[:mirror_check_limit]
        counts, missing_ids = Counter(), []
        for r in rows:
            res = route_structure(r.get(id_col), data_root,
                                  resolve_path(r.get(path_col), data_root))
            counts[res["route"]] += 1
            if res["route"] != "mirror" and len(missing_ids) < 50:
                missing_ids.append(r.get(id_col))
        routing[source] = {"checked": len(rows), "routes": dict(counts),
                           "not_in_mirror_examples": missing_ids}
    rep["structure_routing"] = routing

    # --- can the PDBbind PDB files be converted without loss?
    rows = read_manifest(data_root, "pdbbind")
    step = max(1, len(rows) // max(1, pdb_sample))
    conv, agg = [], Counter()
    for r in rows[::step][:pdb_sample]:
        p = resolve_path(r.get("protein_path"), data_root)
        if not p:
            agg["file_missing"] += 1
            continue
        c = pdb_convertibility(p)
        conv.append({k: c[k] for k in ("path", "n_atom", "n_hetatm", "n_chains",
                                      "max_serial", "serial_overflow", "chain_overflow",
                                      "hybrid36_serial", "insertion_codes",
                                      "blank_element", "has_conect", "has_cryst1",
                                      "lossless_convertible")})
        for k in ("serial_overflow", "chain_overflow", "hybrid36_serial",
                  "insertion_codes", "has_conect", "has_cryst1",
                  "lossless_convertible"):
            agg[k] += int(bool(c[k]))
        agg["blank_element"] += c["blank_element"]
    rep["pdb_convertibility"] = {"sampled": len(conv), "aggregate": dict(agg),
                                 "entries": conv}
    return rep


# ---------------------------------------------------------------- reporting

def to_markdown(rep):
    L = ["# Data readiness report", "",
         f"Data root: `{rep['data_root']}`", "",
         "## Clean-filter policy", "",
         "```json", json.dumps(rep["policy"], indent=2), "```", "",
         "## Rows surviving the filter", "",
         "| source | total | kept rows | clusters | effective (weighted) |",
         "|---|---|---|---|---|"]
    for s, e in rep["sources"].items():
        k = e["kept"]
        L.append(f"| {s} | {e['total_rows']} | {k['rows']} | {k['clusters']} "
                 f"| {k['effective_weighted']} |")
    L += ["", "Row counts are not sample sizes: quote clusters.", "",
          "## Why rows were dropped", ""]
    for s, e in rep["sources"].items():
        L.append(f"* **{s}**: " + ", ".join(f"{k} {v}" for k, v in
                                            e["dropped_by_reason"].items()) or "none")
    ft = rep["sources"].get("finetune", {})
    if "metal_coverage" in ft:
        mc = ft["metal_coverage"]
        L += ["", "## Metal feature coverage", "",
              f"{mc['covered']} of {mc['distinct_metals']} distinct metals have a "
              f"METAL_TABLE row. Unlisted metals get a near-zero vector, i.e. they are "
              f"indistinguishable from a non-metal.", "",
              "| missing metal | site rows |", "|---|---|"]
        for m, n in list(mc["missing"].items())[:30]:
            L.append(f"| {m} | {n} |")
        ta = ft.get("tierA_coordination", {})
        L += ["", f"Tier A: {ta.get('without_protein_contact')} of {ta.get('sites')} "
                  f"sites have no metal-protein contact, so coordination metrics are "
                  f"undefined there.", ""]
    L += ["## Structure routing (mmCIF vs convert)", "",
          "| source | checked | from archival mirror | needs conversion | absent |",
          "|---|---|---|---|---|"]
    for s, e in rep["structure_routing"].items():
        r = e["routes"]
        L.append(f"| {s} | {e['checked']} | {r.get('mirror', 0)} "
                 f"| {r.get('convert', 0)} | {r.get('absent', 0)} |")
    pc = rep["pdb_convertibility"]
    L += ["", "## PDB -> mmCIF convertibility", "",
          f"Sampled {pc['sampled']} PDBbind protein files.", "",
          "```json", json.dumps(pc["aggregate"], indent=2), "```"]
    return "\n".join(L)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Audit data readiness and emit a report.")
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split-col", default="split")
    ap.add_argument("--split", default="train")
    ap.add_argument("--tiers", default="B,C,D")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--no-strict-resolution", action="store_true")
    ap.add_argument("--mirror-check-limit", type=int, default=None,
                    help="check only the first N rows (use for a minimal test job)")
    ap.add_argument("--pdb-sample", type=int, default=25)
    a = ap.parse_args(argv)
    pol = Policy(split_col=a.split_col, split=a.split,
                 tiers=tuple(t for t in a.tiers.split(",") if t),
                 max_tokens=a.max_tokens,
                 strict_resolution=not a.no_strict_resolution)
    rep = audit(a.data_root, pol, mirror_check_limit=a.mirror_check_limit,
                pdb_sample=a.pdb_sample)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "readiness.json"), "w") as fh:
        json.dump(rep, fh, indent=2)
    with open(os.path.join(a.out_dir, "readiness.md"), "w") as fh:
        fh.write(to_markdown(rep))
    print("READINESS_COMPLETE", a.out_dir)
    return rep


if __name__ == "__main__":
    main()
