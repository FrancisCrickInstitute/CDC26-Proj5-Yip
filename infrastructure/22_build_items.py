#!/usr/bin/env python
"""Build a training index from the CURATED MANIFESTS -- never by walking the tree.

The previous version of this script walked data/pdbbind/P-L/<era>/<id>/ and filtered only
on which element symbols appeared in the ligand SDF. It never read a split column, so it
could silently emit test, val or excluded_similar_to_A items into a training index. That is
the bug this file exists to make impossible: every item now originates from a manifest row
and carries the split value it was admitted under.

  $DATA/processed/pretrain/pdbbind.csv   -> one row per PDBbind complex
  $DATA/processed/finetune/manifest.csv  -> one row per metal site (tiers A-D)

SPLIT COLUMN -- A ONE-WAY DOOR
------------------------------
Both manifests carry two split columns and they are not interchangeable:

  split                 holds out every item sharing an MMseqs2 sequence cluster with a
                        Tier A site, as `excluded_similar_to_A`. Measured here: 3,016 of
                        19,037 PDBbind rows (15.8%), 1,199 of 16,499 finetune rows (7.3%)
                        and 161 of 14,383 SCOPe rows (1.1%).
  split_no_exclusion    keeps those items in train. Reproduces the paper's protocol, and
                        lets the base model see Tier A homologues.

Stage-1 weights trained under `split_no_exclusion` cannot be cleaned by switching to
`split` later -- the contamination is already in the parameters. So the choice is made once,
at the first index built, and it is recorded in the index itself and must be echoed into the
run config. `split` is the default because an honest Tier A probe needs it from stage 1.

PATH ROOTS
----------
The two manifests use different roots for their relative paths, measured not assumed:
  pdbbind.csv   protein_path = data/pdbbind/...            -> relative to the PROJECT root
  manifest.csv  protein_path = processed/finetune/sites/... -> relative to $DATA
Both are resolved by trying the project root first and then the data root; which one matched
is recorded per source in the provenance block.

OUTPUT
------
A JSON object, not a bare list:

  {"schema": "atomflow-item-index/1", "provenance": {...}, "items": [...]}

so that a future reader can tell what an index contains without re-deriving it. Readers that
want the items should use load_index(), which also accepts the old bare-list format.

AUDIT MODE
----------
  python 22_build_items.py --audit old_index.json
resolves every name in an existing index back to its manifest row and reports the split of
each. This is how an index built before this script existed gets checked.
"""
import argparse, csv, datetime, gzip, hashlib, json, os, subprocess, sys

SPLIT_VALUES = ("train", "val", "test", "excluded_similar_to_A")
SOURCE_TAG = {"pdbbind": "pdbbind", "sites": "finetune_sites"}
SPLIT_COLUMNS = ("split", "split_no_exclusion")
DEFAULT_DATA_ROOT = "/nemo/project/proj-datachallenge/2026/proj5-yip/data"

ONE_WAY_DOOR_NOTE = (
    "split_column is a one-way door: `split_no_exclusion` keeps items sharing a sequence "
    "cluster with a Tier A site in training (reproduces the paper, contaminates any later "
    "Tier A probe); `split` holds them out. Switching to `split` after a stage-1 run does "
    "not undo contamination already in the weights. Whatever this index says must be "
    "echoed into the run config of every model trained from it."
)

# Element symbols treated as metals when scanning an SDF. Kept only for --element-scan,
# which is a diagnostic: the authoritative metal flags are the manifest columns has_metal /
# n_metal_atoms, because they were computed from the CCD component, not from the file.
METALS = {"ZN", "MG", "CA", "FE", "MN", "CU", "NI", "CO", "MO", "W", "V", "CD", "HG",
          "PB", "PT", "PD", "RU", "RH", "AG", "AU", "SN", "CR", "NA", "K", "SR", "BA", "LI"}


# --------------------------------------------------------------------------- helpers
def load_index(path):
    """Items from an index file, accepting both the new envelope and the old bare list."""
    obj = json.load(open(path))
    if isinstance(obj, list):
        return obj, None
    return obj["items"], obj.get("provenance")


def _num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _bool(v):
    return str(v).strip().lower() in ("true", "1", "yes")


def read_manifest(path):
    with open(path, newline="") as fh:
        rdr = csv.DictReader(fh)
        rows = list(rdr)
    return rows, (rdr.fieldnames or [])


def file_fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    st = os.stat(path)
    return {"path": path, "sha256": h.hexdigest(), "bytes": st.st_size,
            "mtime_utc": datetime.datetime.utcfromtimestamp(st.st_mtime)
                                 .strftime("%Y-%m-%dT%H:%M:%SZ")}


def make_resolver(proj_root, data_root):
    """Resolve a manifest-relative path, trying both roots. Records which root matched."""
    matched = {}

    def resolve(p):
        for root in (proj_root, data_root):
            cand = p if os.path.isabs(p) else os.path.join(root, p)
            if os.path.exists(cand):
                matched[root] = matched.get(root, 0) + 1
                return cand, True
        return (p if os.path.isabs(p) else os.path.join(proj_root, p)), False

    return resolve, matched


def sdf_elements(path):
    """Element symbols from an SDF atom block, without RDKit. Diagnostic only."""
    out = set()
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
        if len(lines) < 4:
            return out
        n_atoms = int(lines[3][0:3])
        for ln in lines[4:4 + n_atoms]:
            tok = ln.split()
            if len(tok) >= 4:
                out.add(tok[3].strip().upper())
    except Exception:
        return out
    return out


def convert_cif_to_pdb(cif_gz, out_pdb):
    """protein.cif.gz -> PDB, via gemmi. AtomFlow's protein reader has no mmCIF branch.

    Returns (path, shortened); `shortened` is True if chain names had to be renamed. mmCIF
    allows chain names of any length and the curated site files do use them -- the first
    failure measured was a chain literally named `SSS` -- while PDB allows one character.
    gemmi raises rather than truncating, so the rename is explicit and recorded per item.
    After it, chain IDs no longer agree with the manifest's receptor_chains / primary_chain
    columns. Nothing downstream joins on chain ID (the ligand arrives as a separate SDF),
    but a reader comparing the two would otherwise be silently misled.
    """
    import gemmi
    marker = out_pdb + ".shortened"
    if os.path.exists(out_pdb):
        return out_pdb, os.path.exists(marker)
    with gzip.open(cif_gz, "rt") as fh:
        doc = gemmi.cif.read_string(fh.read())
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    os.makedirs(os.path.dirname(out_pdb), exist_ok=True)
    tmp = out_pdb + ".part"
    shortened = False
    try:
        st.write_pdb(tmp)
    except RuntimeError as exc:
        if "chain name too long" not in str(exc):
            raise
        st.shorten_chain_names()
        st.write_pdb(tmp)
        shortened = True
    os.replace(tmp, out_pdb)
    if shortened:
        with open(marker, "w") as fh:
            fh.write("chain names shortened for PDB output\n")
    return out_pdb, shortened


class Rejects:
    """Counts kept and rejected rows per reason, so the index can say what it excluded."""

    def __init__(self):
        self.counts = {}
        self.examples = {}

    def add(self, reason, name):
        self.counts[reason] = self.counts.get(reason, 0) + 1
        self.examples.setdefault(reason, [])
        if len(self.examples[reason]) < 5:
            self.examples[reason].append(name)


# --------------------------------------------------------------------------- sources
def from_pdbbind(rows, a, resolve, rej):
    items = []
    for r in rows:
        name = r["pdb"]
        sv = r[a.split_column]
        if a.names is not None:
            if name not in a.names:
                rej.add("not_in_names_from", name)
                continue
        elif sv != a.split and not a.allow_other_splits:
            rej.add(f"split_is_{sv}", name)
            continue
        n_tok = _num(r.get("n_tokens"))
        if a.metal_only and not _bool(r.get("has_metal")):
            rej.add("no_metal", name)
            continue
        if a.min_resolution and (_num(r.get("resolution"), 99.0) or 99.0) > a.min_resolution:
            rej.add("resolution_worse_than_cutoff", name)
            continue
        if a.oversize == "drop" and n_tok is not None and n_tok > a.max_tokens:
            rej.add("oversize", name)
            continue
        prot, ok_p = resolve(r["protein_path"])
        lig, ok_l = resolve(r["ligand_path"])
        pocket, _ = resolve(r["pocket_path"]) if r.get("pocket_path") else (None, False)
        if not (ok_p and ok_l):
            rej.add("missing_file", name)
            continue
        it = {
            "name": name, "protein": prot, "ligand": lig, "source": "pdbbind",
            "pdb": r["pdb"], "tier": None,
            "split": sv, "split_column": a.split_column,
            "cluster": r["cluster"], "cluster_size": int(_num(r["cluster_size"], 1)),
            "sample_weight": _num(r["sample_weight"]),
            "resolution": _num(r.get("resolution")),
            "n_res": _num(r.get("n_res")), "n_lig_heavy": _num(r.get("n_lig_heavy")),
            "n_tokens": n_tok, "fits_512": _bool(r.get("fits_512")),
            "has_metal": _bool(r.get("has_metal")),
            "n_metal_atoms": int(_num(r.get("n_metal_atoms"), 0)),
            "pocket": pocket,
        }
        if a.element_scan:
            els = sdf_elements(lig)
            it["elements"] = sorted(els)
            it["sdf_has_metal"] = bool(els & METALS)
        items.append(it)
        if a.limit and len(items) >= a.limit:
            rej.add("limit_reached", name)
            break
    return items


def from_sites(rows, a, resolve, rej):
    tiers = [t.strip() for t in a.tiers.split(",") if t.strip()]
    items = []
    for r in rows:
        name = f"{r['tier']}_{r['site_id']}"
        sv = r[a.split_column]
        if a.names is not None:
            if name not in a.names:
                rej.add("not_in_names_from", name)
                continue
        elif sv != a.split and not a.allow_other_splits:
            rej.add(f"split_is_{sv}", name)
            continue
        if r["tier"] not in tiers:
            rej.add("tier_not_requested", name)
            continue
        n_tok = _num(r.get("n_tokens"))
        if a.metal_only and int(_num(r.get("n_metal_atoms"), 0)) < 1:
            rej.add("no_metal", name)
            continue
        if a.require_complete_ligand and not _bool(r.get("lig_complete")):
            rej.add("incomplete_ligand", name)
            continue
        if a.min_metal_contacts and int(_num(r.get("metal_protein_contacts"), 0)) < a.min_metal_contacts:
            rej.add("too_few_metal_protein_contacts", name)
            continue
        if a.min_resolution and (_num(r.get("resolution"), 99.0) or 99.0) > a.min_resolution:
            rej.add("resolution_worse_than_cutoff", name)
            continue
        if a.oversize == "drop" and n_tok is not None and n_tok > a.max_tokens:
            rej.add("oversize", name)
            continue
        cif, ok_c = resolve(r["protein_path"])
        lig, ok_l = resolve(r["ligand_path"])
        if not (ok_c and ok_l):
            rej.add("missing_file", name)
            continue
        try:
            prot, shortened = convert_cif_to_pdb(
                cif, os.path.join(a.cache_dir, r["tier"], f"{r['site_id']}.pdb"))
        except Exception as exc:
            # One unconvertible entry must not abort a 7,000-item build; it is counted and
            # named instead, so the loss is visible in the provenance rather than fatal.
            rej.add("cif_to_pdb_failed:" + type(exc).__name__, name + " (" + str(exc) + ")")
            continue
        it = {
            "name": name, "protein": prot, "ligand": lig, "source": "finetune_sites",
            "site_id": r["site_id"], "pdb": r["pdb"], "comp_id": r.get("comp_id"),
            "tier": r["tier"], "a_subtype": r.get("a_subtype") or None,
            # Measured from the manifest: multiple metals are comma-separated (416 rows
            # of 16,499, e.g. "CA,MN"); no row uses ';'. Splitting on ';' would have
            # yielded the single bogus symbol "CA,MN" for every one of them.
            "metals": [m.strip() for m in (r.get("metals") or "").split(",") if m.strip()],
            "split": sv, "split_column": a.split_column,
            "cluster": r["cluster"], "cluster_size": int(_num(r["cluster_size"], 1)),
            "sample_weight": _num(r["sample_weight"]),
            "resolution": _num(r.get("resolution")),
            "n_res": _num(r.get("n_res")), "n_lig_heavy": _num(r.get("n_lig_heavy")),
            "n_tokens": n_tok, "fits_512": _bool(r.get("fits_512")),
            "lig_complete": _bool(r.get("lig_complete")),
            "has_metal": int(_num(r.get("n_metal_atoms"), 0)) > 0,
            "n_metal_atoms": int(_num(r.get("n_metal_atoms"), 0)),
            "metal_protein_contacts": int(_num(r.get("metal_protein_contacts"), 0)),
            "min_metal_protein_dist": _num(r.get("min_metal_protein_dist")),
            "protein_cif": cif,
            "chain_names_shortened": bool(shortened),
        }
        if a.element_scan:
            els = sdf_elements(lig)
            it["elements"] = sorted(els)
            it["sdf_has_metal"] = bool(els & METALS)
        items.append(it)
        if a.limit and len(items) >= a.limit:
            rej.add("limit_reached", name)
            break
    return items


# --------------------------------------------------------------------------- audit
def audit(path, pb_rows, ft_rows, split_column):
    """Resolve the names in an existing index back to manifest rows and report splits."""
    items, prov = load_index(path)
    pb = {r["pdb"]: r for r in pb_rows}
    ft = {f"{r['tier']}_{r['site_id']}": r for r in ft_rows}
    by_split, unknown = {}, []
    for it in items:
        r = ft.get(it["name"]) or pb.get(it["name"]) or pb.get(it.get("pdb", ""))
        if r is None:
            unknown.append(it["name"])
            continue
        sv = r[split_column]
        by_split.setdefault(sv, []).append(it["name"])
    print(f"audit {path}: {len(items)} items, split column `{split_column}`")
    print(f"  declared provenance: {'present' if prov else 'ABSENT (pre-provenance index)'}")
    for sv in sorted(by_split):
        names = sorted(by_split[sv])
        print(f"  {sv:>24}: {len(names):>6}   {', '.join(names[:12])}"
              f"{' ...' if len(names) > 12 else ''}")
    if unknown:
        print(f"  {'NOT IN ANY MANIFEST':>24}: {len(unknown):>6}   {', '.join(sorted(unknown)[:12])}")
    bad = sum(len(v) for k, v in by_split.items() if k != "train") + len(unknown)
    print(f"  -> {bad} item(s) are not `train` under this column")
    return 0 if bad == 0 else 3


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(
        description="Build a split-aware AtomFlow training index from the curated manifests.")
    ap.add_argument("--split", choices=SPLIT_VALUES,
                    help="REQUIRED unless --audit: which split to emit")
    ap.add_argument("--split-column", choices=SPLIT_COLUMNS, default="split",
                    help="ONE-WAY DOOR. `split` holds out Tier A homologues; "
                         "`split_no_exclusion` keeps them (the paper's protocol)")
    ap.add_argument("--allow-other-splits", action="store_true",
                    help="admit rows from splits other than --split (tagged, and the index "
                         "is marked split_purity=false). Off by default; without it a "
                         "foreign split is a hard error")
    ap.add_argument("--source", default="pdbbind,sites",
                    help="comma list of: pdbbind, sites")
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--proj-root", default=None, help="defaults to dirname(--data-root)")
    ap.add_argument("--tiers", default="B,C,D", help="finetune tiers to admit")
    ap.add_argument("--cache-dir", default=None, help="where converted protein PDBs go")
    ap.add_argument("--metal-only", action="store_true",
                    help="pdbbind: has_metal; sites: n_metal_atoms >= 1 (manifest columns, "
                         "not an SDF element scan)")
    ap.add_argument("--element-scan", action="store_true",
                    help="also record SDF element symbols per item (diagnostic, slow)")
    ap.add_argument("--require-complete-ligand", action="store_true",
                    help="sites: require lig_complete (all CCD heavy atoms modelled)")
    ap.add_argument("--min-metal-contacts", type=int, default=0,
                    help="sites: require at least N metal-protein contacts within 3.0 A")
    ap.add_argument("--min-resolution", type=float, default=None,
                    help="keep only entries with resolution <= this (A)")
    ap.add_argument("--oversize", choices=("keep", "drop"), default="keep",
                    help="what to do with items above --max-tokens. `keep` is the historical "
                         "behaviour and the default so nothing changes silently; `drop` is "
                         "the recommendation in docs/token_budget.md")
    ap.add_argument("--max-tokens", type=int, default=512,
                    help="token budget = protein residues + ligand heavy atoms")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=None, help="REQUIRED unless --audit")
    ap.add_argument("--names-from", default=None,
                    help="select manifest rows by name (a text file of names, or an existing "
                         "index JSON) INSTEAD of by split. The split filter is bypassed, so "
                         "foreign-split rows do enter and the post-build audit refuses them "
                         "by name -- this is how a legacy index is rebuilt with provenance")
    ap.add_argument("--audit", default=None,
                    help="audit an existing index file against the manifests and exit")
    a = ap.parse_args()

    a.proj_root = a.proj_root or os.path.dirname(a.data_root.rstrip("/"))
    pb_path = os.path.join(a.data_root, "processed/pretrain/pdbbind.csv")
    ft_path = os.path.join(a.data_root, "processed/finetune/manifest.csv")

    sources = [s.strip() for s in a.source.split(",") if s.strip()]
    bad_src = [s for s in sources if s not in ("pdbbind", "sites")]
    if bad_src:
        raise SystemExit(f"unknown --source value(s): {bad_src}")

    need_pb = a.audit or "pdbbind" in sources
    need_ft = a.audit or "sites" in sources
    pb_rows, pb_cols = read_manifest(pb_path) if need_pb else ([], [])
    ft_rows, ft_cols = read_manifest(ft_path) if need_ft else ([], [])

    # Read the headers rather than trusting a written-down column list.
    for nm, cols, required in (("pdbbind.csv", pb_cols, ("pdb", "split", "split_no_exclusion",
                                                         "cluster", "cluster_size", "sample_weight",
                                                         "n_tokens", "protein_path", "ligand_path")),
                               ("manifest.csv", ft_cols, ("site_id", "tier", "split",
                                                          "split_no_exclusion", "cluster",
                                                          "cluster_size", "sample_weight",
                                                          "n_tokens", "protein_path", "ligand_path"))):
        if cols:
            missing = [c for c in required if c not in cols]
            if missing:
                raise SystemExit(f"{nm} is missing expected column(s) {missing}; "
                                 f"header is {cols}")

    if a.audit:
        return audit(a.audit, pb_rows, ft_rows, a.split_column)

    if not a.split:
        raise SystemExit("--split is REQUIRED (train/val/test). Refusing to guess: an index "
                         "with no declared split is how test data ends up in training.")
    if not a.out:
        raise SystemExit("--out is required")
    if "sites" in sources and not a.cache_dir:
        raise SystemExit("--source sites needs --cache-dir for the converted protein PDBs")

    a.names = None
    if a.names_from:
        if a.names_from.endswith(".json"):
            its, _ = load_index(a.names_from)
            a.names = {i["name"] for i in its}
        else:
            a.names = {ln.strip() for ln in open(a.names_from) if ln.strip()}
        if not a.names:
            raise SystemExit(f"--names-from {a.names_from} yielded no names")
        sys.stderr.write(f"--names-from: selecting {len(a.names)} name(s); the split filter "
                         f"is bypassed and the post-build audit decides\n")

    resolve, matched_roots = make_resolver(a.proj_root, a.data_root)
    rej = Rejects()
    items = []
    if "pdbbind" in sources:
        items += from_pdbbind(pb_rows, a, resolve, rej)
    if "sites" in sources:
        items += from_sites(ft_rows, a, resolve, rej)

    # --- the loud refusal -------------------------------------------------------
    if a.names is not None:
        unresolved = sorted(a.names - {i["name"] for i in items})
        if unresolved:
            sys.stderr.write(f"{len(unresolved)} requested name(s) matched no manifest row "
                             f"or were filtered out: {', '.join(unresolved[:20])}\n")
    offenders = [i["name"] for i in items if i["split"] != a.split]
    if offenders and not a.allow_other_splits:
        sys.stderr.write(
            f"REFUSING TO WRITE {a.out}: {len(offenders)} item(s) are not in split "
            f"`{a.split}` under column `{a.split_column}`:\n")
        for n in offenders[:50]:
            bad = next(i for i in items if i["name"] == n)
            sys.stderr.write(f"  {n}  split={bad['split']}  source={bad['source']}\n")
        if len(offenders) > 50:
            sys.stderr.write(f"  ... and {len(offenders) - 50} more\n")
        sys.stderr.write("Pass --allow-other-splits only if a mixed index is what you want.\n")
        return 2

    clusters = {}
    for i in items:
        clusters.setdefault(i["cluster"], 0)
        clusters[i["cluster"]] += 1
    wsum = sum(i["sample_weight"] or 0.0 for i in items)
    wsq = sum((i["sample_weight"] or 0.0) ** 2 for i in items)
    n_eff_kish = (wsum ** 2 / wsq) if wsq > 0 else 0.0

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None

    prov = {
        "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "builder": os.path.basename(os.path.abspath(__file__)),
        "builder_git_commit": commit,
        "argv": sys.argv[1:],
        "split": a.split,
        "split_column": a.split_column,
        "split_column_note": ONE_WAY_DOOR_NOTE,
        "split_purity": not bool(offenders),
        "allow_other_splits": bool(a.allow_other_splits),
        "selected_by": (("explicit name list from " + a.names_from) if a.names_from
                        else "split filter"),
        "sources": sources,
        "manifests": [file_fingerprint(p) for p in
                      ([pb_path] if "pdbbind" in sources else []) +
                      ([ft_path] if "sites" in sources else [])],
        "manifest_rows_read": {"pdbbind": len(pb_rows), "finetune": len(ft_rows)},
        "path_roots_matched": matched_roots,
        "filters": {
            "tiers": [t.strip() for t in a.tiers.split(",") if t.strip()] if "sites" in sources else None,
            "metal_only": bool(a.metal_only),
            "metal_source": ("manifest has_metal / n_metal_atoms, NOT an SDF element scan"
                             if a.metal_only else None),
            "require_complete_ligand": bool(a.require_complete_ligand),
            "min_metal_contacts": a.min_metal_contacts,
            "min_resolution": a.min_resolution,
            "oversize": a.oversize,
            "max_tokens": a.max_tokens,
            "token_definition": "protein residues + ligand heavy atoms (manifest n_tokens)",
            "limit": a.limit,
            "element_scan": bool(a.element_scan),
            "require_files_exist": True,
        },
        "counts": {
            "kept": len(items),
            "kept_by_source": {s: sum(1 for i in items if i["source"] == SOURCE_TAG[s])
                               for s in sources},
            "kept_by_tier": {t: sum(1 for i in items if i.get("tier") == t)
                             for t in sorted({i.get("tier") for i in items if i.get("tier")})},
            "kept_with_metal": sum(1 for i in items if i.get("has_metal")),
            "kept_with_chain_names_shortened": sum(
                1 for i in items if i.get("chain_names_shortened")),
            "rejected_by_reason": dict(sorted(rej.counts.items())),
            "rejected_examples": rej.examples,
        },
        "redundancy": {
            "n_items": len(items),
            "n_clusters": len(clusters),
            "largest_cluster": max(clusters.values()) if clusters else 0,
            "sample_weight_sum": round(wsum, 4),
            "effective_sample_size_kish": round(n_eff_kish, 1),
            "note": ("sample_weight = 1 / cluster_size from the manifest. n_clusters is the "
                     "number of independent sequence families; the Kish effective sample "
                     "size is what weighted sampling buys you in practice."),
        },
        "oversize_bias_note": (
            "The token cap removes data non-randomly: large metalloprotein assemblies go "
            "first. See infrastructure/docs/token_budget.md for the measured kept-vs-dropped "
            "percentiles per source and tier."),
        "environment": {"python": sys.version.split()[0], "cwd": os.getcwd(),
                        "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
    }

    out = {"schema": "atomflow-item-index/1", "provenance": prov, "items": items}
    tmp = a.out + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(tmp, "w") as fh:
        json.dump(out, fh, indent=1)
    os.replace(tmp, a.out)

    print(f"{len(items)} items -> {a.out}")
    print(f"  split={a.split} column={a.split_column} purity={prov['split_purity']}")
    print(f"  clusters={len(clusters)}  largest={prov['redundancy']['largest_cluster']}  "
          f"kish_ess={prov['redundancy']['effective_sample_size_kish']}")
    print(f"  with metal: {prov['counts']['kept_with_metal']}")
    print(f"  rejected: {prov['counts']['rejected_by_reason']}")
    if a.oversize == "keep":
        over = [i for i in items if (i.get("n_tokens") or 0) > a.max_tokens]
        if over:
            print(f"  NOTE: --oversize keep retained {len(over)} item(s) above "
                  f"{a.max_tokens} tokens (max {max(i['n_tokens'] for i in over):.0f}). "
                  f"Nothing downstream crops them; see docs/token_budget.md.")
    for i in items[:5]:
        print(f"    {i['name']:>18}  tokens={i.get('n_tokens')}  w={i.get('sample_weight')}  "
              f"cluster={i.get('cluster')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

