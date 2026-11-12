#!/usr/bin/env python
"""Build a training index: a JSON list of {name, protein, ligand}.

Two sources, because they are stored differently:

  --pdbbind   data/pdbbind/P-L/<era>/<id>/  with <id>_protein.pdb and <id>_ligand.sdf.
              Already the exact pair process_data(mode='train') wants, so no conversion.
  --sites     data/processed/finetune/sites/<tier>/<id>_<lig>/ with protein.cif.gz and
              ligand.sdf. The protein needs converting to PDB first -- AtomFlow's protein
              reader takes a PDB string and has no mmCIF branch.

Entries are kept only if every file referenced actually exists, so a missing file surfaces
here rather than as an opaque failure a hundred steps into a run.
"""
import argparse, gzip, json, os, re, sys

METALS = {"ZN", "MG", "CA", "FE", "MN", "CU", "NI", "CO", "MO", "W", "V", "CD", "HG",
          "PB", "PT", "PD", "RU", "RH", "AG", "AU", "SN", "CR", "NA", "K", "SR", "BA", "LI"}


def sdf_elements(path):
    """Element symbols from an SDF atom block, without RDKit (cheap enough to run on 19k)."""
    out = set()
    try:
        with open(path) as fh:
            lines = fh.read().splitlines()
        if len(lines) < 4:
            return out
        counts = lines[3]
        n_atoms = int(counts[0:3])
        for ln in lines[4:4 + n_atoms]:
            tok = ln.split()
            if len(tok) >= 4:
                out.add(tok[3].strip().upper())
    except Exception:
        return out
    return out


def from_pdbbind(root, metal_only=False, limit=0):
    items = []
    for era in sorted(os.listdir(root)):
        era_dir = os.path.join(root, era)
        if not os.path.isdir(era_dir):
            continue
        for pid in sorted(os.listdir(era_dir)):
            d = os.path.join(era_dir, pid)
            prot = os.path.join(d, f"{pid}_protein.pdb")
            lig = os.path.join(d, f"{pid}_ligand.sdf")
            if not (os.path.exists(prot) and os.path.exists(lig)):
                continue
            els = sdf_elements(lig)
            if metal_only and not (els & METALS):
                continue
            items.append({"name": pid, "protein": prot, "ligand": lig,
                          "elements": sorted(els),
                          "has_metal": bool(els & METALS), "source": "pdbbind"})
            if limit and len(items) >= limit:
                return items
    return items


def convert_cif_to_pdb(cif_gz, out_pdb):
    """protein.cif.gz -> PDB, via gemmi. Written once and cached."""
    import gemmi
    if os.path.exists(out_pdb):
        return out_pdb
    with gzip.open(cif_gz, "rt") as fh:
        doc = gemmi.cif.read_string(fh.read())
    st = gemmi.make_structure_from_block(doc.sole_block())
    st.setup_entities()
    os.makedirs(os.path.dirname(out_pdb), exist_ok=True)
    st.write_pdb(out_pdb)
    return out_pdb


def from_sites(root, tiers, cache_dir, limit=0):
    items = []
    for tier in tiers:
        tdir = os.path.join(root, tier)
        if not os.path.isdir(tdir):
            continue
        for sid in sorted(os.listdir(tdir)):
            d = os.path.join(tdir, sid)
            cif = os.path.join(d, "protein.cif.gz")
            lig = os.path.join(d, "ligand.sdf")
            if not (os.path.exists(cif) and os.path.exists(lig)):
                continue
            prot = convert_cif_to_pdb(cif, os.path.join(cache_dir, tier, f"{sid}.pdb"))
            els = sdf_elements(lig)
            items.append({"name": f"{tier}_{sid}", "protein": prot, "ligand": lig,
                          "elements": sorted(els), "has_metal": bool(els & METALS),
                          "tier": tier, "source": "finetune_sites"})
            if limit and len(items) >= limit:
                return items
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdbbind", default=None)
    ap.add_argument("--sites", default=None)
    ap.add_argument("--tiers", default="B,C,D")
    ap.add_argument("--cache-dir", default=None, help="where converted protein PDBs go")
    ap.add_argument("--metal-only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    items = []
    if a.pdbbind:
        items += from_pdbbind(a.pdbbind, a.metal_only, a.limit)
    if a.sites:
        if not a.cache_dir:
            raise SystemExit("--sites needs --cache-dir for the converted protein PDBs")
        items += from_sites(a.sites, a.tiers.split(","), a.cache_dir, a.limit)
    with open(a.out, "w") as fh:
        json.dump(items, fh, indent=1)
    n_metal = sum(1 for i in items if i["has_metal"])
    print(f"{len(items)} items -> {a.out}  ({n_metal} with a metal)")
    for i in items[:5]:
        print(f"  {i['name']:>18}  {','.join(i['elements'])[:60]}")


if __name__ == "__main__":
    sys.exit(main())

