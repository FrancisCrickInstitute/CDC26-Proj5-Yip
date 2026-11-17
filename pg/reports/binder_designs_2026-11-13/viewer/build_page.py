#!/usr/bin/env python3
"""Rebuild binders.html: inject the 8 generated structures + their metrics into the template.

Run it from anywhere; paths resolve relative to this file:

    python3 build_page.py

Reads  ../metrics.json and ../pdb/<key>.pdb
Writes ./binders.html  (the page published at
       https://claude.ai/artifact/3cXyhr3UUYAuep2GZdWYHJ)

The template carries all the markup, CSS and JS; this only embeds the data, so editing the
page means editing page_template.html and re-running this.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORT = HERE.parent
TPL = HERE / "page_template.html"
OUT = HERE / "binders.html"


def main() -> int:
    metrics = json.loads((REPORT / "metrics.json").read_text())
    data = {}
    for r in metrics:
        key = f"{r['model']}__{r['site']}__s{r['sample']}"
        pdb_path = REPORT / "pdb" / f"{key}.pdb"
        if not pdb_path.exists():
            raise SystemExit(f"missing structure {pdb_path}")
        m = r["metals"][0] if r.get("metals") else {}
        data[key] = {
            "pdb": pdb_path.read_text(),
            "model": r["model"], "site": r["site"], "sample": r["sample"],
            "comp_id": r.get("comp_id"), "subtype": r.get("a_subtype"),
            "pocket": r.get("pocket_residues_within_6A"),
            "clashes": r.get("severe_intermolecular_clashes"),
            "violation": round(float(r.get("sampler_violation", 0)), 1),
            "ligRMSD": round(float(r.get("ligand_heavy_rmsd_A") or 0), 3),
            "coreRMSD": round(float(r.get("organometallic_core_rmsd_A") or 0), 4),
            "seconds": r.get("seconds"),
            "element": m.get("element"),
            "donors": m.get("protein_donors_within_2p65A"),
            "cb_anchors": m.get("protein_cb_anchors_within_4p5A"),
            "mc_count": m.get("organometallic_mc_count"),
            "mean_mc": round(float(m.get("mean_mc_bond_A") or 0), 3),
            "polyhedron": m.get("matched_polyhedron"),
        }

    html = TPL.read_text().replace("/*__DATA__*/", json.dumps(data))
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html) / 1024:.0f} KB, {len(data)} structures)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
