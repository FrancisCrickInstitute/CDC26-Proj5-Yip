"""Collect every number the preprint's figures need into one JSON.

Read-only. Walks the run and report trees, pulls the validation curves, the diagnosis
sweeps and every generation metrics.json, and writes paper_data.json.
"""
import csv, glob, json, os, sys

PG = "/nemo/project/proj-datachallenge/2026/proj5-yip/pg"
out = {}


def val_rows(run):
    """Validation points across all lightning_logs versions, in version order."""
    runs = []
    for d in sorted(glob.glob(os.path.join(PG, "runs", run, "lightning_logs", "version_*"))):
        f = os.path.join(d, "metrics.csv")
        if not os.path.exists(f):
            continue
        pts = []
        for r in csv.DictReader(open(f)):
            if not r.get("val/loss"):
                continue
            rec = {"step": int(r["step"])}
            for k, v in r.items():
                if k.startswith("val/") and v not in (None, ""):
                    rec[k[4:]] = float(v)
            pts.append(rec)
        if pts:
            runs.append({"version": os.path.basename(d), "points": pts})
    return runs


for run in ["stage1_tmqm", "stage2", "stage2_fix", "stage2_attrib"]:
    out.setdefault("val", {})[run] = val_rows(run)

# diagnosis sweeps, kept raw
for name, path in [("t_sweep", "reports/diagnosis_2026-11-13/t_sweep/per_t.csv"),
                   ("onset", "reports/diagnosis_2026-11-13/onset/onset.csv")]:
    f = os.path.join(PG, path)
    if os.path.exists(f):
        out.setdefault("diagnosis", {})[name] = list(csv.DictReader(open(f)))

# every generated-structure metrics file anywhere in runs/ or reports/
KEEP = ["model", "site", "sample", "severe_intermolecular_clashes", "sampler_violation",
        "pocket_residues_within_6A", "ligand_heavy_rmsd_A", "organometallic_core_rmsd_A",
        "seconds", "comp_id", "a_subtype", "length", "coord_guidance_scale", "coord_hints",
        "preserve_core", "valid"]
gen = []
for f in sorted(glob.glob(os.path.join(PG, "runs", "**", "metrics*.json"), recursive=True) +
                glob.glob(os.path.join(PG, "reports", "**", "metrics*.json"), recursive=True)):
    try:
        recs = json.load(open(f))
    except Exception as e:
        print("SKIP %s (%s)" % (f, e), file=sys.stderr)
        continue
    if not isinstance(recs, list):
        continue
    for r in recs:
        if not isinstance(r, dict) or "site" not in r:
            continue
        rec = {k: r.get(k) for k in KEEP}
        rec["source"] = os.path.relpath(f, PG)
        m = (r.get("metals") or [{}])[0]
        for k in ["element", "protein_donors_within_2p65A", "protein_cb_anchors_within_4p5A",
                  "mean_mc_bond_A", "matched_polyhedron", "organometallic_mc_count",
                  "intra_ligand_coord_count"]:
            rec[k] = m.get(k)
        gen.append(rec)
out["generation"] = gen

dest = os.path.join(PG, "paper", "paper_data.json")
os.makedirs(os.path.dirname(dest), exist_ok=True)
json.dump(out, open(dest, "w"), indent=1)
print("wrote", dest)
print("val runs:", {k: sum(len(v["points"]) for v in vv) for k, vv in out["val"].items()})
print("diagnosis:", {k: len(v) for k, v in out.get("diagnosis", {}).items()})
print("generation records:", len(gen))
print("distinct models:", sorted({str(r["model"]) for r in gen}))
