"""Module 4 - Testing.

Reads a generated design and emits a structured, machine-readable Critique: a list of
named checks each with pass/warn/fail, the measured value and the expected range. The
aggregate across a sweep is built from these files, so the checks must stay stable.

Geometry reference values:
  consecutive CA-CA        3.80 A  (trans peptide)
  metal-donor coordination 1.9-2.3 A, which is SHORTER than the 2.52-2.55 A that
                           AtomFlow's uniform 1.5 A ligand vdW radius permits - so a
                           metal site can look "clash-free" and still be wrong.
"""
import math, os
import numpy as np
from .contracts import Critique

METALS = {"LI","NA","K","RB","CS","MG","CA","SR","BA","MN","FE","CO","NI","CU","ZN",
          "MO","W","V","CR","CD","HG","PB","PT","PD","RU","RH","IR","AG","AU","SN"}
DONORS = {"N", "O", "S", "SE"}


def parse_pdb(path):
    """Minimal fixed-column PDB reader. Returns (protein, ligand) record lists."""
    prot, lig = [], []
    with open(path) as fh:
        for line in fh:
            tag = line[:6]
            if tag not in ("ATOM  ", "HETATM"):
                continue
            rec = {
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21:22].strip(),
                "resseq": line[22:26].strip(),
                "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                "element": (line[76:78].strip() or line[12:16].strip()[:1]).upper(),
            }
            (prot if tag == "ATOM  " else lig).append(rec)
    return prot, lig


def _xyz(recs):
    return np.array([r["xyz"] for r in recs], dtype=float) if recs else np.zeros((0, 3))


def critique(design_path, item=None):
    c = Critique(item_id=(item.item_id if item else os.path.basename(design_path)),
                 design_path=os.path.abspath(design_path))
    try:
        prot, lig = parse_pdb(design_path)
    except Exception as e:
        c.add("parse", "error", detail=f"{type(e).__name__}: {e}")
        return c.finalise()

    P, L = _xyz(prot), _xyz(lig)
    c.add("n_protein_atoms", "pass" if len(prot) else "fail", len(prot), ">0")
    c.add("n_ligand_atoms", "pass" if len(lig) else "fail", len(lig), ">0")
    if not len(prot) or not len(lig):
        return c.finalise()

    if not np.isfinite(np.vstack([P, L])).all():
        c.add("coordinates_finite", "error", detail="non-finite coordinates present")
        return c.finalise()
    c.add("coordinates_finite", "pass", True, True)

    # --- protein backbone integrity -------------------------------------------------
    ca = _xyz([r for r in prot if r["name"] == "CA"])
    c.add("n_residues", "pass" if len(ca) else "fail", len(ca), ">0")
    if len(ca) > 1:
        d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
        bad = int(((d < 3.5) | (d > 4.1)).sum())
        c.add("ca_ca_median", "pass" if abs(float(np.median(d)) - 3.80) < 0.15 else "warn",
              round(float(np.median(d)), 3), "3.80 +/- 0.15 A")
        c.add("ca_ca_outliers", "pass" if bad == 0 else ("warn" if bad <= 2 else "fail"),
              bad, "0", f"of {len(d)} consecutive pairs outside 3.5-4.1 A")
        breaks = int((d > 5.0).sum())
        c.add("chain_breaks", "pass" if breaks == 0 else "fail", breaks, "0", ">5 A gaps")
        rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
        exp = 2.2 * len(ca) ** 0.38
        c.add("radius_of_gyration", "pass" if 0.6 * exp <= rg <= 1.8 * exp else "warn",
              round(rg, 2), f"~{exp:.1f} A for {len(ca)} residues",
              "globular reference 2.2*N^0.38")

    # --- ligand internal geometry ---------------------------------------------------
    if len(L) > 1:
        dl = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
        iu = np.triu_indices(len(L), 1)
        c.add("ligand_min_interatomic", "pass" if dl[iu].min() > 0.9 else "fail",
              round(float(dl[iu].min()), 3), ">0.9 A", "atoms overlapping below this")

    # --- interface -------------------------------------------------------------------
    dpl = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
    mind = float(dpl.min())
    c.add("protein_ligand_min_dist", "pass" if 2.0 <= mind <= 5.0 else "warn",
          round(mind, 3), "2.0-5.0 A", "too small = clash, too large = not bound")
    contacts = int((dpl < 4.5).sum())
    c.add("interface_contacts", "pass" if contacts >= 10 else "warn", contacts, ">=10",
          "protein-ligand atom pairs within 4.5 A")

    # --- metal coordination ------------------------------------------------------------
    metal_idx = [i for i, r in enumerate(lig) if r["element"] in METALS]
    c.add("n_metal_atoms_in_design", "pass", len(metal_idx))
    for i in metal_idx:
        el = lig[i]["element"]
        dists = dpl[:, i]
        donor = [(float(dists[j]), prot[j]["name"], prot[j]["resseq"])
                 for j in range(len(prot)) if prot[j]["element"] in DONORS]
        donor.sort()
        nearest = donor[0][0] if donor else math.inf
        cn = sum(1 for d, _, _ in donor if d <= 2.6)
        c.add(f"metal_{el}_{i}_nearest_donor", "pass" if 1.9 <= nearest <= 2.3 else
              ("warn" if nearest <= 2.6 else "fail"),
              (round(nearest, 3) if math.isfinite(nearest) else None), "1.9-2.3 A",
              f"closest protein N/O/S; {donor[0][1] if donor else 'none'}")
        c.add(f"metal_{el}_{i}_coordination_number",
              "pass" if cn >= 3 else ("warn" if cn >= 1 else "fail"), cn, ">=3",
              "protein donors within 2.6 A")
    return c.finalise()


def run(cfg, run_path):
    """Critique every design found under <run>/m4/designs/."""
    d = os.path.join(run_path, "m4", "designs")
    out = os.path.join(run_path, "m4", "critiques")
    if not os.path.isdir(d):
        return {"n_designs": 0, "note": f"no designs at {d}; generate first "
                                        "(infrastructure/11_generate.sbatch)"}
    pdbs = sorted(f for f in os.listdir(d) if f.endswith(".pdb"))
    verdicts = {}
    for f in pdbs:
        cr = critique(os.path.join(d, f))
        cr.to_json(os.path.join(out, f.replace(".pdb", "_critique.json")))
        verdicts[f] = cr.verdict
    tally = {v: sum(1 for x in verdicts.values() if x == v) for v in set(verdicts.values())}
    return {"n_designs": len(pdbs), "verdicts": tally, "critiques_dir": out}
