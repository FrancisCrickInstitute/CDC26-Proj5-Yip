"""Module 4 - Testing.

Parses a generated design and emits a structured Critique: named checks, each with
pass/warn/fail, the measured value and the expected range.

Two things this module deliberately does NOT assume:

1. **That a metal is coordinated by the protein.** In Tier A (organometallic) sites the
   metal is bonded to its OWN ligand's carbon, not to protein donors - 4 of 5 sampled
   Tier A validation sites have metal_protein_contacts = 0 with the nearest protein atom
   4.4-5.7 A away. Grading those against a protein-donor window would fail a perfect
   design. So the coordination environment is CLASSIFIED (protein / ligand / mixed /
   uncoordinated) and graded only against an expectation taken from the Item.

2. **That every metal has a zinc-shaped bond length.** The expected metal-donor distance
   is derived per pair from covalent radii, so Hg, Pb, Ru and Pd are not judged by a
   first-row transition-metal window.

With no Item supplied, the metal measurements are still reported but the mode is recorded
as `info` rather than graded - an ungraded measurement is better than a confident wrong one.
"""
import math, os, re
import numpy as np
from .contracts import Critique, Item

# Approximate single-bond covalent radii in Angstrom (Cordero et al. 2008; high-spin where
# applicable). Used only to set a tolerance window, so modest error is harmless - the
# tolerances below are deliberately generous relative to the spread in these values.
COVALENT_R = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "P": 1.07, "S": 1.05, "SE": 1.20,
    "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39,
    "LI": 1.28, "NA": 1.66, "K": 2.03, "RB": 2.20, "CS": 2.44,
    "MG": 1.41, "CA": 1.76, "SR": 1.95, "BA": 2.15,
    "V": 1.53, "CR": 1.39, "MN": 1.61, "FE": 1.52, "CO": 1.50, "NI": 1.24,
    "CU": 1.32, "ZN": 1.22, "MO": 1.54, "W": 1.62, "RU": 1.46, "RH": 1.42,
    "PD": 1.39, "AG": 1.45, "CD": 1.44, "PT": 1.36, "AU": 1.36, "HG": 1.32,
    "PB": 1.46, "SN": 1.39,
}
METALS = {e for e in COVALENT_R if e not in
          ("H", "C", "N", "O", "P", "S", "SE", "F", "CL", "BR", "I")}
PROTEIN_DONORS = {"N", "O", "S", "SE"}
LIGAND_DONORS = {"N", "O", "S", "SE", "C", "P", "CL", "BR", "I"}  # organometallics bond C

BOND_TOL = 0.45     # +/- around the covalent-radius sum: counts as bonded
FAR_MARGIN = 0.90   # beyond r_sum + this: definitely not bonded


def expected_bond(metal_el, donor_el):
    rm, rd = COVALENT_R.get(metal_el), COVALENT_R.get(donor_el)
    if rm is None or rd is None:
        return None
    return rm + rd


def parse_pdb(path):
    """Minimal fixed-column PDB reader. Returns (protein, ligand) record lists."""
    prot, lig = [], []
    with open(path) as fh:
        for line in fh:
            tag = line[:6]
            if tag not in ("ATOM  ", "HETATM"):
                continue
            el = line[76:78].strip().upper()
            if not el:   # fall back to the atom name when columns 77-78 are blank
                el = re.sub(r"[^A-Za-z]", "", line[12:16]).upper()[:2]
                if el[:1] in ("C", "N", "O", "S", "H") and el not in COVALENT_R:
                    el = el[:1]
            rec = {"name": line[12:16].strip(), "resname": line[17:20].strip(),
                   "chain": line[21:22].strip(), "resseq": line[22:26].strip(),
                   "xyz": (float(line[30:38]), float(line[38:46]), float(line[46:54])),
                   "element": el}
            (prot if tag == "ATOM  " else lig).append(rec)
    return prot, lig


def _xyz(recs):
    return np.array([r["xyz"] for r in recs], float) if recs else np.zeros((0, 3))


def expected_mode(item):
    """What coordination SHOULD look like for this site, from the Item annotations."""
    if item is None:
        return None, "no Item supplied; measurements reported ungraded"
    if (item.metal_protein_contacts or 0) > 0:
        return {"protein", "mixed"}, (
            f"reference site has {item.metal_protein_contacts} metal-protein contact(s), "
            f"nearest {item.min_metal_protein_dist} A")
    if item.a_subtype == "transition_metal_organometallic" or item.tier == "A":
        return {"ligand", "mixed"}, (
            "organometallic: metal bonded to its own ligand's carbon, protein contact "
            "not expected")
    return {"protein", "ligand", "mixed"}, "any coordination accepted"


def _metal_checks(c, prot, lig, P, L, dpl, item):
    metal_idx = [i for i, r in enumerate(lig) if r["element"] in METALS]
    c.add("n_metal_atoms_in_design", "pass", len(metal_idx), None,
          "metals detected in the HETATM block")
    if not metal_idx:
        return
    want, why = expected_mode(item)
    dll = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1) if len(L) > 1 else None

    for i in metal_idx:
        el = lig[i]["element"]
        tag = f"metal_{el}_{i}"

        def collect(cands, dists):
            out = []
            for j, d in cands:
                r = expected_bond(el, dists[j])
                if r is None:
                    continue
                out.append((d, dists[j], r, j))
            return sorted(out)

        prot_c = collect([(j, float(dpl[j, i])) for j in range(len(prot))
                          if prot[j]["element"] in PROTEIN_DONORS],
                         [r["element"] for r in prot])
        lig_c = []
        if dll is not None:
            lig_c = collect([(j, float(dll[j, i])) for j in range(len(lig))
                             if j != i and lig[j]["element"] in LIGAND_DONORS],
                            [r["element"] for r in lig])

        n_prot = sum(1 for d, _, r, _ in prot_c if d <= r + BOND_TOL)
        n_lig = sum(1 for d, _, r, _ in lig_c if d <= r + BOND_TOL)
        mode = ("mixed" if n_prot and n_lig else "protein" if n_prot
                else "ligand" if n_lig else "uncoordinated")

        c.add(f"{tag}_environment",
              "info" if want is None else ("pass" if mode in want else "fail"),
              mode, (sorted(want) if want else "ungraded"),
              f"{n_prot} protein + {n_lig} ligand donor(s) within covalent sum +"
              f"{BOND_TOL} A. {why}")
        c.add(f"{tag}_coordination_number",
              "info" if want is None else
              ("pass" if (n_prot + n_lig) >= 3 else
               "warn" if (n_prot + n_lig) >= 1 else "fail"),
              n_prot + n_lig, ">=3", "protein + ligand donors counted together")

        for label, cands in (("protein", prot_c), ("ligand", lig_c)):
            if not cands:
                c.add(f"{tag}_nearest_{label}_donor", "info", None, None,
                      f"no {label} donor atoms present")
                continue
            d, de, r, j = cands[0]
            graded = want is not None and (
                (label == "protein" and "protein" in want) or
                (label == "ligand" and "ligand" in want))
            status = ("info" if not graded else
                      "pass" if abs(d - r) <= BOND_TOL else
                      "warn" if d <= r + FAR_MARGIN else "fail")
            c.add(f"{tag}_nearest_{label}_donor", status, round(d, 3),
                  f"{r:.2f} +/- {BOND_TOL} A ({el}-{de} covalent sum)",
                  f"{el}-{de}, {de} atom index {j}")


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
        med = float(np.median(d))
        c.add("ca_ca_median", "pass" if abs(med - 3.80) < 0.15 else "warn",
              round(med, 3), "3.80 +/- 0.15 A", "trans-peptide reference")
        # Graded on FRACTION, not an absolute zero: real structures carry a few genuine
        # outliers (cis-proline ~2.9 A), so "zero outliers" is not the right bar.
        n_out = int(((d < 3.5) | (d > 4.1)).sum())
        frac = n_out / len(d)
        c.add("ca_ca_outlier_fraction",
              "pass" if frac <= 0.02 else "warn" if frac <= 0.10 else "fail",
              round(frac, 4), "<=0.02",
              f"{n_out} of {len(d)} consecutive pairs outside 3.5-4.1 A")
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
              round(float(dl[iu].min()), 3), ">0.9 A", "atoms overlap below this")

    # --- interface -------------------------------------------------------------------
    dpl = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
    mind = float(dpl.min())
    c.add("protein_ligand_min_dist", "pass" if 2.0 <= mind <= 5.0 else "warn",
          round(mind, 3), "2.0-5.0 A", "too small = clash, too large = not bound")
    contacts = int((dpl < 4.5).sum())
    c.add("interface_contacts", "pass" if contacts >= 10 else "warn", contacts, ">=10",
          "protein-ligand atom pairs within 4.5 A")

    _metal_checks(c, prot, lig, P, L, dpl, item)
    return c.finalise()


def _load_items(run_path):
    d = os.path.join(run_path, "m1", "items")
    if not os.path.isdir(d):
        return {}
    out = {}
    for f in os.listdir(d):
        if f.endswith(".json"):
            it = Item.from_json(os.path.join(d, f))
            if it.comp_id:
                out.setdefault(it.comp_id.upper(), it)
    return out


def run(cfg, run_path):
    """Critique every design under <run>/m4/designs/, pairing it with its Item if findable."""
    d = os.path.join(run_path, "m4", "designs")
    out = os.path.join(run_path, "m4", "critiques")
    if not os.path.isdir(d):
        return {"n_designs": 0,
                "note": f"no designs at {d}; generate first (11_generate.sbatch)"}
    items = _load_items(run_path)
    pdbs = sorted(f for f in os.listdir(d) if f.endswith(".pdb"))
    verdicts, matched = {}, 0
    for f in pdbs:
        # design files are named <LIGCODE>_L<len>_s<seed>.pdb
        code = f.split("_")[0].upper()
        item = items.get(code)
        matched += item is not None
        cr = critique(os.path.join(d, f), item=item)
        cr.to_json(os.path.join(out, f.replace(".pdb", "_critique.json")))
        verdicts[f] = cr.verdict
    return {"n_designs": len(pdbs),
            "items_matched": matched,
            "verdicts": {v: sum(1 for x in verdicts.values() if x == v)
                         for v in set(verdicts.values())},
            "critiques_dir": out}
