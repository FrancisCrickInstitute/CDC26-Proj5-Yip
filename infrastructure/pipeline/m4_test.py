"""Module 4 - Testing.

Reads a generated design and emits a structured Critique: named checks, each with
pass/warn/fail/info, the measured value, the expected range, and a plain-English
explanation of what the check means and why it matters.

Where an input ligand is available, the output is compared against it directly. That is the
strongest signal available without retraining: AtomFlow CO-GENERATES the ligand conformer
rather than preserving the input, so for a rigid cofactor the input geometry is a known-good
reference that the output can be scored against bond by bond.

Two assumptions this module refuses to make:
  * that a metal is coordinated by protein. Organometallic sites bond the metal to their own
    ligand's carbon; grading those against a protein-donor window fails a perfect design.
    The environment is classified and graded against an expectation read from the Item.
  * that every metal has a first-row transition-metal bond length. Expected distances come
    from covalent radii per pair, so Hg, Pb, Ru and Pd are judged on their own geometry.
"""
import math, os, json, re, itertools
import numpy as np
from .contracts import Critique, Item

COVALENT_R = {
    "H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "P": 1.07, "S": 1.05, "SE": 1.20,
    "F": 0.57, "CL": 1.02, "BR": 1.20, "I": 1.39, "B": 0.84, "SI": 1.11, "AS": 1.19,
    "LI": 1.28, "NA": 1.66, "K": 2.03, "RB": 2.20, "CS": 2.44,
    "MG": 1.41, "CA": 1.76, "SR": 1.95, "BA": 2.15,
    "V": 1.53, "CR": 1.39, "MN": 1.61, "FE": 1.52, "CO": 1.50, "NI": 1.24,
    "CU": 1.32, "ZN": 1.22, "MO": 1.54, "W": 1.62, "RU": 1.46, "RH": 1.42,
    "PD": 1.39, "AG": 1.45, "CD": 1.44, "PT": 1.36, "AU": 1.36, "HG": 1.32,
    "PB": 1.46, "SN": 1.39,
}
METALS = {e for e in COVALENT_R if e not in
          ("H", "C", "N", "O", "P", "S", "SE", "F", "CL", "BR", "I", "B", "SI", "AS")}
PROTEIN_DONORS = {"N", "O", "S", "SE"}
LIGAND_DONORS = {"N", "O", "S", "SE", "C", "P", "CL", "BR", "I"}
BOND_TOL, FAR_MARGIN = 0.45, 0.90


def expected_bond(a, b):
    ra, rb = COVALENT_R.get(a), COVALENT_R.get(b)
    return None if ra is None or rb is None else ra + rb


def parse_pdb(path):
    """Minimal fixed-column PDB reader. Returns (protein, ligand) record lists."""
    prot, lig = [], []
    with open(path) as fh:
        for line in fh:
            tag = line[:6]
            if tag not in ("ATOM  ", "HETATM"):
                continue
            el = line[76:78].strip().upper()
            if not el:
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


def plane_rms(P):
    """Root-mean-square distance of points from their best-fit plane."""
    if len(P) < 4:
        return 0.0
    Pc = P - P.mean(0)
    return float(np.linalg.svd(Pc, full_matrices=False)[1][-1] / math.sqrt(len(P)))


def load_reference(path):
    """Input ligand with its conformer, for input-vs-output comparison."""
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from rdkit.Chem import SanitizeFlags
    if not path or not os.path.isfile(path):
        return None
    if path.endswith(".sdf"):
        mol = Chem.SDMolSupplier(path, sanitize=False, removeHs=True)[0]
    elif path.endswith(".mol2"):
        mol = Chem.MolFromMol2File(path, sanitize=False, removeHs=True)
    else:
        return None
    if mol is None or mol.GetNumConformers() == 0:
        return None
    try:
        Chem.SanitizeMol(mol, sanitizeOps=SanitizeFlags.SANITIZE_ALL ^
                         SanitizeFlags.SANITIZE_PROPERTIES)
        Chem.FastFindRings(mol)
    except Exception:
        return None
    mol = Chem.RemoveHs(mol, sanitize=False)
    # RemoveHs without sanitization clears RingInfo, so ring perception MUST be
    # redone here rather than before. Getting this order wrong makes AtomRings()
    # return nothing and the ring checks vanish silently.
    Chem.FastFindRings(mol)
    conf = mol.GetConformer()
    return {
        "mol": mol,
        "els": [a.GetSymbol().upper() for a in mol.GetAtoms()],
        "xyz": np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y,
                          conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())]),
        "bonds": [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()],
        "rings": [r for r in mol.GetRingInfo().AtomRings() if len(r) >= 5],
    }


def expected_mode(item):
    if item is None:
        return None, "no site annotation supplied, so measurements are reported ungraded"
    if (item.metal_protein_contacts or 0) > 0:
        return {"protein", "mixed"}, (
            f"the reference site has {item.metal_protein_contacts} metal-protein contact(s), "
            f"nearest {item.min_metal_protein_dist} A, so protein coordination is expected")
    if item.a_subtype == "transition_metal_organometallic" or item.tier == "A":
        return {"ligand", "mixed"}, (
            "this is an organometallic site: the metal bonds its own ligand's carbon, so "
            "protein coordination is not expected")
    return {"protein", "ligand", "mixed"}, "any coordination is accepted for this site"


# --------------------------------------------------------------------------- checks
def _protein_checks(c, prot, P):
    ca_recs = [r for r in prot if r["name"] == "CA"]
    ca = _xyz(ca_recs)
    c.add("n_residues", "pass" if len(ca) else "fail", len(ca), ">0", group="backbone",
          why="How many amino acids the design actually contains. Should equal the length "
              "requested.")
    byres = {}
    for r in prot:
        byres.setdefault((r["chain"], r["resseq"]), set()).add(r["name"])
    incomplete = sum(1 for v in byres.values() if not {"N", "CA", "C"} <= v)
    c.add("backbone_completeness", "pass" if incomplete == 0 else "fail",
          f"{len(byres)-incomplete}/{len(byres)}", "all residues", group="backbone",
          detail=f"{incomplete} residue(s) missing N, CA or C",
          why="Every residue needs its three backbone atoms (N, CA, C) for the chain to be "
              "a real protein and for downstream tools to read it.")
    if len(ca) < 2:
        return ca
    d = np.linalg.norm(np.diff(ca, axis=0), axis=1)
    med = float(np.median(d))
    c.add("ca_ca_median", "pass" if abs(med - 3.80) < 0.15 else "warn", round(med, 3),
          "3.80 +/- 0.15 A", group="backbone",
          why="Consecutive alpha-carbons in a real protein sit 3.80 A apart, set by the "
              "peptide bond. A different median means the chain is systematically stretched "
              "or compressed.")
    n_out = int(((d < 3.5) | (d > 4.1)).sum())
    frac = n_out / len(d)
    c.add("ca_ca_outlier_fraction", "pass" if frac <= 0.02 else
          "warn" if frac <= 0.10 else "fail", round(frac, 4), "<=0.02", group="backbone",
          detail=f"{n_out} of {len(d)} consecutive pairs outside 3.5-4.1 A",
          why="Individual residue-to-residue spacings that fall outside the physical range. "
              "A few are normal (cis-proline sits near 2.9 A); many mean a locally broken "
              "chain.")
    breaks = int((d > 5.0).sum())
    c.add("chain_breaks", "pass" if breaks == 0 else "fail", breaks, "0", group="backbone",
          detail="gaps wider than 5 A between consecutive residues",
          why="A gap this large means the chain is severed - the two halves are not "
              "physically connected.")
    rg = float(np.sqrt(((ca - ca.mean(0)) ** 2).sum(1).mean()))
    exp = 2.2 * len(ca) ** 0.38
    c.add("radius_of_gyration", "pass" if 0.6 * exp <= rg <= 1.8 * exp else "warn",
          round(rg, 2), f"~{exp:.1f} A", group="backbone",
          detail=f"globular reference 2.2*N^0.38 for {len(ca)} residues",
          why="How spread out the protein is. Folded proteins are compact; a much larger "
              "value means an unfolded or extended chain, a much smaller one means a "
              "collapsed blob.")
    if len(ca) > 4:
        dm = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
        iu = np.triu_indices(len(ca), 3)          # skip i,i+1,i+2 which are legitimately close
        clashes = int((dm[iu] < 3.5).sum())
        c.add("backbone_self_clash", "pass" if clashes == 0 else
              "warn" if clashes <= 3 else "fail", clashes, "0", group="backbone",
              detail="non-local CA pairs closer than 3.5 A",
              why="Parts of the chain that are far apart in sequence should not occupy the "
                  "same space. Overlaps here mean the fold passes through itself.")
    return ca


def _ligand_checks(c, lig, L, ref):
    if len(L) > 1:
        dl = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1)
        iu = np.triu_indices(len(L), 1)
        mn = float(dl[iu].min())
        c.add("ligand_min_interatomic", "pass" if mn > 0.9 else "fail", round(mn, 3),
              ">0.9 A", group="ligand",
              why="The closest any two ligand atoms come to each other. Below about 0.9 A "
                  "two atoms are occupying the same space, which is physically impossible.")
    if ref is None:
        c.add("reference_comparison", "info", None, None, group="ligand",
              detail="no input ligand found",
              why="Without the input ligand we cannot tell how far the generated conformer "
                  "drifted from a known-good geometry. Supply the ligand file to enable "
                  "these checks.")
        return
    if ref["els"] != [r["element"] for r in lig]:
        c.add("reference_comparison", "info", None, None, group="ligand",
              detail=f"atom order differs (input {len(ref['els'])} vs output {len(lig)})",
              why="Input and output atoms could not be matched one-to-one, so geometry "
                  "cannot be compared directly.")
        return
    I_, bonds = ref["xyz"], ref["bonds"]
    c.add("reference_comparison", "pass", f"{len(ref['els'])} atoms matched", None,
          group="ligand",
          why="Input and output atoms line up one-to-one, so the generated geometry can be "
              "compared bond by bond against the known-good input.")
    if bonds:
        bi = np.array([np.linalg.norm(I_[i] - I_[j]) for i, j in bonds])
        bo = np.array([np.linalg.norm(L[i] - L[j]) for i, j in bonds])
        dev = np.abs(bo - bi)
        rmsd = float(np.sqrt((dev ** 2).mean()))
        c.add("bond_length_rmsd_vs_input", "pass" if rmsd <= 0.1 else
              "warn" if rmsd <= 0.25 else "fail", round(rmsd, 3), "<=0.10 A",
              group="ligand",
              why="Average error in every chemical bond length compared with the input "
                  "structure. Bond lengths are nearly fixed by chemistry, so any sizeable "
                  "deviation means distorted geometry.")
        c.add("bond_length_max_deviation", "pass" if dev.max() <= 0.2 else
              "warn" if dev.max() <= 0.5 else "fail", round(float(dev.max()), 3),
              "<=0.20 A", group="ligand",
              detail=f"worst of {len(bonds)} bonds",
              why="The single worst-distorted bond. One badly broken bond can ruin a "
                  "molecule even when the average looks acceptable.")
        short = int((bo < 1.0).sum())
        c.add("bonds_crushed", "pass" if short == 0 else "fail", short, "0", group="ligand",
              detail="bonds shorter than 1.0 A",
              why="No chemical bond between heavy atoms is shorter than about 1.2 A. "
                  "Anything under 1.0 A means two atoms have collapsed together.")
        longb = int((bo > bi + 0.75).sum())
        c.add("bonds_stretched", "pass" if longb == 0 else "fail", longb, "0",
              group="ligand", detail="bonds stretched more than 0.75 A beyond input",
              why="A bond stretched this far is effectively broken - the atoms are no "
                  "longer bonded at that distance.")
        bs = {frozenset(b) for b in bonds}
        pairs = [(float(np.linalg.norm(L[i] - L[j])), i, j)
                 for i, j in itertools.combinations(range(len(L)), 2)
                 if frozenset((i, j)) not in bs]
        if pairs:
            worst = min(pairs)
            c.add("ligand_internal_clash", "pass" if worst[0] >= 2.4 else
                  "warn" if worst[0] >= 1.9 else "fail", round(worst[0], 3), ">=2.4 A",
                  group="ligand",
                  detail=f"closest non-bonded pair: atom {worst[1]} and atom {worst[2]}",
                  why="Atoms that are NOT bonded to each other should stay apart. When they "
                      "approach bonding distance the molecule has folded through itself.")
    if not ref["rings"]:
        c.add("ring_planarity", "info", None, None, group="ligand",
              detail="no rings of 5+ atoms perceived in the input",
              why="Ring flatness could not be assessed because no rings were "
                  "detected in the input molecule.")
    if ref["rings"]:
        worst_in = max(plane_rms(I_[list(r)]) for r in ref["rings"])
        worst_out = max(plane_rms(L[list(r)]) for r in ref["rings"])
        c.add("ring_planarity", "pass" if worst_out <= 0.1 else
              "warn" if worst_out <= 0.3 else "fail", round(worst_out, 3),
              f"<=0.10 A (input {worst_in:.3f})", group="ligand",
              detail=f"worst of {len(ref['rings'])} ring(s) with 5+ atoms",
              why="Aromatic and conjugated rings are flat. A buckled ring means the "
                  "generated conformer is not a chemically valid form of this molecule.")
    if len(L) < 2:
        c.add("ligand_size_ratio", "info", None, None, group="ligand",
              detail="single-atom ligand",
              why="A one-atom ligand has no internal size to compare.")
        return
    rg_i = float(np.sqrt(((I_ - I_.mean(0)) ** 2).sum(1).mean()))
    rg_o = float(np.sqrt(((L - L.mean(0)) ** 2).sum(1).mean()))
    ratio = rg_o / rg_i if rg_i else float("nan")
    c.add("ligand_size_ratio", "pass" if 0.85 <= ratio <= 1.15 else
          "warn" if 0.7 <= ratio <= 1.4 else "fail", round(ratio, 3), "0.85-1.15",
          group="ligand", detail=f"output {rg_o:.2f} A vs input {rg_i:.2f} A",
          why="Whether the molecule kept its overall size. Values well below 1 mean it "
              "collapsed inward; well above 1 mean it was torn apart.")


def _interface_checks(c, prot, lig, P, L, dpl):
    mind = float(dpl.min())
    c.add("protein_ligand_min_dist", "pass" if 2.5 <= mind <= 5.0 else
          "warn" if 2.0 <= mind < 2.5 or 5.0 < mind <= 8.0 else "fail", round(mind, 3),
          "2.5-5.0 A", group="interface",
          why="Closest approach between protein and ligand. Too close is a steric clash; "
              "too far means the ligand is not actually held by the protein.")
    severe = int((dpl < 2.0).sum())
    c.add("interface_severe_clashes", "pass" if severe == 0 else "fail", severe, "0",
          group="interface", detail="protein-ligand atom pairs closer than 2.0 A",
          why="Atom pairs this close overlap physically. A real structure cannot contain "
              "them.")
    contacts = int((dpl < 4.5).sum())
    c.add("interface_contacts", "pass" if contacts >= 10 else
          "warn" if contacts >= 3 else "fail", contacts, ">=10", group="interface",
          detail="protein-ligand atom pairs within 4.5 A",
          why="How much protein surface actually touches the ligand. A genuine binding site "
              "makes many contacts; a handful means the ligand is merely adjacent.")
    buried = int((dpl.min(axis=0) < 5.0).sum())
    frac = buried / max(len(lig), 1)
    c.add("ligand_buried_fraction", "pass" if frac >= 0.6 else
          "warn" if frac >= 0.3 else "fail", round(frac, 3), ">=0.60", group="interface",
          detail=f"{buried} of {len(lig)} ligand atoms within 5 A of protein",
          why="The share of the ligand enclosed by protein. Binding pockets wrap the ligand; "
              "a low value means it is sitting on the surface rather than held in a pocket.")
    contact_res = len({(prot[j]["chain"], prot[j]["resseq"])
                       for j in range(len(prot)) if dpl[j].min() < 5.0})
    c.add("contact_residues", "pass" if contact_res >= 5 else "warn", contact_res, ">=5",
          group="interface",
          why="How many distinct amino acids line the pocket. Real binding sites are built "
              "from several residues working together.")


def _metal_checks(c, prot, lig, L, dpl, item, ref):
    metal_idx = [i for i, r in enumerate(lig) if r["element"] in METALS]
    c.add("n_metal_atoms_in_design", "pass", len(metal_idx), None, group="metal",
          why="How many metal atoms are present in the generated ligand.")
    if not metal_idx:
        return
    want, why_mode = expected_mode(item)
    dll = np.linalg.norm(L[:, None, :] - L[None, :, :], axis=-1) if len(L) > 1 else None

    for i in metal_idx:
        el = lig[i]["element"]
        tag = f"metal_{el}_{i}"
        prot_c = sorted((float(dpl[j, i]), prot[j]["element"], j) for j in range(len(prot))
                        if prot[j]["element"] in PROTEIN_DONORS
                        and expected_bond(el, prot[j]["element"]))
        lig_c = []
        if dll is not None:
            lig_c = sorted((float(dll[j, i]), lig[j]["element"], j) for j in range(len(lig))
                           if j != i and lig[j]["element"] in LIGAND_DONORS
                           and expected_bond(el, lig[j]["element"]))
        n_prot = sum(1 for d, e, _ in prot_c if d <= expected_bond(el, e) + BOND_TOL)
        n_lig = sum(1 for d, e, _ in lig_c if d <= expected_bond(el, e) + BOND_TOL)
        mode = ("mixed" if n_prot and n_lig else "protein" if n_prot
                else "ligand" if n_lig else "uncoordinated")
        c.add(f"{tag}_environment", "info" if want is None else
              ("pass" if mode in want else "fail"), mode,
              (sorted(want) if want else "ungraded"), group="metal",
              detail=f"{n_prot} protein + {n_lig} ligand donor(s) bonded. {why_mode}",
              why="What the metal is actually held by: protein side chains, its own ligand, "
                  "both, or nothing. A metal bonded to nothing has no site at all.")
        c.add(f"{tag}_coordination_number", "info" if want is None else
              ("pass" if n_prot + n_lig >= 3 else "warn" if n_prot + n_lig >= 1 else "fail"),
              n_prot + n_lig, ">=3", group="metal",
              why="How many atoms are bonded to the metal. Biological metals are typically "
                  "held by four to six; far fewer means the site is incomplete.")
        for label, cands in (("protein", prot_c), ("ligand", lig_c)):
            if not cands:
                c.add(f"{tag}_nearest_{label}_donor", "info", None, None, group="metal",
                      detail=f"no candidate {label} donor atoms",
                      why=f"No {label} atom capable of bonding the metal was found.")
                continue
            d, de, j = cands[0]
            r = expected_bond(el, de)
            graded = want is not None and label in {"protein": "protein",
                                                    "ligand": "ligand"} and (
                ("protein" in want) if label == "protein" else ("ligand" in want))
            status = ("info" if not graded else "pass" if abs(d - r) <= BOND_TOL else
                      "warn" if d <= r + FAR_MARGIN else "fail")
            c.add(f"{tag}_nearest_{label}_donor", status, round(d, 3),
                  f"{r:.2f} +/- {BOND_TOL} A", group="metal",
                  detail=f"{el}-{de} ({el}-{de} covalent radii sum {r:.2f} A)",
                  why=f"Distance from the metal to the closest {label} atom that could bond "
                      f"it. Metal-donor bonds have characteristic lengths; much longer means "
                      f"no bond is formed.")
        if len(L) < 2:
            c.add(f"{tag}_lone_ion", "info", True, None, group="metal",
                  detail="the ligand is a single metal atom",
                  why="A bare ion has no atoms of its own, so the protein is the only "
                      "possible source of coordination.")
        # geometry of the metal's own coordination shell
        shell = [j for d, e, j in lig_c if d <= expected_bond(el, e) + BOND_TOL]
        if len(shell) >= 3:
            pts = np.vstack([L[i][None, :], L[shell]])
            c.add(f"{tag}_shell_planarity", "info", round(plane_rms(pts), 3), None,
                  group="metal", detail=f"metal plus its {len(shell)} ligand donors",
                  why="How flat the metal's coordination shell is. Near zero indicates a "
                      "planar site such as a porphyrin; larger values indicate a tetrahedral "
                      "or octahedral arrangement. Reported for information, not graded.")
            cen = L[shell].mean(0)
            c.add(f"{tag}_offset_from_donor_centroid", "info",
                  round(float(np.linalg.norm(L[i] - cen)), 3), None, group="metal",
                  why="How far the metal sits from the centre of the atoms holding it. A "
                      "large offset means it has slipped out of its pocket.")
        if (ref is not None and ref["els"] == [r["element"] for r in lig]
                and len(L) > 1):
            I_ = ref["xyz"]
            din = sorted(float(np.linalg.norm(I_[i] - I_[j])) for j in range(len(I_))
                         if j != i)[:6]
            dout = sorted(float(np.linalg.norm(L[i] - L[j])) for j in range(len(L))
                          if j != i)[:6]
            drift = float(np.mean([abs(a - b) for a, b in zip(din, dout)]))
            c.add(f"{tag}_coordination_drift_vs_input",
                  "pass" if drift <= 0.15 else "warn" if drift <= 0.4 else "fail",
                  round(drift, 3), "<=0.15 A", group="metal",
                  detail="mean change in the six closest metal-atom distances",
                  why="How much the metal's immediate surroundings moved relative to the "
                      "input structure. The input is a known-good geometry, so this measures "
                      "the damage done by generation.")


def critique(design_path, item=None, ref_ligand=None):
    c = Critique(item_id=(item.item_id if item else os.path.basename(design_path)),
                 design_path=os.path.abspath(design_path))
    try:
        prot, lig = parse_pdb(design_path)
    except Exception as e:
        c.add("parse", "error", detail=f"{type(e).__name__}: {e}", group="sanity",
              why="The output file could not be read at all.")
        return c.finalise()

    P, L = _xyz(prot), _xyz(lig)
    c.add("n_protein_atoms", "pass" if len(prot) else "fail", len(prot), ">0",
          group="sanity", why="Number of protein atoms written. Zero means nothing was "
                              "generated.")
    c.add("n_ligand_atoms", "pass" if len(lig) else "fail", len(lig), ">0", group="sanity",
          why="Number of ligand atoms written. Should match the input molecule.")
    if not len(prot) or not len(lig):
        return c.finalise()
    allxyz = np.vstack([P, L])
    if not np.isfinite(allxyz).all():
        c.add("coordinates_finite", "error", detail="non-finite coordinates", group="sanity",
              why="Coordinates contain NaN or infinity, meaning the calculation diverged.")
        return c.finalise()
    c.add("coordinates_finite", "pass", True, True, group="sanity",
          why="Every coordinate is a real number - the calculation did not diverge.")
    uniq = len({tuple(np.round(x, 3)) for x in allxyz})
    c.add("duplicate_positions", "pass" if uniq == len(allxyz) else "fail",
          len(allxyz) - uniq, "0", group="sanity",
          detail="atoms sharing an identical position",
          why="Two atoms at exactly the same point indicates a collapsed or degenerate "
              "structure.")

    ref = load_reference(ref_ligand)
    _protein_checks(c, prot, P)
    _ligand_checks(c, lig, L, ref)
    dpl = np.linalg.norm(P[:, None, :] - L[None, :, :], axis=-1)
    _interface_checks(c, prot, lig, P, L, dpl)
    _metal_checks(c, prot, lig, L, dpl, item, ref)
    return c.finalise()


def _items_by_code(run_path):
    d = os.path.join(run_path, "m1", "items")
    out = {}
    if os.path.isdir(d):
        for f in os.listdir(d):
            if f.endswith(".json"):
                it = Item.from_json(os.path.join(d, f))
                if it.comp_id:
                    out.setdefault(it.comp_id.upper(), it)
    return out


def run(cfg, run_path):
    """Critique every design under <run>/m4/designs/."""
    d = os.path.join(run_path, "m4", "designs")
    out = os.path.join(run_path, "m4", "critiques")
    if not os.path.isdir(d):
        return {"n_designs": 0, "note": f"no designs at {d}; generate first"}
    items = _items_by_code(run_path)
    pdbs = sorted(f for f in os.listdir(d) if f.endswith(".pdb"))
    verdicts, matched, refs = {}, 0, 0
    for f in pdbs:
        stem = f[:-4]
        item = items.get(stem.split("_")[0].upper())
        matched += item is not None
        # the run manifest records which ligand file was used
        ref_path = None
        mpath = os.path.join(d, stem + "_manifest.json")
        if os.path.isfile(mpath):
            try:
                ref_path = json.load(open(mpath)).get("ligand_file")
            except Exception:
                ref_path = None
        refs += ref_path is not None
        cr = critique(os.path.join(d, f), item=item, ref_ligand=ref_path)
        cr.to_json(os.path.join(out, stem + "_critique.json"))
        verdicts[f] = cr.verdict
    return {"n_designs": len(pdbs), "items_matched": matched,
            "reference_ligands_found": refs,
            "verdicts": {v: sum(1 for x in verdicts.values() if x == v)
                         for v in set(verdicts.values())},
            "critiques_dir": out}
