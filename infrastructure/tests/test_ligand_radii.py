#!/usr/bin/env python
"""Element-specific ligand clash radii: what they are, and what the clash term now says.

Run after 07_patch_ligand_radii.py has been applied to the vendored AtomFlow tree; if it
has not, the import of mc.token_radius fails loudly rather than testing nothing.

Asserted:
  * the metal ionic radii written into entity/molecule_constants.py still agree with
    pipeline/metal_features.py METAL_TABLE (the patch mirrors them at patch time, so this
    is the drift check);
  * ec.token_radius covers the whole token vocabulary, protein tokens are 0.0, and the
    molecule part is mc.token_radius in order;
  * every metal token's radius IS the tabulated ionic radius, not a van der Waals radius;
  * the real between_residue_clash_loss, at the shipped clash_overlap_tolerance taken out
    of app.py, penalises a metal-donor pair at 2.0 A BEFORE the patch and does not after.

Reported (not asserted), because they are consequences worth seeing:
  * the clash-free threshold distance for each metal-donor pair, before and after;
  * the per-atom radii the patch assigns to the real ZN.sdf and HEM.sdf ligands;
  * the intra-ligand bonded-pair penalty, which GOES UP for organic ligand atoms because
    C (1.70 A) and S (1.80 A) are larger than the 1.5 A placeholder they replace;
  * the measured metal-to-nearest-protein-donor distance in the baseline designs.
"""
import ast, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
# WORK holds run outputs that are not in git (baseline PDBs). Override with AF_WORK.
WORK = os.environ.get("AF_WORK", "/nemo/project/proj-datachallenge/2026/proj5-yip/ruan_mar")
AF = os.path.join(HERE, "..", "..", "AtomFlow_ICLR2026", "AtomFlow")
LIGDIR = "/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed/ligands/ccd_metal"
sys.path.insert(0, os.path.join(AF, "atomflow"))
from pipeline.metal_features import METAL_TABLE

# protein donor atoms, with the radii the loss actually uses for them
DONORS = [("N (His NE2 / backbone N)", "N"), ("O (Asp OD / backbone O)", "O"),
          ("S (Cys SG / Met SD)", "S")]
BASELINES = [("ZN", "Zn", "ZN.sdf", os.path.join(WORK, "outputs/parity_metal/ZN_L100_s2026.pdb")),
             ("HEM", "Fe", "HEM.sdf", os.path.join(WORK, "outputs/parity_metal/HEM_L120_s2026.pdb"))]


def shipped_tolerance():
    """clash_overlap_tolerance straight out of app.py, not typed in here."""
    tree = ast.parse(open(os.path.join(AF, "app.py")).read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "cfg" for t in node.targets):
            cfg = ast.literal_eval(node.value.args[0])
            return float(cfg["gm"]["loss"]["violation"]["clash_overlap_tolerance"])
    raise RuntimeError("no cfg literal in app.py")


def nearest_donor(pdb_path, metal_symbol):
    """Shortest distance from the metal to any protein N/O/S in a generated design."""
    import math
    metal, donors = None, []
    for line in open(pdb_path):
        if not line.startswith(("ATOM", "HETATM")):
            continue
        xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        el = line[76:78].strip().upper()
        if line.startswith("HETATM") and el == metal_symbol.upper():
            metal = xyz
        elif line.startswith("ATOM") and el in ("N", "O", "S"):
            donors.append((el, xyz))
    if metal is None or not donors:
        return None, None
    d, el = min((math.dist(metal, p), e) for e, p in donors)
    return d, el


def main():
    cwd = os.getcwd()
    os.chdir(AF)
    import torch
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from entity import molecule_constants as mc, entity_constants as ec
    from entity import residue_constants as rc
    from gm.flow.utils import between_residue_clash_loss
    os.chdir(cwd)

    fails = []
    TOL = shipped_tolerance()
    OLD = mc.van_der_waals_radius["*"]
    print("clash_overlap_tolerance from app.py : %.2f A" % TOL)
    print("placeholder ligand radius (unchanged, still the '*' entry): %.2f A\n" % OLD)

    # --- 1. the mirrored ionic radii must still match METAL_TABLE -------------------
    if set(mc.metal_ionic_radius_A) != set(METAL_TABLE):
        fails.append("mirrored metal set differs from METAL_TABLE: %s"
                     % sorted(set(mc.metal_ionic_radius_A) ^ set(METAL_TABLE)))
    for el, row in METAL_TABLE.items():
        got = mc.metal_ionic_radius_A.get(el)
        if got is None or abs(got - row[4]) > 5e-4:
            fails.append("%s: mirrored radius %s, METAL_TABLE %.3f" % (el, got, row[4]))
    print("metal ionic radii mirrored from METAL_TABLE: %d elements, drift check %s"
          % (len(mc.metal_ionic_radius_A), "clean" if not fails else "FAILED"))

    # --- 2. token_radius covers the vocabulary, protein part inert -------------------
    n_prot = len(rc.resnames)
    if len(ec.token_radius) != ec.token_type_num:
        fails.append("ec.token_radius has %d entries, token_type_num is %d"
                     % (len(ec.token_radius), ec.token_type_num))
    if any(r != 0.0 for r in ec.token_radius[:n_prot]):
        fails.append("protein token radii are not all 0.0")
    if list(ec.token_radius[n_prot:]) != list(mc.token_radius):
        fails.append("molecule part of ec.token_radius is not mc.token_radius")
    print("ec.token_radius: %d entries (%d protein tokens at 0.0, %d molecule tokens)\n"
          % (len(ec.token_radius), n_prot, len(mc.token_radius)))

    def tok_radius(symbol):
        z = Chem.GetPeriodicTable().GetAtomicNumber(symbol)
        return ec.token_radius[ec.token_type_order["*%d" % z]]

    # --- 3. what each element now gets ----------------------------------------------
    print("%-4s %-8s %8s %8s %s" % ("el", "class", "before", "after", "source"))
    for sym in ["H", "C", "N", "O", "F", "S", "CL", "MG", "CA", "MN", "FE", "CU", "ZN"]:
        s = sym.capitalize()
        r = tok_radius(s)
        is_metal = sym in METAL_TABLE
        print("%-4s %-8s %8.2f %8.3f %s" % (s, "metal" if is_metal else "non-metal",
              OLD, r, "ionic (METAL_TABLE)" if is_metal else "vdW (RDKit)"))
        if is_metal and abs(r - METAL_TABLE[sym][4]) > 5e-4:
            fails.append("%s token radius %.3f is not the ionic radius %.3f"
                         % (s, r, METAL_TABLE[sym][4]))
    print()

    # --- 4. the clash penalty itself, from the real routine --------------------------
    def pair_penalty(r_prot, r_lig, d):
        """per_atom_loss_sum for one protein atom / one ligand atom at distance d."""
        pos = torch.zeros(1, 2, 14, 3, dtype=torch.float64)
        pos[0, 1, 0, 0] = d
        exists = torch.zeros(1, 2, 14, dtype=torch.float64)
        exists[0, 0, 0] = exists[0, 1, 0] = 1.0
        radius = torch.zeros(1, 2, 14, dtype=torch.float64)
        radius[0, 0, 0], radius[0, 1, 0] = r_prot, r_lig
        idx = torch.tensor([[0, 5]], dtype=torch.long)   # non-adjacent on purpose
        out = between_residue_clash_loss(pos, exists, radius, idx,
                                         overlap_tolerance_soft=TOL,
                                         overlap_tolerance_hard=TOL)
        return float(out["per_atom_loss_sum"].sum())

    # Typical metal-donor bond lengths (the range the task cares about is 1.9-2.3 A):
    # M-N(His) ~2.05-2.15, M-O(Asp/Glu/water) ~1.95-2.20, M-S(Cys) ~2.25-2.35 A.
    SWEEP = [1.9, 2.0, 2.1, 2.2, 2.3, 2.5]
    TYPICAL = {"N": 2.05, "O": 2.10, "S": 2.30}
    for name, metal_sym, _, _ in BASELINES:
        r_after = tok_radius(metal_sym)
        print("%s baseline -- metal %s, clash radius %.2f A before, %.3f A after"
              % (name, metal_sym, OLD, r_after))
        print("  clash penalty (per_atom_loss_sum, A) vs metal-donor distance")
        print("  %-22s %-6s %s   clash-free below"
              % ("protein donor", "", "  ".join("%5.2f" % d for d in SWEEP)))
        for label, dsym in DONORS:
            r_prot = ec.van_der_waals_radius[dsym]
            for tag, r_lig in (("before", OLD), ("after ", r_after)):
                pens = [pair_penalty(r_prot, r_lig, d) for d in SWEEP]
                print("  %-22s %-6s %s   %.2f A"
                      % (label if tag == "before" else "", tag,
                         "  ".join("%5.3f" % p for p in pens), r_prot + r_lig - TOL))
            thr_after = r_prot + r_after - TOL
            if pair_penalty(r_prot, OLD, 2.0) <= 0.0:
                fails.append("%s/%s: no penalty at 2.0 A before the patch -- the "
                             "demonstration is broken" % (name, dsym))
            if thr_after > 2.30:
                fails.append("%s/%s: after the patch the clash term still reaches out to "
                             "%.2f A, inside the 1.9-2.3 A coordination range"
                             % (name, dsym, thr_after))
            pen_typ = pair_penalty(r_prot, r_after, TYPICAL[dsym])
            if pen_typ > 0.0:
                fails.append("%s/%s: penalty %.3f remains at the typical bond length "
                             "%.2f A" % (name, dsym, pen_typ, TYPICAL[dsym]))
        print()

    # --- 5. real ligand files: the radius every atom now gets ------------------------
    for name, metal_sym, sdf, pdb in BASELINES:
        path = os.path.join(LIGDIR, sdf)
        if not os.path.isfile(path):
            print("%s: %s absent -- reporting no per-atom radii" % (name, path))
            continue
        mol = Chem.MolFromMolFile(path, sanitize=False, removeHs=False)
        counts = {}
        for a in mol.GetAtoms():
            counts[a.GetSymbol()] = counts.get(a.GetSymbol(), 0) + 1
        print("%s ligand (%s): %d atoms -- %s" % (name, sdf, mol.GetNumAtoms(),
              ", ".join("%s x%d @ %.3f A" % (s, n, tok_radius(s))
                        for s, n in sorted(counts.items()))))
        conf = mol.GetConformer() if mol.GetNumConformers() else None
        if conf is not None and mol.GetNumBonds():
            tot_b = tot_a = worst_a = 0.0
            import math
            for b in mol.GetBonds():
                i, j = b.GetBeginAtom(), b.GetEndAtom()
                pi, pj = conf.GetAtomPosition(i.GetIdx()), conf.GetAtomPosition(j.GetIdx())
                d = math.dist((pi.x, pi.y, pi.z), (pj.x, pj.y, pj.z))
                tot_b += max(0.0, OLD + OLD - TOL - d)
                pen_a = max(0.0, tok_radius(i.GetSymbol()) + tok_radius(j.GetSymbol()) - TOL - d)
                tot_a += pen_a
                worst_a = max(worst_a, pen_a)
            print("  bonded intra-ligand pairs (%d bonds, all already penalised by this "
                  "term): total %.2f A before -> %.2f A after, worst single pair %.2f A"
                  % (mol.GetNumBonds(), tot_b, tot_a, worst_a))
        d, el = nearest_donor(pdb, metal_sym) if os.path.isfile(pdb) else (None, None)
        if d is None:
            print("  baseline design %s: not present, nearest donor NOT measured" % pdb)
        else:
            print("  baseline design: nearest protein %s is %.2f A from %s -> clash "
                  "penalty there %.3f before, %.3f after"
                  % (el, d, metal_sym, pair_penalty(ec.van_der_waals_radius[el], OLD, d),
                     pair_penalty(ec.van_der_waals_radius[el], tok_radius(metal_sym), d)))
        print()

    if fails:
        print("FAILURES (%d):" % len(fails))
        for f in fails:
            print("  -", f)
        return 1
    print("LIGAND RADIUS TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
