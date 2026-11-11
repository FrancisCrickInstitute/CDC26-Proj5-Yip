#!/usr/bin/env python
"""Self-test for the m4 metal checks, using synthetic fixtures with KNOWN geometry.

Metals still crash AtomFlow's data pipeline, so no real metal-containing design exists to
test against yet. These fixtures are test scaffolding, not results: they only verify that
the checker classifies a geometry it is given correctly.
"""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pipeline.m4_test import critique
from pipeline.contracts import Item

ATOM = ("{tag:<6}{ser:>5}  {name:<3}{res:>4} {ch}{seq:>4}    "
        "{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2}\n")


def write_pdb(path, protein_atoms, ligand_atoms):
    with open(path, "w") as fh:
        fh.write("MODEL     0\n")
        n = 0
        for (name, res, seq, xyz, el) in protein_atoms:
            n += 1
            fh.write(ATOM.format(tag="ATOM", ser=n, name=name, res=res, ch="A", seq=seq,
                                 x=xyz[0], y=xyz[1], z=xyz[2], el=el))
        for (name, xyz, el) in ligand_atoms:
            n += 1
            fh.write(ATOM.format(tag="HETATM", ser=n, name=name, res="LIG", ch="B", seq=1,
                                 x=xyz[0], y=xyz[1], z=xyz[2], el=el))


def get(c, needle):
    return [k for k in c.checks if needle in k["name"]]


def main():
    tmp = tempfile.mkdtemp()
    fails = []

    # ---- fixture 1: Zn coordinated by THREE protein N at 2.05 A (zinc-finger-like) ----
    # Zn-N covalent sum = 1.22 + 0.71 = 1.93 A, tolerance +/-0.45 -> 2.05 is "bonded".
    p1 = os.path.join(tmp, "ZN_protein.pdb")
    prot = []
    for i, d in enumerate([(2.05, 0, 0), (0, 2.05, 0), (0, 0, 2.05)]):
        prot += [("N", "HIS", i, d, "N"),
                 ("CA", "HIS", i, (d[0] + 3.8 * (i == 0), d[1] + 3.8 * (i == 1),
                                   d[2] + 3.8 * (i == 2)), "C")]
    write_pdb(p1, prot, [("ZN", (0.0, 0.0, 0.0), "ZN"),
                         ("C0", (0.0, 0.0, 4.5), "C")])

    c = critique(p1, item=None)
    env = get(c, "_environment")[0]
    print("F1 ungraded :", env["status"], env["value"])
    if env["status"] != "info":
        fails.append("no-Item should give info, got " + env["status"])
    if env["value"] != "protein":
        fails.append("expected mode 'protein', got " + str(env["value"]))

    it_prot = Item(item_id="t", source="finetune", split="val", comp_id="ZZZ",
                   has_metal=True, metals=["ZN"], n_metal_atoms=1, tier="C",
                   metal_protein_contacts=3, min_metal_protein_dist=2.05)
    c = critique(p1, item=it_prot)
    env = get(c, "_environment")[0]
    print("F1 as protein-site :", env["status"], env["value"], "| cn",
          get(c, "_coordination_number")[0]["value"])
    if env["status"] != "pass":
        fails.append("protein-coordinated site graded " + env["status"] + ", want pass")

    it_organo = Item(item_id="t", source="finetune", split="val", comp_id="ZZZ",
                     has_metal=True, metals=["ZN"], n_metal_atoms=1, tier="A",
                     a_subtype="transition_metal_organometallic",
                     metal_protein_contacts=0, min_metal_protein_dist=5.0)
    c = critique(p1, item=it_organo)
    env = get(c, "_environment")[0]
    print("F1 as organometallic:", env["status"], env["value"], "(fail is CORRECT here)")
    if env["status"] != "fail":
        fails.append("protein-coordinated geometry vs organometallic expectation "
                     "should fail, got " + env["status"])

    # ---- fixture 2: Ru bonded to its own ligand C, protein far away (organometallic) ----
    # Ru-C covalent sum = 1.46 + 0.76 = 2.22 A.
    p2 = os.path.join(tmp, "RU_organo.pdb")
    prot2 = [("N", "ALA", i, (10.0 + i, 0.0, 0.0), "N") for i in range(3)]
    prot2 += [("CA", "ALA", i, (10.0 + i, 1.0, 0.0), "C") for i in range(3)]
    write_pdb(p2, prot2, [("RU", (0.0, 0.0, 0.0), "RU"),
                          ("C0", (2.20, 0.0, 0.0), "C"),
                          ("C1", (0.0, 2.20, 0.0), "C"),
                          ("C2", (0.0, 0.0, 2.20), "C")])
    c = critique(p2, item=it_organo)
    env = get(c, "_environment")[0]
    print("F2 organometallic   :", env["status"], env["value"], "| cn",
          get(c, "_coordination_number")[0]["value"])
    if env["status"] != "pass" or env["value"] != "ligand":
        fails.append("ligand-coordinated organometallic graded " + env["status"] +
                     "/" + str(env["value"]) + ", want pass/ligand")

    # ---- fixture 3: metal floating free -> uncoordinated ----
    p3 = os.path.join(tmp, "ZN_free.pdb")
    write_pdb(p3, prot2, [("ZN", (0.0, 0.0, 0.0), "ZN"), ("C0", (6.0, 0.0, 0.0), "C")])
    c = critique(p3, item=it_prot)
    env = get(c, "_environment")[0]
    print("F3 uncoordinated    :", env["status"], env["value"])
    if env["value"] != "uncoordinated" or env["status"] != "fail":
        fails.append("free metal should be fail/uncoordinated, got " +
                     env["status"] + "/" + str(env["value"]))

    # ---- fixture 4: per-element window, Hg is NOT judged by a Zn window ----
    # Hg-S covalent sum = 1.32 + 1.05 = 2.37 A: correct for Hg, far outside a Zn window.
    p4 = os.path.join(tmp, "HG.pdb")
    prot4 = [("SG", "CYS", i, d, "S") for i, d in
             enumerate([(2.37, 0, 0), (0, 2.37, 0)])]
    prot4 += [("CA", "CYS", i, (d[0], d[1] + 1.8, d[2])) + ("C",) for i, d in
              enumerate([(2.37, 0, 0), (0, 2.37, 0)])]
    write_pdb(p4, prot4, [("HG", (0.0, 0.0, 0.0), "HG"), ("C0", (0, 0, 5.0), "C")])
    c = critique(p4, item=Item(item_id="t", source="finetune", split="val", comp_id="ZZZ",
                               has_metal=True, metals=["HG"], n_metal_atoms=1, tier="A",
                               a_subtype="organo_main_group_Hg_Sn_Pb",
                               metal_protein_contacts=2, min_metal_protein_dist=2.37))
    nd = get(c, "_nearest_protein_donor")[0]
    print("F4 Hg-S 2.37 A      :", nd["status"], nd["value"], "| expected", nd["expected"])
    if nd["status"] != "pass":
        fails.append("Hg-S at its covalent sum graded " + nd["status"] + ", want pass")

    print()
    if fails:
        print("FAILURES:")
        for f in fails:
            print("  -", f)
        return 1
    print("ALL METAL CHECK TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
