#!/usr/bin/env python
"""Element-specific radii for LIGAND atoms in the steric clash term; metals go ionic.

The bug this fixes. In AtomFlow's calculate_loss (gm/flow/flow.py) every atom's clash
radius is looked up by the FIRST LETTER of its atom name. Every ligand atom carries the
single atom type "*MolAtom", and entity/molecule_constants.py maps "*" to one placeholder
value of 1.5 A -- so a zinc ion, a porphyrin carbon and a ligand sulfur are all 1.5 A.
With the shipped clash_overlap_tolerance of 0.5 A, a ligand atom and a protein backbone N
(1.55 A) are therefore penalised at any separation below 1.5 + 1.55 - 0.5 = 2.55 A, and
against a carbonyl O (1.52 A) below 2.52 A. Real metal-donor coordination is 1.9-2.3 A,
so the term reads every genuinely coordinated site as a steric clash and pushes the
protein donors away from the metal.

What this patch does, in three marker-delimited blocks:

  1. entity/molecule_constants.py gains `token_radius`, one radius per molecule token
     (token_names[i] is element Z = i+1). Metals take their IONIC radius, mirrored from
     infrastructure/pipeline/metal_features.py METAL_TABLE at patch time; every other
     element takes RDKit's van der Waals radius; the unknown-atom token keeps 1.5 A.
  2. entity/entity_constants.py gains `token_radius` for the full token vocabulary
     (protein tokens 0.0 - they are never read, protein radii still come from the
     per-atom-type table).
  3. gm/flow/flow.py overrides the ligand rows of atom14_atom_radius with that per-token
     radius, via torch.where over the same [..., N, 14] tensor.

NO TENSOR DIMENSION CHANGES. The released checkpoint stays valid: this touches only the
loss, not a weight, an input width, or a feature count. Nothing here is read during
sampling except in flow.py's post-loop `violation = self.calculate_loss(...)`, whose
value is discarded, so generated coordinates cannot move.

Idempotent: each anchor must match exactly once or the script refuses to run, and each
block is wrapped in BEGIN/END markers so --revert restores the original byte for byte.

Usage:  python 07_patch_ligand_radii.py <path-to-AtomFlow>   [--revert]
"""
import ast, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
BEGIN = "# --- BEGIN metal-aware ligand radii (07_patch_ligand_radii.py) ---"
END = "# --- END metal-aware ligand radii ---"

MC_ANCHOR = 'van_der_waals_radius = {\n    "*": 1.5\n}\n'
EC_ANCHOR = "van_der_waals_radius = rc.van_der_waals_radius | mc.van_der_waals_radius\n"
FL_ANCHOR = (
    '        atom14_atom_radius = (\n'
    '            batch["atom14_atom_exists"]\n'
    '            * atomtype_radius[batch["residx_atom14_to_atomFull"]]\n'
    '        )\n'
)


def metal_radius_literal():
    """Mirror METAL_TABLE's ionic radii into a plain dict literal, 4 per line."""
    sys.path.insert(0, HERE)
    from pipeline.metal_features import METAL_TABLE
    items = sorted(METAL_TABLE.items())
    out = ["metal_ionic_radius_A = {   # Shannon effective CN-6 radii, from METAL_TABLE"]
    for i in range(0, len(items), 4):
        out.append("    " + " ".join('"%s": %.3f,' % (el, row[4])
                                     for el, row in items[i:i + 4]))
    out.append("}")
    return "\n".join(out), len(items)


MC_BODY_HEAD = """# The dict above is ONE placeholder for every ligand atom: all ligand atoms share the
# atom type "*MolAtom", so the first-letter lookup in the clash loss hands all of them
# 1.5 A. That is wrong in both directions -- ligand C (1.70 A) and S (1.80 A) are larger,
# and a coordinated metal ion sits far INSIDE any van der Waals contact distance, since
# metal-donor bonds are 1.9-2.3 A. Metals therefore take their IONIC radius here.
#
# The ionic radii are mirrored from infrastructure/pipeline/metal_features.py METAL_TABLE
# at patch time; tests/test_ligand_radii.py asserts the two have not drifted apart.
"""

MC_BODY_TAIL = """
mol_unk_radius = 1.5     # the "*UNKMolAtom" token has no element: keep the placeholder


def _element_radius(z):
    sym = pt.GetElementSymbol(z).upper()
    if sym in metal_ionic_radius_A:
        return metal_ionic_radius_A[sym]
    r = pt.GetRvdw(z)
    return r if r > 0.0 else mol_unk_radius


# token_radius[i] is the radius of token_names[i]: element Z = i + 1 for the first 118
# entries, then the unknown-atom token. Same length and order as token_names.
token_radius = [_element_radius(z) for z in range(1, 119)] + [mol_unk_radius]
assert len(token_radius) == len(token_names)
"""

EC_BODY = """# Per-TOKEN radius, aligned with token_types = rc.resnames + mc.token_names. Protein
# tokens carry 0.0 deliberately: protein radii still come from the per-atom-type table
# above via residx_atom14_to_atomFull, and this array is only read where the token is a
# molecule token.
token_radius = [0.0] * len(rc.resnames) + list(mc.token_radius)
assert len(token_radius) == token_type_num
"""

FL_BODY = """        # Every ligand atom shares the atom type "*MolAtom", so the lookup above gave
        # all of them the same 1.5 A placeholder. Replace it with a per-element radius
        # taken per TOKEN (for molecule tokens token_type encodes the atomic number);
        # metals carry their ionic radius, because a coordinated metal sits well inside
        # its van der Waals contact distance. No tensor dimension changes: this is a
        # torch.where over the same [..., N, 14] tensor, under the same existence mask.
        token_radius = atom14_atom_radius.new_tensor(ec.token_radius)
        lig_radius = token_radius[batch["token_type"].long()][..., None].expand_as(
            atom14_atom_radius)
        atom14_atom_radius = torch.where(
            is_mol[..., None].bool().expand_as(atom14_atom_radius),
            lig_radius * batch["atom14_atom_exists"],
            atom14_atom_radius,
        )
"""


def edits():
    literal, n_metals = metal_radius_literal()
    mc_body = MC_BODY_HEAD + literal + MC_BODY_TAIL
    return [
        ("molecule_constants: per-element token radii",
         "atomflow/entity/molecule_constants.py", MC_ANCHOR, mc_body, ""),
        ("entity_constants: token_radius over the full vocabulary",
         "atomflow/entity/entity_constants.py", EC_ANCHOR, EC_BODY, ""),
        ("flow.calculate_loss: ligand clash radii",
         "atomflow/gm/flow/flow.py", FL_ANCHOR, FL_BODY, "        "),
    ], n_metals


def block(body, indent):
    return "%s%s\n%s%s%s\n" % (indent, BEGIN, body, indent, END)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    revert = "--revert" in sys.argv
    root = args[0] if args else "."
    edit_list, n_metals = edits()
    applied, already, touched = [], [], []
    for label, rel, anchor, body, indent in edit_list:
        path = os.path.join(root, rel)
        src = open(path).read()
        mark_begin, mark_end = indent + BEGIN, indent + END
        present = src.count(mark_begin)
        if present > 1 or src.count(mark_end) > 1:
            raise SystemExit("%s: %d BEGIN / %d END markers in %s. Refusing to guess."
                             % (label, present, src.count(mark_end), path))
        if revert:
            if present == 0:
                already.append(label)
                continue
            i = src.index(mark_begin)
            j = src.index(mark_end) + len(mark_end) + 1
            src = src[:i] + src[j:]
        else:
            if present == 1:
                already.append(label)
                continue
            n = src.count(anchor)
            if n != 1:
                raise SystemExit("%s: expected exactly 1 match of the anchor, found %d. "
                                 "Refusing to guess -- %s is not the expected revision."
                                 % (label, n, path))
            src = src.replace(anchor, anchor + block(body, indent))
        ast.parse(src)          # never write a file that does not parse
        open(path, "w").write(src)
        applied.append(label)
        touched.append(path)
    print("%s: %s" % ("reverted" if revert else "patched", applied or "nothing"))
    print("already in target state: %s" % (already or "none"))
    if not revert:
        print("metal ionic radii mirrored from METAL_TABLE: %d elements" % n_metals)
        for path in touched:
            src = open(path).read()
            assert src.count(BEGIN) == 1 and src.count(END) == 1, path
        fl = open(os.path.join(root, "atomflow/gm/flow/flow.py")).read()
        i_base = fl.find('* atomtype_radius[batch["residx_atom14_to_atomFull"]]')
        i_over = fl.find("lig_radius = token_radius[")
        i_use = fl.find("between_residue_clashes = utils.between_residue_clash_loss(")
        assert 0 < i_base < i_over < i_use, \
            "override is not between the base lookup and the clash call"
        print("verified: override sits after the base lookup and before the clash loss")
    return 0


if __name__ == "__main__":
    sys.exit(main())
