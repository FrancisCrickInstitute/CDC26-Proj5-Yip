#!/usr/bin/env python
# Unblock metal-containing ligands in AtomFlow's data pipeline (T0: "doesn't crash").
#
# None of these changes alters a tensor dimension, so the released checkpoint stays valid.
# Idempotent; keeps a .orig backup of each file on first application.
#
# P1  molecule_processing.py  bond-type lookup is a bare dict[], so RDKit's DATIVE bond -
#     how the PDB encodes metal-organic links for HEM, HEC, CLA and B12 - raises KeyError.
#     Fixed at the LOOKUP, deliberately not by adding dict entries: molecule_constants.py
#     computes `pair_feat_num = len(bond_types)`, so adding even a key that maps onto slot 0
#     would grow pair_dim from 5 to 6 and invalidate linear_pair_z.weight [128, 5].
#
# P2  molecule_processing.py  mol_make_fape_frame_idx indexes paths[0] where paths is empty
#     for any atom with fewer than two graph-reachable neighbours - every bare metal ion and
#     every multi-fragment SMILES (Mg-ATP, Zn-aqua). Emits a self-triple sentinel instead.
#
# P3  gm/flow/utils.py  make_mol_rigid must not build a frame from the sentinel.
#     Rigid.from_3_points keeps its epsilon INSIDE the square root, so coincident points
#     yield a rank-deficient ZERO rotation - not a NaN, not an error - which would propagate
#     silently into every FAPE term. Sentinel tokens are dropped from the molecule mask so
#     they keep the identity rotation data_transforms.py already assigns to single-atom
#     groups. Only reached via calculate_loss, i.e. it matters once training starts.
#
# P4  data_pipeline.py  the molecule branch did `print(e); pass`, making every ligand
#     failure look like the same opaque NoneType error downstream. Now names the path, the
#     exception type and the traceback.
import os, shutil, sys

MARK = "PATCHED-METAL"

P1_OLD = "        edge_type = bond_types[bond.GetBondType()]"
P1_NEW = (
    "        # PATCHED-METAL: total lookup. RDKit DATIVE (HEM/HEC/CLA/B12) and any future\n"
    "        # bond type fall back to slot 0 (UNSPECIFIED). Do NOT add keys to bond_types:\n"
    "        # pair_feat_num = len(bond_types) would grow pair_dim beyond the checkpoint.\n"
    "        edge_type = bond_types.get(bond.GetBondType(), 0)"
)

P2_OLD = "        fape_frame_idx.append(list(rank2id[x] for x in paths[0]))"
P2_NEW = (
    "        if not paths:\n"
    "            # PATCHED-METAL: fewer than two graph-reachable neighbours (bare metal\n"
    "            # ion, single-atom fragment) means no (u,x,v) triplet exists. Emit a\n"
    "            # self-triple sentinel rather than raising IndexError; make_mol_rigid\n"
    "            # detects it and leaves the token on its identity rotation.\n"
    "            fape_frame_idx.append([idx, idx, idx])\n"
    "            continue\n"
    "        fape_frame_idx.append(list(rank2id[x] for x in paths[0]))"
)

P3_OLD = "    final_rigid4x4 = rigids4x4 * (1 - mol_mask[..., None, None]) + pseudo_rigid4x4 * mol_mask[..., None, None]"
P3_NEW = (
    "    # PATCHED-METAL: a self-triple sentinel [i,i,i] marks a token with no valid frame.\n"
    "    # Rigid.from_3_points puts its epsilon inside the sqrt, so coincident points give a\n"
    "    # rank-deficient ZERO rotation - not a NaN and not an error - which would propagate\n"
    "    # silently into every FAPE term. Drop those tokens from the molecule mask.\n"
    "    degenerate = (fape_frame_idx[..., 0] == fape_frame_idx[..., 1]) & (\n"
    "        fape_frame_idx[..., 1] == fape_frame_idx[..., 2])\n"
    "    mol_mask = mol_mask * (~degenerate).to(mol_mask.dtype)\n"
    "    final_rigid4x4 = rigids4x4 * (1 - mol_mask[..., None, None]) + pseudo_rigid4x4 * mol_mask[..., None, None]"
)

P4_OLD = (
    "                    except Exception as e:\n"
    "                        print(e)\n"
    "                        pass"
)
P4_NEW = (
    "                    except Exception as e:\n"
    "                        # PATCHED-METAL: name the failure. The bare print made every\n"
    "                        # ligand failure surface as the same opaque NoneType error.\n"
    "                        import traceback\n"
    "                        print(f\"[molecule] FAILED path={possible_path!r} \"\n"
    "                              f\"{type(e).__name__}: {e}\")\n"
    "                        traceback.print_exc()\n"
    "                        pass"
)

PATCHES = [
    ("entity/molecule_processing.py", [(P1_OLD, P1_NEW), (P2_OLD, P2_NEW)]),
    ("gm/flow/utils.py",              [(P3_OLD, P3_NEW)]),
    ("data/data_pipeline.py",         [(P4_OLD, P4_NEW)]),
]


def main(af_root):
    base = os.path.join(af_root, "atomflow")
    changed = 0
    for rel, edits in PATCHES:
        path = os.path.join(base, rel)
        if not os.path.isfile(path):
            print("MISSING: " + path, file=sys.stderr)
            return 2
        src = open(path).read()
        if MARK in src:
            print("already patched: " + rel)
            continue
        for old, new in edits:
            n = src.count(old)
            if n != 1:
                print(f"NEEDLE x{n} (want 1) in {rel} -- refusing to guess:\n  {old[:70]}",
                      file=sys.stderr)
                return 3
            src = src.replace(old, new)
        if not os.path.exists(path + ".orig"):
            shutil.copy2(path, path + ".orig")
        open(path, "w").write(src)
        changed += 1
        print("patched: " + rel)
    for root, dirs, files in os.walk(base):
        if os.path.basename(root) == "__pycache__":
            shutil.rmtree(root, ignore_errors=True)
    print(f"done; {changed} file(s) changed")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
