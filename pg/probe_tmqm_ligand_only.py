#!/usr/bin/env python3
"""Can the organometallic AtomFlow pipeline consume a tmQM complex with NO protein?

Stage 1 trains only the new organometallic input columns on isolated tmQM complexes, with
the pair and core stacks frozen. That only works if the data and feature pipelines tolerate
an entity list containing a single `molecule` entity -- the trainer's own dataset class
hard-requires `rec["protein_pdb"]`, so this is not something the existing code proves.

This probe answers three things, in order, and stops at the first failure:
  1. does `AllAtomDataPipeline.process_data` accept a molecule-only entity list?
  2. does `make_complex_feature` build a complex from it?
  3. does `AllAtomFeaturePipeline.process_features` produce usable tensors,
     and is the metal actually perceived (coordination edges present)?

It deliberately lives OUTSIDE the extracted archive and takes the archive root as an
argument, so nothing here is imported from the untrusted tree's working directory.
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import numpy as np

#: widths BEFORE the organometallic weight surgery (weight_surgery.py: extra_feat 80 -> 100,
#: pair_feat 5 -> 9). Columns at or above these indices are the new, zero-initialised ones.
BASE_EXTRA = 80
BASE_PAIR = 5


def write_xyz(path: Path, elements, coords, comment: str = "") -> None:
    xyz = np.asarray(coords, dtype=float).reshape(-1, 3)
    assert len(xyz) == len(elements), (len(xyz), len(elements))
    lines = [str(len(elements)), comment]
    for e, (x, y, z) in zip(elements, xyz):
        lines.append(f"{e:<3s} {x:12.6f} {y:12.6f} {z:12.6f}")
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atomflow-root", required=True,
                    help="…/AtomFlow (the dir holding app.py and atomflow/)")
    ap.add_argument("--index", required=True,
                    help="tmqm_train.json / tmqm_val.json written by tmqm_export.py")
    ap.add_argument("--n", type=int, default=3, help="how many tmQM complexes to try")
    args = ap.parse_args()

    root = Path(args.atomflow_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "atomflow"))

    # The .xyz files already exist (tmqm_export.py, pg env); this env has no pyarrow, which
    # is exactly why export and pipeline are separate steps.
    import json
    index_path = Path(args.index).resolve()
    work = index_path.parent
    tbl = json.loads(index_path.read_text())[:args.n]
    print(f"loaded {len(tbl)} records from {index_path}", flush=True)

    from train_organometallic import build_base_config            # noqa: E402
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature  # noqa: E402
    from data.feature_pipeline import AllAtomFeaturePipeline      # noqa: E402

    cfg = build_base_config()
    dp = AllAtomDataPipeline()
    fp = AllAtomFeaturePipeline(config=cfg.get("data"))

    n_ok = 0
    for rec in tbl:
        name = rec["name"]
        print(f"\n=== {name}: metal={rec['metal']} n_atoms={rec['n_atoms']} "
              f"q={rec['charge']} spin={rec['spin']}", flush=True)
        try:
            current = {
                "entities": [{"type": "molecule", "path": [rec["ligand_path"]]}],
                "is_distillation": False,
                "resolution": 1.5,
            }
            efl = dp.process_data(name=name, current_data=current,
                                  data_dir=str(work), mode="eval")
            if efl is None:
                print("  FAIL: process_data returned None")
                continue
            print(f"  [1] process_data OK: {len(efl)} entity feature dict(s), "
                  f"{sum(len(e['target_feat']) for e in efl)} tokens")

            cx = make_complex_feature(entity_feat_list=efl,
                                      auto_perceive_prot_metal_coord=True)
            print(f"  [2] make_complex_feature OK: extra_feat {cx['extra_feat'].shape} "
                  f"pair_feat {cx['pair_feat'].shape} edges {cx['edges'].shape}")

            feats = fp.process_features(cx, "eval")
            shapes = {k: tuple(v.shape) for k, v in list(feats.items())[:6]
                      if hasattr(v, "shape")}
            print(f"  [3] process_features OK: {shapes}")

            # Is the organometallic content actually represented? This is the question that
            # decides whether Stage 1 can learn anything: the surgery adds 20 NEW extra_feat
            # columns and 4 NEW pair_feat channels, all zero-initialised. If the data
            # pipeline never populates them, Stage 1 trains on constant zero input and the
            # new weights receive no gradient -- a silent no-op.
            edges = np.asarray(cx["edges"])
            per_edge = edges.reshape(-1, edges.shape[-1]).sum(0)
            print(f"      edge channels populated: "
                  f"{[int(i) for i, v in enumerate(per_edge) if v > 0]} of {edges.shape[-1]}")

            ef = np.asarray(cx["extra_feat"])
            nz = np.flatnonzero((ef != 0).any(0))
            base, new = nz[nz < BASE_EXTRA], nz[nz >= BASE_EXTRA]
            print(f"      extra_feat nonzero: {len(nz)}/{ef.shape[-1]} "
                  f"(base<{BASE_EXTRA}: {len(base)}, NEW>={BASE_EXTRA}: {len(new)} "
                  f"-> {new.tolist()})")

            pf = np.asarray(cx["pair_feat"])
            pnz = np.flatnonzero((pf != 0).any((0, 1)))
            pnew = pnz[pnz >= BASE_PAIR]
            print(f"      pair_feat nonzero channels: {pnz.tolist()} "
                  f"(NEW>={BASE_PAIR}: {pnew.tolist()})")
            if len(new) == 0 and len(pnew) == 0:
                print("      *** WARNING: no NEW organometallic channel is populated; "
                      "Stage 1 would have nothing to learn from this complex")
            n_ok += 1
        except Exception:
            print("  FAIL:")
            traceback.print_exc(limit=6)

    print(f"\n=== {n_ok}/{len(tbl)} tmQM complexes passed the ligand-only path", flush=True)
    return 0 if n_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
