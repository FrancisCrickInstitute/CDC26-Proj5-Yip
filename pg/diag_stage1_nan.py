#!/usr/bin/env python3
"""Where does the Stage 1 NaN come from? One forward + loss on one tmQM complex.

The smoke run reported train/loss, train/fape and train/coord_fape all NaN from step 1.
Already ruled out by measurement: the input features are clean (100% valid fape_frame_idx,
finite pseudo_beta), and coord_fape is guarded against the no-metal case. So the NaN is
produced inside the forward pass or the loss, on ligand-only input.

This walks the same path as train_organometallic._step but with no optimiser, checking for
NaN after every stage so the first one to go bad is named rather than guessed at.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


def bad(t):
    if not torch.is_tensor(t):
        return False
    return bool((~torch.isfinite(t)).any())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--index", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--no-surgery", action="store_true",
                    help="skip the checkpoint load, so a NaN cannot be blamed on it")
    args = ap.parse_args()

    root = Path(args.atomflow_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "atomflow"))

    from train_organometallic import (build_base_config, collate_organometallic_batch,
                                      OrganometallicAtomFlowModule)
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline

    cfg = build_base_config()
    dp, fp = AllAtomDataPipeline(), AllAtomFeaturePipeline(config=cfg.get("data"))
    data_dir = Path(args.data_dir)
    recs = json.loads(Path(args.index).read_text())[:args.n]

    module = OrganometallicAtomFlowModule(cfg=cfg, lr=1e-4)
    if not args.no_surgery:
        module.load_pretrained_organic_checkpoint(args.init_ckpt)
    module.eval()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    module.to(dev)

    for rec in recs:
        cur = {"entities": [{"type": "molecule", "path": [rec["ligand_path"]]}],
               "is_distillation": False, "resolution": 1.5}
        efl = dp.process_data(name=rec["name"], current_data=cur,
                              data_dir=str(data_dir), mode="train")
        cx = make_complex_feature(entity_feat_list=efl, auto_perceive_prot_metal_coord=False)
        feats = fp.process_features(cx, "train")
        batch = collate_organometallic_batch([feats])
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}

        print(f"\n=== {rec['name']} ({rec.get('metal','?')}) ===", flush=True)
        pre = [k for k, v in batch.items() if bad(v)]
        print(f"  non-finite BEFORE postprocess: {pre or 'none'}")

        bsz = batch["token_type"].shape[0]
        t = torch.full((bsz,), 0.5, device=dev)          # fixed t, so runs are comparable
        batch = module.fm.data_postprocess(batch, 0, "train", t=t)
        post = [k for k, v in batch.items() if bad(v)]
        print(f"  non-finite AFTER  postprocess: {post or 'none'}")

        with torch.no_grad():
            out = module.model(batch)
        obad = [k for k, v in out.items() if bad(v)]
        print(f"  non-finite in model output   : {obad or 'none'}")

        with torch.no_grad():
            losses = module.fm.calculate_training_loss(batch, out)
        for k, v in losses.items():
            if torch.is_tensor(v) and v.numel() == 1:
                flag = "  <-- NaN/Inf" if bad(v) else ""
                print(f"    {k:22s} {v.item():12.5f}{flag}")
            elif torch.is_tensor(v):
                print(f"    {k:22s} tensor{tuple(v.shape)}"
                      f"{'  <-- NaN/Inf' if bad(v) else ''}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
