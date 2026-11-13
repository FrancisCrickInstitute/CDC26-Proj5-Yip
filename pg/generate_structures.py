#!/usr/bin/env python3
"""Generate protein binders around Tier A organometallic cofactors, and score them.

This is the USE CASE the pipeline exists for, and the first thing here that samples rather
than scoring denoising losses: given an organometallic ligand and a target chain length,
design a protein that binds it. The ligand is held as the design target; the protein is
generated from noise over the shipped 100-step schedule (`FlowMatching.sample`).

Paired across checkpoints: the RNG is reseeded per (ligand, sample) immediately before
sampling, and every checkpoint is handed the identical batch, so two models start from the
same noise and differences are attributable to weights rather than to the draw.

Scored with the archive's own `evaluate_generated_complex`, which was shipped unused:
  ligand_heavy_rmsd_A / organometallic_core_rmsd_A
      How far the generated ligand sits from its reference conformer after Kabsch alignment.
      With preserve_core=True the rigid core is projected onto the reference each step, so a
      small core RMSD is partly imposed by construction, NOT purely learned. Reported, but
      it is not evidence of learning on its own.
  pocket_residues_within_6A
      How much protein the model actually wrapped around the ligand. 0 means it generated a
      chain that ignores the cofactor -- the clearest failure mode for this task.
  severe_intermolecular_clashes
      Protein atoms driven into the ligand. Counts physical impossibility.
  metals[].coordination_number / donor atoms
      Whether the metal ended up with a plausible coordination shell from protein donors.

Caveat stated up front: Stage 2 is ~2.8 epochs in, and its global-structure metrics
(smoothLDDT, FAPE) are DEGRADING on B/C/D validation. A fine-tuned checkpoint producing
worse-looking structures than the untuned baseline is a plausible outcome here, not a bug.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch


def seed_all(s: int) -> None:
    random.seed(s)
    np.random.seed(s % (2**32))
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def load_weights(module, path: Path) -> str:
    """Accept the three checkpoint formats in this project; detect by content, not filename."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    tgt = module.fm.state_dict()
    if isinstance(obj, dict) and "state_dict" in obj:
        sd = {k[len("fm."):]: v for k, v in obj["state_dict"].items() if k.startswith("fm.")}
        module.fm.load_state_dict(sd, strict=True)
        return f"lightning ckpt (global_step={obj.get('global_step')})"
    key = next(k for k in tgt if k.endswith("linear_pair_z.weight"))
    if key in obj and obj[key].shape == tgt[key].shape:
        module.fm.load_state_dict(obj, strict=True)
        return "organometallic-shaped state dict"
    module.load_pretrained_organic_checkpoint(str(path))
    return "raw upstream checkpoint via weight surgery (new columns zero)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--atomflow-root", required=True)
    ap.add_argument("--tierA-dir", required=True)
    ap.add_argument("--model", action="append", required=True, help="LABEL=PATH, repeatable")
    ap.add_argument("--site", action="append", required=True,
                    help="Tier A site id, repeatable (ligand taken from its ligand.sdf)")
    ap.add_argument("--length", type=int, default=100, help="residues to design")
    ap.add_argument("--samples", type=int, default=1, help="designs per (model, site)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--keep-traj", action="store_true",
                    help="also write the full 100-frame denoising trajectory (large)")
    args = ap.parse_args()

    root = Path(args.atomflow_root).resolve()
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "atomflow"))

    from train_organometallic import build_base_config, OrganometallicAtomFlowModule
    from app import load_data
    from atomflow_utils import get_generation_pdb
    from eval.organometallic_metrics import evaluate_generated_complex
    from entity import entity_constants as ec

    cfg = build_base_config()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir)
    (out / "pdb").mkdir(parents=True, exist_ok=True)
    tdir = Path(args.tierA_dir)

    index = {r["name"]: r for r in json.loads((tdir / "tierA_test.json").read_text())}
    index.update({r["name"]: r for r in json.loads((tdir / "tierA_val.json").read_text())})
    sites = []
    for s in args.site:
        if s not in index:
            raise SystemExit(f"site {s} not in tierA_test/val index")
        sites.append(index[s])

    models = []
    for spec in args.model:
        label, _, path = spec.partition("=")
        if not path:
            raise SystemExit(f"--model must be LABEL=PATH, got {spec!r}")
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"checkpoint for {label} not found: {p}")
        models.append((label, p))

    print(f"device {dev}; {len(models)} models; {len(sites)} sites; "
          f"length {args.length}; {args.samples} sample(s) each", flush=True)

    results = []
    for label, path in models:
        module = OrganometallicAtomFlowModule(cfg=cfg)
        how = load_weights(module, path)
        module.to(dev).eval()
        print(f"\n[{label}] {path}\n  loaded as: {how}", flush=True)

        for rec in sites:
            lig = tdir / rec["ligand_path"]
            for k in range(args.samples):
                tag = f"{label}__{rec['name']}__s{k}"
                t0 = time.time()
                try:
                    # identical batch + identical noise for every model
                    seed_all(args.seed + 7919 * k)
                    batch = load_data(ligand_input=str(lig), length=args.length,
                                      cfg_obj=cfg, fm=module.fm)
                    is_mol = batch["entity_type"][:, ec.entity_type_order["molecule"]].cpu(
                        ).numpy() > 0.5
                    ref_lig = batch["pseudo_beta"].cpu().numpy()[is_mol]
                    cores = batch["mol_core_group"].cpu().numpy()[is_mol]
                    for key in batch:
                        batch[key] = batch[key][None, ...].to(dev)

                    seed_all(args.seed + 7919 * k)      # noise draw inside sample()
                    with torch.no_grad():
                        res = module.fm.sample(batch)

                    full = res["prot_traj"]
                    final = {"prot_traj": full[:1], "denoise_traj": res["denoise_traj"],
                             "violation": res["violation"]}
                    pdb_str = get_generation_pdb(batch, final)
                    (out / "pdb" / f"{tag}.pdb").write_text(pdb_str)
                    if args.keep_traj:
                        (out / "pdb" / f"{tag}_traj.pdb").write_text(
                            get_generation_pdb(batch, res))

                    m = evaluate_generated_complex(pdb_text=pdb_str, ref_lig_coords=ref_lig,
                                                   core_group_id=cores)
                    m.update(model=label, site=rec["name"], sample=k,
                             comp_id=rec.get("comp_id"), metals_expected=rec.get("metals"),
                             a_subtype=rec.get("a_subtype"),
                             sampler_violation=res["violation"],
                             length=args.length, seconds=round(time.time() - t0, 1),
                             pdb=f"pdb/{tag}.pdb")
                    results.append(m)
                    print(f"  {tag}: valid={m.get('valid')} "
                          f"pocket6A={m.get('pocket_residues_within_6A')} "
                          f"clashes={m.get('severe_intermolecular_clashes')} "
                          f"ligRMSD={m.get('ligand_heavy_rmsd_A')} "
                          f"coreRMSD={m.get('organometallic_core_rmsd_A')} "
                          f"violation={res['violation']:.1f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
                except Exception as e:                           # noqa: BLE001
                    traceback.print_exc()
                    results.append({"model": label, "site": rec["name"], "sample": k,
                                    "valid": False,
                                    "error": f"{type(e).__name__}: {e}"[:300]})
                (out / "metrics.json").write_text(json.dumps(results, indent=1, default=str))
        del module
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (out / "metrics.json").write_text(json.dumps(results, indent=1, default=str))
    ok = sum(1 for r in results if r.get("valid"))
    print(f"\n{ok}/{len(results)} generated and scored -> {out / 'metrics.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
