"""Can the model memorise ten real structures?

This is the test that separates "the plumbing runs" from "the model learns geometry".
Ten fixed complexes, trained on repeatedly. If the error does not collapse here, the
problem is in the loss, the frames or the parameterisation -- not model capacity or data
scale, and no amount of GPU time on the full set will fix it.

Design choices that make the result readable:
  * Deterministic evaluation. The training loss is an expectation over random t and random
    noise, which is far too noisy to read a trend from. Evaluation uses a FIXED set of
    (t, noise) draws, so every point in the curve is comparable.
  * A null baseline. The model is zero-initialised, so at step 0 it returns its input
    unchanged. Any "improvement" that merely matches that baseline is not learning.
    The baseline is recomputed on the same fixed draws.
  * Aligned RMSD in Angstrom as the headline, not FAPE. FAPE saturates and is hard to
    interpret; RMSD after Kabsch alignment is a physical number.
  * Reported per timestep. At t = 0.9 the input is already close to the answer (an easy
    denoising step); at t = 0.1 it is nearly pure noise (hard generation). A model that
    only solves high t is doing something quite different from one that solves low t.

  python pg/overfit.py [--steps N] [--n-items 10] [--source pdbbind]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from atomflow import features as F                                    # noqa: E402
from atomflow.data import ComplexDataset, collate                     # noqa: E402
from atomflow.flow import (compute_loss, interpolate, resolve_frames,  # noqa: E402
                           sample_prior, true_token_frames, fape_terms)
from atomflow.geometry import centre, kabsch_align                    # noqa: E402
from atomflow.model import build_model                                # noqa: E402

EVAL_TS = [0.1, 0.3, 0.5, 0.7, 0.9]


def make_eval_draws(items, device, seed: int = 4242):
    """One fixed (x0 noise) per item per timestep, so evaluation is fully deterministic."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    draws = []
    for b in items:
        mask = b["mask"].to(device)
        x1 = centre(b["pos"].to(device), mask)
        per_t = {}
        for t_val in EVAL_TS:
            noise = torch.randn(x1.shape, generator=g).to(device) * 10.0
            noise = centre(noise, mask)
            per_t[t_val] = noise
        draws.append((x1, mask, per_t))
    return draws


@torch.no_grad()
def evaluate(model, items, draws, device, use_model: bool = True):
    """Aligned RMSD (A) between prediction and truth, per timestep, averaged over items.

    use_model=False gives the null baseline: predict the noisy input unchanged.
    """
    was_training = model.training
    model.eval()
    out = {t: [] for t in EVAL_TS}
    for b, (x1, mask, per_t) in zip(items, draws):
        bt = {k: v.to(device) for k, v in b.items()}
        for t_val in EVAL_TS:
            t = torch.full((x1.shape[0],), t_val, device=device)
            xt = interpolate(x1, per_t[t_val], t, mask)
            if use_model:
                pred = model(xt, t, bt["token_feat"], bt["pair_feat"], mask,
                             bt["triplets"], bt["is_ligand"])["positions"].float()
            else:
                pred = xt
            aligned = kabsch_align(pred, x1, mask)
            n = mask.sum().clamp(min=1.0)
            rmsd = torch.sqrt((((aligned - x1) ** 2).sum(-1) * mask).sum() / n)
            out[t_val].append(rmsd.item())
    if was_training:
        model.train()
    return {t: float(np.mean(v)) for t, v in out.items()}


def fmt(d):
    return "  ".join(f"t={t}:{v:6.2f}" for t, v in d.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--n-items", type=int, default=10)
    ap.add_argument("--source", default="pdbbind")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--clamp-prob", type=float, default=0.0,
                    help="0 = never clamp; an overfit test wants gradient at all distances")
    ap.add_argument("--pos-weight", type=float, default=1.0,
                    help="weight on L_CFM, the paper's primary position loss (eq. 5)")
    ap.add_argument("--fape-weight", type=float, default=0.0,
                    help="weight on each FAPE term (eq. 9); 0 isolates the position loss")
    ap.add_argument("--aux-weight", type=float, default=0.3)
    ap.add_argument("--coord-weight", type=float, default=0.0,
                    help="weight on the metal-protein coordination loss")
    ap.add_argument("--tiers", default=None,
                    help="finetune tiers to draw from, e.g. C or B,C,D")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=2026,
                    help="training seed: model init and batch order. The evaluation draws "
                         "are deliberately NOT affected (make_eval_draws is pinned to 4242), "
                         "so runs at different seeds stay directly comparable and the null "
                         "baseline is identical. Vary it to measure run-to-run spread before "
                         "reading anything into a gap between two single runs.")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Smallest real complexes, so the test is fast and the capacity question is unambiguous.
    ds = ComplexDataset(args.source, "train", split_col="split",
                        max_tokens=args.max_tokens, protein_only=False,
                        tiers=args.tiers.split(",") if args.tiers else None,
                        cache_dir=Path(__file__).resolve().parent / "cache")
    items, ids = [], []
    for i in range(len(ds)):
        it = ds[i]
        if it is None:
            continue
        items.append(collate([it]))
        ids.append(str(ds.df.iloc[i][ds.src.id_col]))
        if len(items) >= args.n_items:
            break
    n_metal = sum(int(b["is_metal"].sum().item()) for b in items)
    n_sup = sum(int(b["coord_mask"].sum().item()) for b in items)
    n_true = sum(int(((b["coord_dist"] <= 3.0) * b["coord_mask"]).sum().item()) for b in items)
    sizes = [int(b["mask"].sum().item()) for b in items]
    print(f"metal atoms: {n_metal}; supervised (metal,residue) pairs: {n_sup}; "
          f"true contacts <=3 A: {n_true}")
    print(f"device {device}; {len(items)} items from {args.source}: {ids}")
    print(f"tokens per item: {sizes} (total {sum(sizes)})", flush=True)

    model = build_model(dict(c_s=192, c_z=96, n_blocks=4, n_ipa=4, n_head=8,
                             triangle=True, n_dist_bins=64),
                        F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters())/1e6:.1f}M", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    alphas = dict(pos=args.pos_weight, pp=args.fape_weight, pl=args.fape_weight,
                  ll=args.fape_weight, aux=args.aux_weight, coord=args.coord_weight)
    print(f"objective: {alphas}", flush=True)

    draws = make_eval_draws(items, device)
    base = evaluate(model, items, draws, device, use_model=False)
    print(f"\nNULL BASELINE (predict the noisy input, no model)   RMSD A: {fmt(base)}")
    start = evaluate(model, items, draws, device)
    print(f"step     0                                          RMSD A: {fmt(start)}\n",
          flush=True)

    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        b = {k: v.to(device) for k, v in items[step % len(items)].items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss, logs = compute_loss(model, b, alphas, clamp_prob=args.clamp_prob)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if torch.isfinite(gn):
            opt.step()
        if step % 250 == 0 or step == args.steps:
            ev = evaluate(model, items, draws, device)
            co = {k: v for k, v in logs.items() if k.startswith("coord_")}
            if co:
                print(f"            coord: recall {co.get('coord_recall', 0):.2f} "
                      f"precision {co.get('coord_precision', 0):.2f} "
                      f"dist-err {co.get('coord_dist', float('nan')):.2f} A "
                      f"(n_pos {co.get('coord_n_pos', 0)})", flush=True)
            rec = dict(step=step, rmsd={str(k): v for k, v in ev.items()}, **co,
                       loss=logs["loss"], err_pos=logs["err_pos"],
                       err_pp=logs["err_pp"], err_ll=logs["err_ll"],
                       grad_norm=float(gn), sec=time.time() - t0)
            log.append(rec)
            print(f"step {step:5d}  loss {logs['loss']:7.3f}  |grad| {float(gn):7.2f}  "
                  f"RMSD A: {fmt(ev)}", flush=True)

    final = log[-1]["rmsd"] if log else {}
    print("\n--- verdict ---")
    print(f"null baseline : {fmt(base)}")
    print(f"final         : " + "  ".join(f"t={k}:{v:6.2f}" for k, v in final.items()))
    improved = {k: base[float(k)] - v for k, v in final.items()}
    print(f"improvement   : " + "  ".join(f"t={k}:{v:+6.2f}" for k, v in improved.items()))
    best = min(final.values()) if final else float("nan")
    if best < 2.0:
        print("\nPASS: the model memorised the structures (sub-2 A somewhere).")
    elif all(v > 0.5 for v in improved.values()):
        print("\nPARTIAL: it beats the baseline everywhere but has not memorised them.")
    else:
        print("\nFAIL: no meaningful improvement over predicting the input unchanged.\n"
              "      The problem is in the loss/frames/parameterisation, not in scale.")
    if args.out:
        Path(args.out).write_text(json.dumps(
            dict(ids=ids, sizes=sizes, baseline={str(k): v for k, v in base.items()},
                 log=log), indent=1))


if __name__ == "__main__":
    main()
