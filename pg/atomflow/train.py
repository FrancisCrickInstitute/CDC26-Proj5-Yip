"""Training entry point.

  python -m atomflow.train --config configs/stage1_protein.yaml

Stages follow the paper (App. A.4):
  stage 1  protein only, SCOPe + PDBbind sampled equally, alpha_pp = 0.5, alpha_aux = 0.3
  stage 2  co-generate protein and ligand, alpha_pp = alpha_pl = alpha_ll = 0.5, aux 0.3
  stage 3  (this project's own addition) fine-tune on metal-ligand sites, tiers B/C/D

Everything is driven by a YAML config; CLI flags override single keys for quick tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import features as F
from .data import ComplexDataset, MixtureDataset, collate
from .flow import compute_loss
from .model import build_model


def build_dataset(cfg: dict, split: str):
    """Build the (possibly mixed) dataset for one split from the config's `data` block."""
    dsets, props = [], []
    for spec in cfg["data"]["sources"]:
        ds = ComplexDataset(
            source=spec["name"],
            split=split,
            split_col=cfg["data"].get("split_col", "split"),
            max_tokens=cfg["data"].get("max_tokens", 512),
            protein_only=cfg["data"].get("protein_only", False),
            cache_dir=Path(cfg["data"]["cache_dir"]) if cfg["data"].get("cache_dir") else None,
            tiers=spec.get("tiers"),
            usable_only=spec.get("usable_only", False),
            limit=spec.get("limit"),
        )
        dsets.append(ds)
        props.append(spec.get("proportion", 1.0))
    return MixtureDataset(dsets, props) if len(dsets) > 1 else dsets[0]


def make_loader(ds, cfg, train: bool):
    """Weighted sampling (1/cluster_size) is how the paper-scale redundancy is handled."""
    bs = cfg["train"]["batch_size"]
    if train:
        sampler = WeightedRandomSampler(
            torch.as_tensor(np.asarray(ds.weights), dtype=torch.double),
            num_samples=cfg["train"]["steps_per_epoch"] * bs, replacement=True)
        return DataLoader(ds, batch_size=bs, sampler=sampler, collate_fn=collate,
                          num_workers=cfg["train"]["num_workers"], drop_last=True,
                          pin_memory=True, persistent_workers=cfg["train"]["num_workers"] > 0)
    # Validation must span the whole mixture. A MixtureDataset concatenates its sources, so
    # reading it sequentially evaluates only the FIRST source -- with SCOPe at index 0 that
    # means protein-only items, and the protein-ligand and ligand-ligand metrics silently
    # report 0.0 for ever. Take a deterministic stratified subset instead.
    n_eval = cfg["train"].get("val_items", bs * 20)
    if n_eval < len(ds):
        idx = np.unique(np.linspace(0, len(ds) - 1, n_eval).astype(int))
        ds = torch.utils.data.Subset(ds, idx.tolist())
    return DataLoader(ds, batch_size=bs, shuffle=False, collate_fn=collate,
                      num_workers=cfg["train"]["num_workers"], pin_memory=True)


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def evaluate(model, loader, cfg, device, max_batches: int = 1000):
    model.eval()
    tot, n = {}, 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if batch is None:
                continue
            if i >= max_batches:
                break
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cfg["train"]["amp"]):
                _, logs = compute_loss(model, to_device(batch, device), cfg["loss"]["alphas"],
                                       clamp=cfg["loss"]["clamp"],
                                       clamp_prob=cfg["loss"].get("clamp_prob", 0.9))
            for k, v in logs.items():
                tot[k] = tot.get(k, 0.0) + v
            n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="override run directory")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--smoke", action="store_true", help="tiny run: few steps, no checkpoint")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.steps:
        cfg["train"]["total_steps"] = args.steps
    run_dir = Path(args.out or cfg["train"]["out_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(cfg["train"].get("seed", 2026))
    np.random.seed(cfg["train"].get("seed", 2026))

    print(f"config: {args.config}\nrun dir: {run_dir}\ndevice: {device}", flush=True)
    if device.type == "cuda":
        print("gpu:", torch.cuda.get_device_name(0), flush=True)

    train_ds = build_dataset(cfg, cfg["data"].get("train_split", "train"))
    val_ds = build_dataset(cfg, cfg["data"].get("val_split", "val"))
    print(f"train items: {len(train_ds)}   val items: {len(val_ds)}", flush=True)
    train_loader = make_loader(train_ds, cfg, train=True)
    val_loader = make_loader(val_ds, cfg, train=False)

    model = build_model(cfg["model"], F.TOKEN_FEAT_DIM, F.PAIR_FEAT_DIM).to(device)
    n_param = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_param/1e6:.1f}M", flush=True)

    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    # Paper: decay by 0.95 every 50k steps.
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: cfg["train"]["decay"] ** (step / cfg["train"]["decay_every"]))

    step0 = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["opt"])
        sched.load_state_dict(ckpt["sched"])
        step0 = ckpt["step"]
        print(f"resumed from {args.resume} at step {step0}", flush=True)
    elif cfg["train"].get("init_from"):
        ckpt = torch.load(cfg["train"]["init_from"], map_location=device)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        print(f"initialised from {cfg['train']['init_from']} "
              f"(missing {len(missing)}, unexpected {len(unexpected)})", flush=True)

    # One log file per invocation: a shared train_log.jsonl silently interleaves rows from
    # an aborted run with the next one, which makes a trajectory impossible to read.
    # `latest_log` always points at the current one.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    job = os.environ.get("SLURM_JOB_ID", "local")
    log_path = run_dir / f"train_log_{stamp}_{job}.jsonl"
    with open(log_path, "a") as fh:
        fh.write(json.dumps(dict(event="run_start", time=stamp, job=job, config=args.config,
                                 step0=step0, total=cfg["train"]["total_steps"],
                                 params=n_param, cfg=cfg)) + "\n")
    link = run_dir / "latest_log.jsonl"
    link.unlink(missing_ok=True)
    try:
        link.symlink_to(log_path.name)
    except OSError:
        pass
    print(f"log: {log_path}", flush=True)
    total = cfg["train"]["total_steps"]
    accum = cfg["train"].get("grad_accum", 1)
    step = step0
    t_start = time.time()
    skipped = 0
    model.train()

    while step < total:
        for batch in train_loader:
            if batch is None:            # whole batch failed to parse
                skipped += 1
                continue
            batch = to_device(batch, device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=cfg["train"]["amp"] and device.type == "cuda"):
                loss, logs = compute_loss(model, batch, cfg["loss"]["alphas"],
                                          clamp=cfg["loss"]["clamp"],
                                          clamp_prob=cfg["loss"].get("clamp_prob", 0.9))
            (loss / accum).backward()
            if (step + 1) % accum == 0:
                gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                       cfg["train"]["clip_grad"])
                if torch.isfinite(gnorm):
                    opt.step()
                else:
                    print(f"step {step}: non-finite grad norm, skipping update", flush=True)
                opt.zero_grad(set_to_none=True)
                sched.step()
            step += 1

            if step % cfg["train"]["log_every"] == 0:
                logs.update(step=step, lr=sched.get_last_lr()[0],
                            n_tokens=int(batch["mask"].sum().item()),
                            sec_per_step=(time.time() - t_start) / max(step - step0, 1),
                            skipped_batches=skipped)
                print(json.dumps({k: round(v, 5) if isinstance(v, float) else v
                                  for k, v in logs.items()}), flush=True)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(logs) + "\n")

            if cfg["train"]["val_every"] and step % cfg["train"]["val_every"] == 0:
                vlogs = evaluate(model, val_loader, cfg, device)
                vlogs = {f"val_{k}": v for k, v in vlogs.items()}
                vlogs["step"] = step
                print(json.dumps(vlogs), flush=True)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(vlogs) + "\n")

            if not args.smoke and step % cfg["train"]["ckpt_every"] == 0:
                path = run_dir / f"ckpt_{step:07d}.pt"
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                                sched=sched.state_dict(), step=step, cfg=cfg), path)
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                                sched=sched.state_dict(), step=step, cfg=cfg),
                           run_dir / "latest.pt")
                print(f"saved {path}", flush=True)

            if step >= total:
                break

    if not args.smoke:
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict(), step=step, cfg=cfg), run_dir / "final.pt")
    print(f"done at step {step} in {(time.time()-t_start)/60:.1f} min "
          f"({skipped} unusable batches)", flush=True)


if __name__ == "__main__":
    main()
