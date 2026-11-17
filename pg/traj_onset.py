#!/usr/bin/env python3
"""When during sampling does the steric collapse appear?

The t-sweep showed this fine-tune's violation loss inverting with noise level: better than the
untuned model up to t = 0.5, roughly 3x worse by t = 0.99. Sampling starts at t = 1 and walks a
100-step schedule down to 0, so if that is the mechanism the clashes should be present from the
earliest frames and persist, rather than developing late as the structure tightens.

This reads the saved trajectories and counts, frame by frame, protein atoms driven into the
ligand using the evaluator's own cutoffs (2.05 A to a ligand atom, 1.75 A to a metal). No model
is loaded and no sampling is redone -- it is geometry on frames already on disk.

FRAME ORDER, which is easy to get backwards: `FlowMatching.sample` appends one frame per schedule
step from t = 1 downward, then `flip`s the stack before returning, and `get_generation_pdb` writes
MODEL 0 first. So **MODEL 0 is the FINAL structure (t -> 0)** and the highest MODEL index is the
EARLIEST frame (t -> 1). This script reports both the raw model index and the implied t, and
orders its output by t descending, i.e. in sampling order.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

METALS = {"RU", "HG", "FE", "CO", "NI", "PD", "PT", "MN", "CU", "ZN", "MO", "W", "RE",
          "IR", "RH", "OS", "AU", "PB", "SN", "CR", "V", "TI"}


def parse_models(path: Path):
    """Yield (model_index, protein_xyz, ligand_xyz, ligand_is_metal)."""
    cur_idx, prot, lig, ismet = None, [], [], []
    with path.open() as fh:
        for line in fh:
            if line.startswith("MODEL"):
                if cur_idx is not None:
                    yield cur_idx, np.asarray(prot), np.asarray(lig), np.asarray(ismet, bool)
                m = re.search(r"MODEL\s+(\d+)", line)
                cur_idx = int(m.group(1)) if m else (0 if cur_idx is None else cur_idx + 1)
                prot, lig, ismet = [], [], []
            elif line.startswith(("ATOM", "HETATM")):
                try:
                    xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                except ValueError:
                    continue
                if not all(np.isfinite(xyz)):
                    continue
                if line.startswith("ATOM"):
                    prot.append(xyz)
                else:
                    el = line[76:78].strip().upper() or "".join(
                        c for c in line[12:16] if c.isalpha())[:2].upper()
                    lig.append(xyz)
                    ismet.append(el in METALS)
    if cur_idx is not None:
        yield cur_idx, np.asarray(prot), np.asarray(lig), np.asarray(ismet, bool)


def clash_count(prot: np.ndarray, lig: np.ndarray, ismet: np.ndarray) -> tuple[int, float]:
    if prot.size == 0 or lig.size == 0:
        return 0, float("nan")
    d = np.linalg.norm(prot[:, None, :] - lig[None, :, :], axis=-1)
    floor = np.where(ismet, 1.75, 2.05)[None, :]
    return int((d < floor).sum()), float(d.min())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", action="append", required=True,
                    help="a *_traj.pdb written by generate_structures.py --keep-traj")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in args.traj:
        p = Path(spec)
        if not p.exists():
            print(f"  MISSING {p}", flush=True)
            continue
        frames = list(parse_models(p))
        n = len(frames)
        print(f"{p.name}: {n} frames", flush=True)
        for idx, prot, lig, ismet in frames:
            c, dmin = clash_count(prot, lig, ismet)
            # MODEL 0 is the final structure; highest index is the first sampling step
            t = (idx / (n - 1)) if n > 1 else 0.0
            # label must include the run dir: different experiments write the same stem
            # (e.g. gen_noguide and gen_stage1 both produce stage2_s2750__1t3p_RU7__s0_traj.pdb),
            # and keying on the stem alone silently merges two trajectories into one series.
            label = f"{p.parent.parent.name}/{p.stem.replace('_traj', '')}"
            rows.append(dict(traj=label, model_index=idx,
                             t_implied=round(t, 4), clashes=c,
                             min_dist=None if np.isnan(dmin) else round(dmin, 3),
                             n_prot=len(prot), n_lig=len(lig)))

    if not rows:
        raise SystemExit("no trajectories read")
    with (out / "onset.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    lines = ["# When the collapse appears during sampling", "",
             "Clashing protein atoms per trajectory frame, using the evaluator's cutoffs",
             "(2.05 Å to a ligand atom, 1.75 Å to a metal). **MODEL 0 is the final structure**;",
             "higher indices are earlier sampling steps, so `t_implied` runs 1 → 0 in sampling",
             "order. No model was loaded; this is geometry on saved frames.", ""]
    by = {}
    for r in rows:
        by.setdefault(r["traj"], []).append(r)
    for name, rs in sorted(by.items()):
        rs.sort(key=lambda r: -r["t_implied"])          # sampling order
        first = next((r for r in rs if r["clashes"] > 0), None)
        final = min(rs, key=lambda r: r["t_implied"])
        peak = max(rs, key=lambda r: r["clashes"])
        lines += [f"## {name}", "",
                  f"- frames: {len(rs)}",
                  f"- first frame with any clash: "
                  + (f"t ≈ {first['t_implied']:.2f} (MODEL {first['model_index']}), "
                     f"{first['clashes']} atoms" if first else "none — clash-free throughout"),
                  f"- peak: {peak['clashes']} atoms at t ≈ {peak['t_implied']:.2f}",
                  f"- final structure: {final['clashes']} atoms",
                  ""]
        step = max(1, len(rs) // 12)
        lines += ["| t | MODEL | clashes | min dist Å |", "|---|---|---|---|"]
        for r in rs[::step] + ([final] if final not in rs[::step] else []):
            lines.append(f"| {r['t_implied']:.2f} | {r['model_index']} | {r['clashes']} | "
                         f"{r['min_dist']} |")
        lines.append("")
    lines += ["## Reading", "",
              "Clashes present in the earliest (high-t) frames and never resolved point at the",
              "high-noise regime the t-sweep implicated: the sampler commits to an interpenetrating",
              "layout in its first steps and the remaining steps refine that. Clashes appearing only",
              "late would instead mean the collapse happens as the structure tightens, which the",
              "noise-level evidence would not explain."]
    (out / "onset.md").write_text("\n".join(lines))
    json.dump({"trajectories": sorted(by)}, (out / "provenance.json").open("w"), indent=1)
    print(f"wrote {out/'onset.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
