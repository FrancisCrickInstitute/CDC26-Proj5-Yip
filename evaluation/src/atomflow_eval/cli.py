"""Command-line entry point: ``atomflow-eval``."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from atomflow_eval import external, report


def _capabilities(args) -> int:
    rows = external.capability_report()
    width = max(len(r.metric) for r in rows)
    for row in rows:
        mark = "ok  " if row.available else "MISS"
        print(f"[{mark}] {row.metric:<{width}}  {row.section:<8} {row.tool:<22} {row.detail}")
    missing = [r.metric for r in rows if not r.available]
    print(f"\n{len(rows) - len(missing)}/{len(rows)} metrics available")
    return 0


def _score(args) -> int:
    samples = []
    proteins = sorted(Path(args.designs).glob(args.protein_glob))
    if not proteins:
        raise SystemExit(f"no files matching {args.protein_glob!r} under {args.designs}")
    for protein in proteins:
        ligand = protein.with_name(protein.stem + args.ligand_suffix)
        refolds = sorted((protein.parent / f"{protein.stem}_refold").glob("*.pdb"))
        samples.append({
            "protein": protein,
            "ligand": ligand if ligand.exists() else None,
            "refolds": refolds or None,
            "ligand_name": args.ligand_name or protein.stem.split("_")[0],
        })
    frame = report.score_many(samples, strain=not args.no_strain)
    paths = report.write_report(frame, args.out)
    print(json.dumps({k: str(v) for k, v in paths.items()}, indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="atomflow-eval",
        description="Evaluation metrics for ATOMFLOW ligand-binding protein design",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capabilities", help="list which paper metrics this environment can compute")
    cap.set_defaults(func=_capabilities)

    score = sub.add_parser("score", help="score a directory of designed complexes")
    score.add_argument("designs", help="directory of designed structures")
    score.add_argument("--out", default="eval_out", help="output directory")
    score.add_argument("--protein-glob", default="*.pdb", help="glob for design structures")
    score.add_argument("--ligand-suffix", default="_ligand.sdf",
                       help="suffix of the matching ligand file")
    score.add_argument("--ligand-name", default=None, help="label for the ligand column")
    score.add_argument("--no-strain", action="store_true",
                       help="skip the strain energy, which needs a sanitizable ligand")
    score.set_defaults(func=_score)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
