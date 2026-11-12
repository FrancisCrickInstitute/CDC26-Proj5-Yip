"""Command-line entry point: ``atomflow-proteome``."""

from __future__ import annotations

import argparse
from pathlib import Path

from atomflow_proteome import design_io, foldseek_search, proteome_db, ranking
from atomflow_proteome import tmalign_rescore


def _fetch_db(args) -> int:
    out = Path(args.out)
    structures = out / "structures"
    # Each stage is skippable so that a long build interrupted part-way (a
    # dropped connection on the 5.2 GB transfer, say) can be resumed without
    # repeating the stages that finished.
    if args.skip_structures:
        staged = sorted(structures.glob("AF-*.pdb.gz"))
        if not staged:
            raise SystemExit(f"--skip-structures but no AF-*.pdb.gz under {structures}")
        print(f"reusing {len(staged)} staged structures in {structures}")
    else:
        print(f"downloading AlphaFold human proteome ({args.version}) -> {structures}")
        written = proteome_db.download_structures(
            structures, limit=args.limit, version=args.version
        )
        print(f"{len(written)} structures")
    if not args.skip_annotations:
        tsv = proteome_db.fetch_annotations(out / "uniprot_human.tsv")
        print(f"annotations -> {tsv}")
    db_path = proteome_db.build_foldseek_db(
        structures, out / "foldseek" / "human_proteome", threads=args.threads
    )
    print(f"foldseek database -> {db_path}")
    return 0


def _rank(args) -> int:
    annotations = Path(args.annotations) if args.annotations else None
    if annotations is not None and not annotations.exists():
        raise SystemExit(f"annotation table not found: {annotations}")
    designs = design_io.read_designs(args.designs, args.pattern)
    for design in designs:
        print(
            f"{design.name}: {design.n_residues} residues, "
            f"{design.n_ligand_atoms} ligand atoms (chain {design.chain})"
        )
    combined = ranking.rank_designs(
        designs,
        db=args.db,
        out_dir=args.out,
        annotations_path=annotations,
        structure_dir=args.structures,
        rank_by=args.rank_by,
        top=args.top,
        rescore_top=args.rescore_top,
        exhaustive=args.exhaustive,
        max_seqs=args.max_seqs,
        evalue=args.evalue,
        threads=args.threads,
        alignment_type=args.alignment_type,
    )
    print(f"\n{len(combined)} ranked hits -> {Path(args.out) / 'proteome_ranking.csv'}")
    if not combined.empty:
        cols = [
            c
            for c in ("design", "rank", "accession", "gene", "qtmscore", "tmalign_qnorm")
            if c in combined
        ]
        print(combined.groupby("design").head(args.show)[cols].to_string(index=False))
    return 0


def _capabilities(args) -> int:
    version = foldseek_search.foldseek_version()
    rows = [
        ("foldseek", version is not None, version or "not on PATH"),
        (
            "tmtools (exact TM-align rescoring)",
            tmalign_rescore.tmtools_available(),
            "pip install tmtools",
        ),
    ]
    for name, ok, detail in rows:
        print(f"[{'ok  ' if ok else 'MISS'}] {name:<36} {detail}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="atomflow-proteome",
        description=(
            "Rank human-proteome proteins by structural similarity to ATOMFLOW "
            "generated backbones"
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser(
        "fetch-db", help="download the AlphaFold human proteome and build a Foldseek DB"
    )
    fetch.add_argument("--out", required=True, help="database root directory")
    fetch.add_argument(
        "--limit", type=int, default=None, help="stop after N structures (smoke tests)"
    )
    fetch.add_argument("--version", default=proteome_db.AFDB_VERSION)
    fetch.add_argument("--threads", type=int, default=None)
    fetch.add_argument(
        "--skip-structures",
        action="store_true",
        help="reuse structures already staged under <out>/structures",
    )
    fetch.add_argument("--skip-annotations", action="store_true")
    fetch.set_defaults(func=_fetch_db)

    rank = sub.add_parser("rank", help="rank the proteome against ATOMFLOW outputs")
    rank.add_argument(
        "--designs", required=True, help="ATOMFLOW output PDB, or a directory of them"
    )
    rank.add_argument("--pattern", default="*.pdb")
    rank.add_argument("--db", required=True, help="Foldseek database prefix")
    rank.add_argument("--out", required=True, help="output directory")
    rank.add_argument(
        "--structures", default=None, help="AFDB structure directory (for rescoring)"
    )
    rank.add_argument("--annotations", default=None, help="UniProt TSV from fetch-db")
    rank.add_argument(
        "--rank-by",
        default="qtmscore",
        choices=["qtmscore", "ttmscore", "alntmscore", "lddt", "bits", "prob"],
        help="Foldseek column used to order hits (default: TM-score over the design)",
    )
    rank.add_argument("--top", type=int, default=50, help="hits kept per design")
    rank.add_argument(
        "--rescore-top",
        type=int,
        default=0,
        help="re-score this many top hits with full TM-align and re-order",
    )
    rank.add_argument(
        "--alignment-type",
        type=int,
        default=1,
        help="1 = TM-align (default, sequence-free), 2 = 3Di+AA",
    )
    rank.add_argument("--exhaustive", action="store_true", help="skip the prefilter")
    rank.add_argument("--max-seqs", type=int, default=2000)
    rank.add_argument("--evalue", type=float, default=10.0)
    rank.add_argument("--threads", type=int, default=None)
    rank.add_argument("--show", type=int, default=5, help="rows printed per design")
    rank.set_defaults(func=_rank)

    caps = sub.add_parser("capabilities", help="report available backends")
    caps.set_defaults(func=_capabilities)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
