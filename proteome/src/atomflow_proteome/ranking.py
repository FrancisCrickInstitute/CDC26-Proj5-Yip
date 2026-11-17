"""Turn Foldseek hits into a ranked table of human proteins per design."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from atomflow_proteome import foldseek_search
from atomflow_proteome.design_io import Design, read_designs
from atomflow_proteome.proteome_db import load_annotations, parse_afdb_name

#: Columns, in report order, that are always present in a ranking table.
REPORT_COLUMNS = (
    "design",
    "rank",
    "accession",
    "gene",
    "protein_name",
    "reviewed",
    "qtmscore",
    "ttmscore",
    "alntmscore",
    "lddt",
    "rmsd",
    "alnlen",
    "qlen",
    "tlen",
    "qcov",
    "tcov",
    "evalue",
    "prob",
    "target",
)


def _accession(target: str) -> str:
    try:
        return parse_afdb_name(target).accession
    except ValueError:
        return str(target)


def aggregate_hits(hits: pd.DataFrame, rank_by: str = "qtmscore") -> pd.DataFrame:
    """Collapse hits to the best alignment per UniProt accession.

    AlphaFold splits proteins longer than 2700 residues into overlapping
    fragments, and Foldseek can report several alignments per target, so a raw
    hit table over-counts a protein unless it is reduced per accession.
    """
    if hits.empty:
        return hits.assign(accession=pd.Series(dtype=str))
    frame = hits.copy()
    frame["accession"] = [_accession(t) for t in frame["target"]]
    frame = frame.sort_values(rank_by, ascending=False, kind="mergesort")
    return frame.drop_duplicates("accession", keep="first").reset_index(drop=True)


def rank_design(
    design: Design,
    hits: pd.DataFrame,
    annotations: pd.DataFrame | None = None,
    rank_by: str = "qtmscore",
    top: int | None = 50,
    structure_dir: str | Path | None = None,
    rescore_top: int = 0,
) -> pd.DataFrame:
    """Rank the proteome for one design from its Foldseek hits.

    With ``rescore_top`` > 0 the shortlist is re-scored with a full TM-align
    run (requires ``tmtools`` and the AFDB structure directory) and re-ordered
    by ``tmalign_qnorm``.
    """
    ranked = aggregate_hits(hits, rank_by=rank_by)
    if top is not None:
        ranked = ranked.head(top)
    ranked.insert(0, "design", design.name)

    if rescore_top and not ranked.empty:
        if structure_dir is None:
            raise ValueError("rescore_top requires structure_dir")
        from atomflow_proteome import tmalign_rescore

        head = tmalign_rescore.rescore(
            design, ranked.head(rescore_top), structure_dir
        )
        tail = ranked.iloc[rescore_top:].copy()
        for column in ("tmalign_qnorm", "tmalign_tnorm", "tmalign_rmsd"):
            tail[column] = pd.NA
        ranked = pd.concat([head, tail], ignore_index=True)
        ranked = ranked.sort_values(
            "tmalign_qnorm", ascending=False, na_position="last", kind="mergesort"
        ).reset_index(drop=True)

    if annotations is not None and not ranked.empty:
        ranked = ranked.merge(annotations, on="accession", how="left")

    ranked["rank"] = range(1, len(ranked) + 1)
    ordered = [c for c in REPORT_COLUMNS if c in ranked]
    rest = [c for c in ranked.columns if c not in ordered]
    return ranked[ordered + rest]


def rank_designs(
    designs: str | Path | list[Design],
    db: str | Path,
    out_dir: str | Path,
    pattern: str = "*.pdb",
    annotations_path: str | Path | None = None,
    structure_dir: str | Path | None = None,
    rank_by: str = "qtmscore",
    top: int | None = 50,
    rescore_top: int = 0,
    exhaustive: bool = False,
    max_seqs: int = 2000,
    evalue: float = 10.0,
    threads: int | None = None,
    alignment_type: int = 1,
    keep_queries: bool = True,
) -> pd.DataFrame:
    """End-to-end ranking for one or many ATOMFLOW outputs.

    All designs are searched in a single Foldseek call (the proteome database
    is read once), then the hit table is split per design.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = designs if isinstance(designs, list) else read_designs(designs, pattern)

    query_dir = out_dir / "queries" if keep_queries else Path(tempfile.mkdtemp())
    query_dir = Path(query_dir)
    query_dir.mkdir(parents=True, exist_ok=True)
    by_query_name: dict[str, Design] = {}
    for design in items:
        design.write_query_pdb(query_dir / f"{design.name}.pdb")
        by_query_name[design.name] = design

    m8 = foldseek_search.search(
        query_dir,
        db,
        out_dir / "foldseek_hits.m8",
        out_dir / "foldseek_tmp",
        alignment_type=alignment_type,
        exhaustive=exhaustive,
        max_seqs=max_seqs,
        evalue=evalue,
        threads=threads,
    )
    hits = foldseek_search.read_m8(m8)
    annotations = (
        load_annotations(annotations_path) if annotations_path is not None else None
    )

    frames = []
    for name, design in by_query_name.items():
        subset = hits[hits["query"].astype(str).str.startswith(name)]
        frames.append(
            rank_design(
                design,
                subset,
                annotations=annotations,
                rank_by=rank_by,
                top=top,
                structure_dir=structure_dir,
                rescore_top=rescore_top,
            )
        )
    combined = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    )
    write_ranking(combined, out_dir)
    return combined


def write_ranking(ranking: pd.DataFrame, out_dir: str | Path) -> dict[str, Path]:
    """Write the combined table plus one CSV per design."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"combined": out_dir / "proteome_ranking.csv"}
    ranking.to_csv(paths["combined"], index=False)
    if not ranking.empty and "design" in ranking:
        per_design = out_dir / "per_design"
        per_design.mkdir(exist_ok=True)
        for name, group in ranking.groupby("design"):
            path = per_design / f"{name}.csv"
            group.to_csv(path, index=False)
            paths[str(name)] = path
    return paths
