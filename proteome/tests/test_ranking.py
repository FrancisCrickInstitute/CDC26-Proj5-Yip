"""Hit aggregation, ranking and output layout."""

from __future__ import annotations

import pandas as pd
import pytest

from atomflow_proteome import design_io, foldseek_search, ranking


def test_aggregate_keeps_best_fragment_per_accession(hit_table):
    hits = foldseek_search.read_m8(hit_table)
    aggregated = ranking.aggregate_hits(hits)
    assert len(aggregated) == 3  # the two titin fragments collapse to one row
    assert aggregated["accession"].tolist() == ["Q8WZ42", "P69905", "P01308"]
    titin = aggregated[aggregated["accession"] == "Q8WZ42"].iloc[0]
    assert titin["qtmscore"] == pytest.approx(0.72)
    assert titin["target"].endswith("F3-model_v6.pdb.gz")


def test_aggregate_respects_rank_by(hit_table):
    hits = foldseek_search.read_m8(hit_table)
    by_ttm = ranking.aggregate_hits(hits, rank_by="ttmscore")
    assert by_ttm["accession"].tolist() == ["P01308", "P69905", "Q8WZ42"]


def test_aggregate_empty():
    empty = pd.DataFrame(columns=list(foldseek_search.FOLDSEEK_COLUMNS))
    assert ranking.aggregate_hits(empty).empty


def test_rank_design_annotates_and_numbers(design_pdb, hit_table, annotation_tsv):
    from atomflow_proteome.proteome_db import load_annotations

    design = design_io.read_design(design_pdb)
    hits = foldseek_search.read_m8(hit_table)
    ranked = ranking.rank_design(design, hits, annotations=load_annotations(annotation_tsv))
    assert ranked["rank"].tolist() == [1, 2, 3]
    assert ranked["design"].unique().tolist() == ["design_0"]
    assert ranked["gene"].tolist() == ["TTN", "HBA1", "INS"]
    assert list(ranked.columns[:5]) == ["design", "rank", "accession", "gene", "protein_name"]
    assert ranked["qtmscore"].is_monotonic_decreasing


def test_rank_design_top_cut(design_pdb, hit_table):
    design = design_io.read_design(design_pdb)
    hits = foldseek_search.read_m8(hit_table)
    assert len(ranking.rank_design(design, hits, top=2)) == 2
    assert len(ranking.rank_design(design, hits, top=None)) == 3


def test_rank_design_without_hits(design_pdb):
    design = design_io.read_design(design_pdb)
    empty = pd.DataFrame(columns=list(foldseek_search.FOLDSEEK_COLUMNS))
    ranked = ranking.rank_design(design, empty)
    assert ranked.empty and "rank" in ranked.columns


def test_rescore_requires_structure_dir(design_pdb, hit_table):
    design = design_io.read_design(design_pdb)
    hits = foldseek_search.read_m8(hit_table)
    with pytest.raises(ValueError, match="rescore_top requires structure_dir"):
        ranking.rank_design(design, hits, rescore_top=3)


def test_write_ranking_layout(tmp_path, design_pdb, hit_table):
    design = design_io.read_design(design_pdb)
    ranked = ranking.rank_design(design, foldseek_search.read_m8(hit_table))
    paths = ranking.write_ranking(ranked, tmp_path / "out")
    assert paths["combined"].exists()
    assert (tmp_path / "out" / "per_design" / "design_0.csv").exists()
    reloaded = pd.read_csv(paths["combined"])
    assert reloaded["accession"].tolist() == ["Q8WZ42", "P69905", "P01308"]


def test_rank_designs_end_to_end_with_stub_search(tmp_path, hit_table, monkeypatch):
    """The orchestration splits one Foldseek run across its designs."""
    from conftest import helix_backbone, write_atomflow_pdb

    designs_dir = tmp_path / "designs"
    designs_dir.mkdir()
    for name in ("design_0", "design_1"):
        write_atomflow_pdb(designs_dir / f"{name}.pdb", helix_backbone(20))

    rows = foldseek_search.read_m8(hit_table)
    both = pd.concat([rows, rows.assign(query="design_1")], ignore_index=True)

    def fake_search(query, db, out_m8, tmp_dir, **kwargs):
        assert sorted(p.name for p in query.iterdir()) == ["design_0.pdb", "design_1.pdb"]
        both.to_csv(out_m8, sep="\t", header=False, index=False)
        return out_m8

    monkeypatch.setattr(ranking.foldseek_search, "search", fake_search)
    combined = ranking.rank_designs(designs_dir, db="db", out_dir=tmp_path / "out")
    assert combined["design"].value_counts().to_dict() == {"design_0": 3, "design_1": 3}
    assert (tmp_path / "out" / "queries" / "design_0.pdb").exists()
    assert (tmp_path / "out" / "proteome_ranking.csv").exists()
