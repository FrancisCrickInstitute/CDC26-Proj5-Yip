"""CLI wiring."""

from __future__ import annotations

import pandas as pd
import pytest

from atomflow_proteome import cli, foldseek_search, ranking
from conftest import helix_backbone, write_atomflow_pdb


def test_capabilities(capsys):
    assert cli.main(["capabilities"]) == 0
    out = capsys.readouterr().out
    assert "foldseek" in out and "tmtools" in out


def test_rank_subcommand(tmp_path, hit_table, annotation_tsv, monkeypatch, capsys):
    designs = tmp_path / "designs"
    designs.mkdir()
    write_atomflow_pdb(designs / "design_0.pdb", helix_backbone(22))
    rows = foldseek_search.read_m8(hit_table)

    def fake_search(query, db, out_m8, tmp_dir, **kwargs):
        rows.to_csv(out_m8, sep="\t", header=False, index=False)
        return out_m8

    monkeypatch.setattr(ranking.foldseek_search, "search", fake_search)
    code = cli.main([
        "rank",
        "--designs", str(designs),
        "--db", "db",
        "--out", str(tmp_path / "out"),
        "--annotations", str(annotation_tsv),
        "--top", "2",
    ])
    assert code == 0
    printed = capsys.readouterr().out
    assert "design_0: 22 residues, 6 ligand atoms" in printed
    assert "TTN" in printed
    frame = pd.read_csv(tmp_path / "out" / "proteome_ranking.csv")
    assert len(frame) == 2


def test_rank_missing_annotations(tmp_path):
    with pytest.raises(SystemExit, match="annotation table not found"):
        cli.main([
            "rank", "--designs", str(tmp_path), "--db", "db",
            "--out", str(tmp_path / "o"), "--annotations", str(tmp_path / "nope.tsv"),
        ])
