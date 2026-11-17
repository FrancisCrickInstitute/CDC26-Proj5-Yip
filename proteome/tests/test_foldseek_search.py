"""Foldseek invocation and table parsing."""

from __future__ import annotations

import subprocess

import pandas as pd
import pytest

from atomflow_proteome import foldseek_search


def test_read_m8_types(hit_table):
    frame = foldseek_search.read_m8(hit_table)
    assert list(frame.columns) == list(foldseek_search.FOLDSEEK_COLUMNS)
    assert len(frame) == 4
    assert frame["qtmscore"].dtype.kind == "f"
    assert frame["qlen"].tolist() == [40] * 4
    assert frame["target"].iloc[0].endswith(".pdb.gz")


def test_read_m8_empty(tmp_path):
    empty = tmp_path / "none.m8"
    empty.touch()
    frame = foldseek_search.read_m8(empty)
    assert frame.empty and list(frame.columns) == list(foldseek_search.FOLDSEEK_COLUMNS)


def test_search_builds_tm_align_command(tmp_path, monkeypatch):
    recorded = {}

    def fake_run(cmd, check):
        recorded["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(foldseek_search.shutil, "which", lambda _: "/usr/bin/foldseek")
    monkeypatch.setattr(foldseek_search.subprocess, "run", fake_run)
    foldseek_search.search(
        tmp_path / "q.pdb",
        tmp_path / "db",
        tmp_path / "out.m8",
        tmp_path / "tmp",
        exhaustive=True,
        threads=4,
    )
    cmd = recorded["cmd"]
    assert cmd[1] == "easy-search"
    assert cmd[cmd.index("--alignment-type") + 1] == "1"
    assert cmd[cmd.index("--exhaustive-search") + 1] == "1"
    assert cmd[cmd.index("--threads") + 1] == "4"
    assert "qtmscore" in cmd[cmd.index("--format-output") + 1]
    assert (tmp_path / "tmp").is_dir()


def test_search_without_foldseek(tmp_path, monkeypatch):
    monkeypatch.setattr(foldseek_search.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="foldseek not found"):
        foldseek_search.search(tmp_path / "q.pdb", "db", tmp_path / "o.m8", tmp_path)
