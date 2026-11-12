"""UniProt download: stream validation, cursor fallback, atomic write."""

from __future__ import annotations

from contextlib import contextmanager

import pytest
import requests

from atomflow_proteome import proteome_db

HEADER = "Entry\tGene Names (primary)"


class _StreamResponse:
    """Stands in for a chunked ``/stream`` response."""

    def __init__(self, lines, total=None, error=None):
        self._lines = lines
        self.headers = {} if total is None else {"x-total-results": str(total)}
        self._error = error

    def raise_for_status(self):
        if self._error:
            raise self._error

    def iter_lines(self, chunk_size=None, decode_unicode=False):
        yield from self._lines

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _PageResponse:
    def __init__(self, text, next_url=None):
        self.text = text
        self.links = {"next": {"url": next_url}} if next_url else {}

    def raise_for_status(self):
        return None


def test_stream_accepted_when_row_count_matches(tmp_path, monkeypatch):
    def fake_get(url, params=None, stream=False, timeout=None):
        assert url == proteome_db.UNIPROT_STREAM_URL
        assert params["query"] == "(proteome:UP000005640)"
        return _StreamResponse([HEADER, "P1\tA", "P2\tB"], total=2)

    monkeypatch.setattr(proteome_db.requests, "get", fake_get)
    out = proteome_db.fetch_annotations(tmp_path / "ann.tsv")
    assert out.read_text().splitlines() == [HEADER, "P1\tA", "P2\tB"]
    assert not (tmp_path / "ann.tsv.partial").exists()


def test_truncated_stream_falls_back_to_pagination(tmp_path, monkeypatch, capsys):
    calls = {"stream": 0, "page": 0}

    def fake_get(url, params=None, stream=False, timeout=None):
        if url == proteome_db.UNIPROT_STREAM_URL:
            calls["stream"] += 1
            return _StreamResponse([HEADER, "P1\tA"], total=3)  # short by two rows
        calls["page"] += 1
        if calls["page"] == 1:
            return _PageResponse(f"{HEADER}\nP1\tA\nP2\tB\n", next_url="cursor1")
        return _PageResponse(f"{HEADER}\nP3\tC\n")

    monkeypatch.setattr(proteome_db.requests, "get", fake_get)
    monkeypatch.setattr(proteome_db.time, "sleep", lambda _: None)
    out = proteome_db.fetch_annotations(tmp_path / "ann.tsv", retries=2)
    assert calls == {"stream": 2, "page": 2}
    assert out.read_text().splitlines() == [HEADER, "P1\tA", "P2\tB", "P3\tC"]
    assert "falling back to paginated download" in capsys.readouterr().out


def test_stream_retried_after_connection_error(tmp_path, monkeypatch):
    attempts = []

    def fake_get(url, params=None, stream=False, timeout=None):
        attempts.append(url)
        if len(attempts) == 1:
            return _StreamResponse([], error=requests.ConnectionError("broken"))
        return _StreamResponse([HEADER, "P1\tA"], total=1)

    monkeypatch.setattr(proteome_db.requests, "get", fake_get)
    monkeypatch.setattr(proteome_db.time, "sleep", lambda _: None)
    out = proteome_db.fetch_annotations(tmp_path / "ann.tsv")
    assert len(attempts) == 2
    assert out.read_text().splitlines()[1:] == ["P1\tA"]


def test_failed_download_leaves_previous_table_intact(tmp_path, monkeypatch):
    good = tmp_path / "ann.tsv"
    good.write_text(f"{HEADER}\nOLD\tX\n")

    def fake_get(url, params=None, stream=False, timeout=None):
        raise requests.ConnectionError("broken")

    monkeypatch.setattr(proteome_db.requests, "get", fake_get)
    monkeypatch.setattr(proteome_db.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError, match="failed after 5 attempts"):
        proteome_db.fetch_annotations(good, retries=1)
    assert good.read_text() == f"{HEADER}\nOLD\tX\n"


def test_stream_without_total_header_is_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(
        proteome_db.requests,
        "get",
        lambda url, params=None, stream=False, timeout=None: _StreamResponse(
            [HEADER, "P1\tA"]
        ),
    )
    out = proteome_db.fetch_annotations(tmp_path / "ann.tsv")
    assert out.read_text().splitlines()[1:] == ["P1\tA"]
