"""Fetch the AlphaFold human proteome and index it for Foldseek.

Structures come from the AlphaFold DB bulk download at EMBL-EBI
(``UP000005640_9606_HUMAN_<version>.tar``, 5.2 GB for v6, one gzipped PDB and
one gzipped mmCIF per entry).  The tar is read as a stream so that a capped
subset can be pulled for smoke tests without staging the whole archive.

Annotations (gene symbol, protein name, review status) come from the UniProt
REST API and are cached as TSV next to the structures.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import time
import tarfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

HUMAN_PROTEOME_ID = "UP000005640"
HUMAN_TAXON = 9606
AFDB_VERSION = "v6"
AFDB_BULK_URL = (
    "https://ftp.ebi.ac.uk/pub/databases/alphafold/latest/"
    "{proteome}_{taxon}_HUMAN_{version}.tar"
)
UNIPROT_STREAM_URL = "https://rest.uniprot.org/uniprotkb/stream"
UNIPROT_SEARCH_URL = "https://rest.uniprot.org/uniprotkb/search"
# Compact identity fields; the free-text function comment is deliberately left
# out so a ranking CSV stays readable (load_annotations still maps it if a
# user-supplied table carries it).
ANNOTATION_FIELDS = "accession,id,protein_name,gene_primary,length,reviewed,go_id"

_AFDB_NAME = re.compile(r"^AF-(?P<acc>[A-Z0-9]+)-F(?P<frag>\d+)-model_(?P<ver>v\d+)")


@dataclass(frozen=True)
class AFDBEntry:
    """Identity of an AlphaFold DB model file."""

    accession: str
    fragment: int
    version: str

    @property
    def target_id(self) -> str:
        return f"AF-{self.accession}-F{self.fragment}-model_{self.version}"


def parse_afdb_name(name: str) -> AFDBEntry:
    """``AF-P69905-F1-model_v6.pdb.gz`` -> ``AFDBEntry('P69905', 1, 'v6')``."""
    match = _AFDB_NAME.match(Path(name).name)
    if match is None:
        raise ValueError(f"not an AlphaFold DB model name: {name!r}")
    return AFDBEntry(match["acc"], int(match["frag"]), match["ver"])


def bulk_url(version: str = AFDB_VERSION) -> str:
    return AFDB_BULK_URL.format(
        proteome=HUMAN_PROTEOME_ID, taxon=HUMAN_TAXON, version=version
    )


def download_structures(
    dest: str | Path,
    limit: int | None = None,
    version: str = AFDB_VERSION,
    url: str | None = None,
    timeout: float = 120.0,
    progress_every: int = 2000,
) -> list[Path]:
    """Stream the AFDB proteome tar, keeping the gzipped PDB of each entry.

    Parameters
    ----------
    dest
        Directory for the ``AF-*.pdb.gz`` files.
    limit
        Stop after this many structures.  ``None`` takes the whole proteome
        (~23k models including multi-fragment entries, 5.2 GB of transfer).
    """
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    url = url or bulk_url(version)
    written: list[Path] = []
    with requests.get(url, stream=True, timeout=timeout) as response:
        response.raise_for_status()
        response.raw.decode_content = True
        # tarfile reads the stream in 512-byte blocks; against a raw socket that
        # is one request per block and throughput collapses to tens of KB/s, so
        # interpose a megabyte-sized buffer (5.2 GB at ~6 MB/s is ~15 min).
        stream = io.BufferedReader(response.raw, buffer_size=1 << 22)
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                if not member.isfile() or not member.name.endswith(".pdb.gz"):
                    continue
                extracted = tar.extractfile(member)
                if extracted is None:
                    continue
                out = dest / Path(member.name).name
                if out.exists() and out.stat().st_size:
                    written.append(out)  # resume: keep what is already staged
                else:
                    with open(out, "wb") as handle:
                        shutil.copyfileobj(extracted, handle)
                    written.append(out)
                if progress_every and len(written) % progress_every == 0:
                    print(f"  {len(written)} structures", flush=True)
                if limit is not None and len(written) >= limit:
                    break
    return written


def build_foldseek_db(
    structure_dir: str | Path,
    db_path: str | Path,
    threads: int | None = None,
    foldseek: str = "foldseek",
) -> Path:
    """Run ``foldseek createdb`` over a directory of structures."""
    structure_dir = Path(structure_dir)
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [foldseek, "createdb", str(structure_dir), str(db_path)]
    if threads:
        cmd += ["--threads", str(threads)]
    subprocess.run(cmd, check=True)
    return db_path


def fetch_annotations(
    path: str | Path,
    proteome: str = HUMAN_PROTEOME_ID,
    fields: str = ANNOTATION_FIELDS,
    retries: int = 3,
    page_size: int = 500,
    timeout: float = 120.0,
) -> Path:
    """Download the UniProt annotation table for the proteome as TSV.

    The human reference proteome is ~264k UniProtKB entries (~55 MB of TSV).
    The ``/stream`` endpoint delivers that in one chunked response and is by far
    the fastest route, but the connection does drop part-way
    (``IncompleteRead``), and a truncated table is worse than none: the rows are
    valid, so nothing downstream notices the missing accessions.  Each attempt
    is therefore written to a temporary file and accepted only if the row count
    matches the ``x-total-results`` header; the paginated ``/search`` cursor is
    the fallback when the stream will not complete.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    params = {"query": f"(proteome:{proteome})", "fields": fields, "format": "tsv"}

    for attempt in range(1, retries + 1):
        try:
            rows = _fetch_stream(path, params, timeout=timeout)
        except (requests.RequestException, _Truncated) as error:
            print(f"  stream attempt {attempt}/{retries} failed: {error}", flush=True)
            if attempt < retries:
                time.sleep(min(2 ** attempt, 30))
            continue
        print(f"  {rows} annotation rows")
        return path

    print("  falling back to paginated download", flush=True)
    rows = _fetch_paginated(path, dict(params, size=page_size), timeout=timeout)
    print(f"  {rows} annotation rows")
    return path


class _Truncated(RuntimeError):
    """A download ended with fewer rows than UniProt reported."""


def _partial(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".partial")


def _fetch_stream(path: Path, params: dict, timeout: float) -> int:
    """One attempt at the chunked ``/stream`` endpoint.  Returns the row count."""
    partial = _partial(path)
    rows = 0
    with requests.get(
        UNIPROT_STREAM_URL, params=params, stream=True, timeout=timeout
    ) as response:
        response.raise_for_status()
        expected = response.headers.get("x-total-results")
        with open(partial, "w", encoding="utf-8") as handle:
            for chunk in response.iter_lines(chunk_size=1 << 20, decode_unicode=True):
                handle.write(chunk + "\n")
                rows += 1
    rows = max(rows - 1, 0)  # discount the header line
    if expected is not None and rows != int(expected):
        partial.unlink(missing_ok=True)
        raise _Truncated(f"{rows} rows written, {expected} expected")
    partial.replace(path)
    return rows


def _fetch_paginated(path: Path, params: dict, timeout: float, retries: int = 5) -> int:
    """Walk the ``/search`` cursor, following ``Link: ...; rel="next"``."""
    partial = _partial(path)
    url: str | None = UNIPROT_SEARCH_URL
    query: dict | None = params
    pages = rows = 0
    with open(partial, "w", encoding="utf-8") as handle:
        while url:
            for attempt in range(1, retries + 1):
                try:
                    response = requests.get(url, params=query, timeout=timeout)
                    response.raise_for_status()
                    text = response.text
                    break
                except requests.RequestException as error:
                    if attempt == retries:
                        raise RuntimeError(
                            f"UniProt page {pages + 1} failed after {retries} "
                            f"attempts: {error}"
                        ) from error
                    time.sleep(min(2 ** attempt, 30))
            lines = text.splitlines()
            if pages:  # the header repeats on every page
                lines = lines[1:]
            if lines:
                handle.write("\n".join(lines) + "\n")
                rows += len(lines)
            pages += 1
            url = response.links.get("next", {}).get("url")
            query = None  # the cursor URL already carries the query
    partial.replace(path)
    return rows


def load_annotations(path: str | Path) -> pd.DataFrame:
    """Read a cached UniProt TSV into a frame keyed by ``accession``."""
    frame = pd.read_csv(path, sep="\t", dtype=str)
    renames = {
        "Entry": "accession",
        "Entry Name": "entry_name",
        "Protein names": "protein_name",
        "Gene Names (primary)": "gene",
        "Length": "uniprot_length",
        "Reviewed": "reviewed",
        "Function [CC]": "function",
        "Gene Ontology IDs": "go_ids",
    }
    frame = frame.rename(columns={k: v for k, v in renames.items() if k in frame})
    if "accession" not in frame:
        raise ValueError(f"{path} has no UniProt 'Entry' column")
    keep = [c for c in renames.values() if c in frame]
    return frame[keep].drop_duplicates("accession")
