"""Rank human-proteome proteins by structural similarity to ATOMFLOW designs.

The released ATOMFLOW model emits backbone frames and a distogram only -- it has
no amino-acid output head -- so a generated binder carries no sequence.  Any
"which natural protein does this design resemble?" question is therefore a
*structural* one, answered here by Foldseek TM-align search against the
AlphaFold DB human proteome (UniProt reference proteome UP000005640), with
optional exact TM-align rescoring of the top hits.

Entry points
------------
``atomflow-proteome fetch-db``   download AFDB human proteome + build Foldseek DB
``atomflow-proteome rank``       rank the proteome against ATOMFLOW output PDBs
``atomflow-proteome capabilities`` report which backends this environment has
"""

from atomflow_proteome.design_io import Design, read_design, read_designs
from atomflow_proteome.foldseek_search import (
    FOLDSEEK_COLUMNS,
    foldseek_available,
    foldseek_version,
    read_m8,
    search,
)
from atomflow_proteome.proteome_db import (
    HUMAN_PROTEOME_ID,
    AFDBEntry,
    build_foldseek_db,
    download_structures,
    fetch_annotations,
    load_annotations,
    parse_afdb_name,
)
from atomflow_proteome.ranking import rank_design, rank_designs, write_ranking

__version__ = "0.1.0"

__all__ = [
    "AFDBEntry",
    "Design",
    "FOLDSEEK_COLUMNS",
    "HUMAN_PROTEOME_ID",
    "build_foldseek_db",
    "download_structures",
    "fetch_annotations",
    "foldseek_available",
    "foldseek_version",
    "load_annotations",
    "parse_afdb_name",
    "rank_design",
    "rank_designs",
    "read_design",
    "read_designs",
    "read_m8",
    "search",
    "write_ranking",
]
