"""AFDB naming, bulk URL and UniProt annotation handling."""

from __future__ import annotations

import pytest

from atomflow_proteome import proteome_db


def test_parse_afdb_name():
    entry = proteome_db.parse_afdb_name("AF-P69905-F1-model_v6.pdb.gz")
    assert (entry.accession, entry.fragment, entry.version) == ("P69905", 1, "v6")
    assert entry.target_id == "AF-P69905-F1-model_v6"
    assert proteome_db.parse_afdb_name("/db/AF-Q8WZ42-F12-model_v4.cif.gz").fragment == 12


@pytest.mark.parametrize("name", ["1abc.pdb", "design_0.pdb", "AF-P69905.pdb"])
def test_parse_afdb_name_rejects_other_files(name):
    with pytest.raises(ValueError, match="not an AlphaFold DB model name"):
        proteome_db.parse_afdb_name(name)


def test_bulk_url_is_the_human_reference_proteome():
    url = proteome_db.bulk_url("v6")
    assert url.endswith("UP000005640_9606_HUMAN_v6.tar")
    assert proteome_db.HUMAN_PROTEOME_ID == "UP000005640"


def test_load_annotations_renames_columns(annotation_tsv):
    frame = proteome_db.load_annotations(annotation_tsv)
    assert list(frame.columns[:4]) == ["accession", "entry_name", "protein_name", "gene"]
    assert frame.set_index("accession").loc["Q8WZ42", "gene"] == "TTN"
    assert len(frame) == 3


def test_load_annotations_requires_entry_column(tmp_path):
    bad = tmp_path / "bad.tsv"
    bad.write_text("Gene\tLength\nTTN\t34350\n")
    with pytest.raises(ValueError, match="no UniProt 'Entry' column"):
        proteome_db.load_annotations(bad)
