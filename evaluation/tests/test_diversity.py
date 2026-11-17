import numpy as np
import pytest

from atomflow_eval import diversity


def block_matrix(sizes, within=0.9, between=0.2):
    total = sum(sizes)
    matrix = np.full((total, total), between)
    start = 0
    for size in sizes:
        matrix[start:start + size, start:start + size] = within
        start += size
    np.fill_diagonal(matrix, 1.0)
    return matrix


def test_identical_structures_form_one_cluster():
    matrix = np.ones((5, 5))
    counts = diversity.cluster_counts(matrix, thresholds=(0.1, 0.3, 0.5))
    assert set(counts.values()) == {1}


def test_orthogonal_structures_form_singletons():
    matrix = np.eye(4)
    counts = diversity.cluster_counts(matrix, thresholds=(0.1, 0.5))
    assert counts[0.1] == 4
    assert counts[0.5] == 4


def test_two_blocks_are_resolved_at_the_right_threshold():
    # Within a block the difference is 1 - 0.9 = 0.1; across blocks it is 0.8.
    matrix = block_matrix([4, 3], within=0.9, between=0.2)
    counts = diversity.cluster_counts(matrix, thresholds=(0.05, 0.2, 0.9))
    assert counts[0.05] == 7    # below the within-block difference: all singletons
    assert counts[0.2] == 2     # blocks merge internally, stay apart from each other
    assert counts[0.9] == 1     # above the between-block difference: one cluster


def test_cluster_count_is_monotone_in_the_threshold():
    rng = np.random.default_rng(2026)
    matrix = rng.uniform(0.0, 1.0, size=(12, 12))
    matrix = 0.5 * (matrix + matrix.T)
    np.fill_diagonal(matrix, 1.0)
    thresholds = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    counts = diversity.cluster_counts(matrix, thresholds)
    values = [counts[t] for t in thresholds]
    assert values == sorted(values, reverse=True)


def test_cluster_counts_handles_a_single_structure():
    assert diversity.cluster_counts(np.ones((1, 1)), thresholds=(0.5,)) == {0.5: 1}


def test_cluster_counts_validates_shape():
    with pytest.raises(ValueError, match="square"):
        diversity.cluster_counts(np.ones((3, 4)))


def test_pairwise_tm_matrix_is_symmetric_with_unit_diagonal(helix_pdb, sheet_pdb):
    pytest.importorskip("tmtools")
    matrix = diversity.pairwise_tm_matrix([helix_pdb, sheet_pdb, helix_pdb])
    assert matrix.shape == (3, 3)
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    # Two copies of the same helix are more similar than helix versus sheet.
    assert matrix[0, 2] > matrix[0, 1]


def test_diversity_curve_on_duplicates_collapses_to_one_cluster(helix_pdb):
    pytest.importorskip("tmtools")
    counts = diversity.diversity_curve([helix_pdb] * 3, thresholds=(0.3,))
    assert counts[0.3] == 1


def test_max_pdbtm_reads_the_best_hit(tmp_path):
    tsv = tmp_path / "hits.tsv"
    tsv.write_text("q\tt1\t0.412\t0.4\t0.42\t1e-5\n"
                   "q\tt2\t0.871\t0.8\t0.9\t1e-9\n"
                   "q\tt3\t0.233\t0.2\t0.25\t1e-2\n")
    assert diversity.max_pdbtm(tsv) == pytest.approx(0.871)


def test_max_pdbtm_of_an_empty_search_is_zero(tmp_path):
    tsv = tmp_path / "none.tsv"
    tsv.write_text("")
    assert diversity.max_pdbtm(tsv) == 0.0


def test_max_pdbtm_skips_unparsable_rows(tmp_path):
    tsv = tmp_path / "mixed.tsv"
    tsv.write_text("query\ttarget\talntmscore\n q\tt\t0.5\n")
    assert diversity.max_pdbtm(tsv) == pytest.approx(0.5)


def test_novelty_table_requires_its_columns():
    with pytest.raises(ValueError, match="missing columns"):
        diversity.novelty_table([{"ligand": "SAM", "sc_rmsd": 1.0}])
    frame = diversity.novelty_table([{"ligand": "SAM", "sc_rmsd": 1.0, "pdbtm": 0.6}])
    assert list(frame.columns) == ["ligand", "sc_rmsd", "pdbtm"]


def test_foldseek_adapter_reports_a_missing_binary(tmp_path):
    from atomflow_eval.external import ToolUnavailable, find_binary

    if find_binary("foldseek") is not None:
        pytest.skip("FoldSeek is installed on this machine")
    with pytest.raises(ToolUnavailable, match="FoldSeek"):
        diversity.foldseek_search(tmp_path / "q.pdb", tmp_path / "db")
