import numpy as np
import pytest

from atomflow_eval import conformer, io
from conftest import build_backbone, write_backbone_pdb


def test_vdw_radii_lookup_and_default():
    radii = conformer.vdw_radii(["C", "n", "ZN", "Xx"])
    assert radii[0] == conformer.VDW_RADII["C"]
    assert radii[1] == conformer.VDW_RADII["N"]
    assert radii[2] == conformer.VDW_RADII["ZN"]
    assert radii[3] == conformer.DEFAULT_VDW


def test_clash_count_on_a_constructed_pair():
    # Two carbons at 2.0 A: r_C + r_C = 3.4, so a clash at any tolerance below 1.4.
    protein = np.array([[0.0, 0.0, 0.0]])
    ligand = np.array([[2.0, 0.0, 0.0]])
    assert conformer.clash_count(protein, ["C"], ligand, ["C"], tolerance=0.5) == 1
    assert conformer.clash_count(protein, ["C"], ligand, ["C"], tolerance=1.5) == 0


def test_clash_count_is_zero_for_well_separated_atoms():
    protein = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    ligand = np.array([[20.0, 0.0, 0.0]])
    assert conformer.clash_count(protein, ["C", "N"], ligand, ["O"]) == 0


def test_clash_count_counts_every_offending_pair():
    protein = np.zeros((3, 3))
    ligand = np.array([[1.0, 0.0, 0.0], [1.2, 0.0, 0.0]])
    assert conformer.clash_count(protein, ["C"] * 3, ligand, ["C", "C"]) == 6


def test_clash_count_handles_empty_input():
    assert conformer.clash_count(np.zeros((0, 3)), [], np.zeros((2, 3)), ["C", "C"]) == 0


def test_strain_energy_is_near_zero_for_a_uff_relaxed_conformer(ligand):
    # Strain is measured against the same force field it is relaxed with, so the
    # pose has to be a UFF minimum for the strain to vanish.
    from rdkit import Chem
    from rdkit.Chem import AllChem

    relaxed = Chem.AddHs(Chem.Mol(ligand), addCoords=True)
    AllChem.UFFOptimizeMolecule(relaxed, maxIters=2000)
    assert conformer.strain_energy(relaxed) == pytest.approx(0.0, abs=0.1)


def test_strain_energy_is_positive_for_a_distorted_conformer(ligand):
    from rdkit import Chem

    distorted = Chem.Mol(ligand)
    conf = distorted.GetConformer()
    position = conf.GetAtomPosition(0)
    conf.SetAtomPosition(0, (position.x + 0.5, position.y, position.z))
    assert conformer.strain_energy(distorted) > conformer.strain_energy(ligand)
    assert conformer.strain_energy(distorted) > 0.0


def make_structure(coords, elements, names=None, res="ALA"):
    coords = np.asarray(coords, dtype=np.float64)
    size = coords.shape[0]
    return io.Structure(
        coords=coords,
        atom_name=np.asarray(names or ["CA"] * size, dtype="<U4"),
        element=np.asarray([e.upper() for e in elements], dtype="<U2"),
        res_name=np.asarray([res] * size, dtype="<U3"),
        res_seq=np.arange(1, size + 1),
        chain_id=np.asarray(["A"] * size, dtype="<U4"),
        hetero=np.zeros(size, dtype=bool),
    )


def test_interactions_count_a_polar_contact(ligand):
    # Place a protein oxygen 3.0 A from the ligand hydroxyl oxygen.
    coords = io.ligand_coords(ligand)
    elements = io.ligand_elements(ligand)
    oxygen = coords[np.flatnonzero(elements == "O")[0]]
    protein = make_structure([oxygen + np.array([3.0, 0.0, 0.0])], ["O"], names=["OD1"])
    counts = conformer.count_interactions(protein, ligand)
    # The ligand hydroxyl carries a hydrogen, so it registers as a donor.
    assert counts.hbond_donor >= 1
    assert counts.total() >= counts.hbond_donor


def test_interactions_count_a_hydrophobic_contact(ligand):
    coords = io.ligand_coords(ligand)
    elements = io.ligand_elements(ligand)
    carbon = coords[np.flatnonzero(elements == "C")[0]]
    protein = make_structure([carbon + np.array([4.0, 0.0, 0.0])], ["C"], names=["CB"])
    counts = conformer.count_interactions(protein, ligand)
    assert counts.hydrophobic >= 1
    assert counts.hbond_donor == 0 and counts.hbond_acceptor == 0


def test_interactions_are_zero_for_a_distant_protein(ligand):
    protein = make_structure([[100.0, 0.0, 0.0]], ["O"])
    counts = conformer.count_interactions(protein, ligand)
    assert counts.total() == 0


def test_ca_clash_count_is_zero_for_an_ideal_helix(helix):
    assert conformer.ca_clash_count(helix[1]) == 0


def test_ca_clash_count_detects_overlapping_turns():
    ca = np.array([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [7.6, 0.0, 0.0], [0.5, 0.0, 0.0]])
    assert conformer.ca_clash_count(ca, min_distance=3.8, separation=2) >= 1


def test_ca_clash_count_ignores_sequence_neighbours():
    ca = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert conformer.ca_clash_count(ca, min_distance=3.8, separation=3) == 0


def test_backbone_violations_are_zero_for_ideal_geometry(helix_pdb):
    result = conformer.backbone_violations(io.load_structure(helix_pdb))
    assert result.n_residues == 30
    assert result.total_violations() == 0
    assert result.c_n_loss_mean == pytest.approx(0.0)
    assert result.ca_c_n_loss_mean == pytest.approx(0.0)
    assert result.c_n_ca_loss_mean == pytest.approx(0.0)


def test_backbone_violations_flag_a_stretched_peptide_bond(tmp_path):
    n, ca, c = build_backbone(10)
    # Pull residue 6 onwards away along the chain axis, stretching one C-N bond.
    n[5:] += np.array([1.0, 0.0, 0.0])
    ca[5:] += np.array([1.0, 0.0, 0.0])
    c[5:] += np.array([1.0, 0.0, 0.0])
    path = write_backbone_pdb(tmp_path / "stretched.pdb", n, ca, c)
    result = conformer.backbone_violations(io.load_structure(path))
    assert result.c_n_length_violations == 1
    assert result.c_n_loss_mean > 0.0


def test_backbone_violations_count_chain_crossings(tmp_path):
    n, ca, c = build_backbone(20)
    # Fold the chain back on itself so distant CA atoms coincide.
    n[10:] = n[:10][::-1] + 0.3
    ca[10:] = ca[:10][::-1] + 0.3
    c[10:] = c[:10][::-1] + 0.3
    path = write_backbone_pdb(tmp_path / "folded.pdb", n, ca, c)
    result = conformer.backbone_violations(io.load_structure(path))
    assert result.ca_clashes > 0


def test_posecheck_backend_is_optional(helix_pdb, ligand):
    pytest.importorskip("posecheck")
    result = conformer.posecheck_metrics(helix_pdb, ligand)
    assert set(result) == {"clash", "strain", "interactions"}
