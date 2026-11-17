"""Conformer legitimacy: clash, strain, interactions and backbone violations.

The paper reports three PoseCheck metrics (section 5.2, appendix A.6):

* **Clash** - number of protein-ligand atom pairs closer than the sum of their
  van der Waals radii (lower is better).
* **Strain** - ligand internal energy before minus after relaxation (lower is
  better).
* **Interactions** - counts of hydrogen-bond acceptors, hydrogen-bond donors,
  van der Waals contacts and hydrophobic interactions (higher is better).

Each is implemented here in-process from coordinates and the molecular graph, so
the metrics run without PoseCheck installed; :func:`posecheck_metrics` drives the
reference implementation when it is available and should be preferred for
numbers quoted against the paper.

Also here: the backbone violation terms the paper uses as a sampling and
convergence criterion (appendix A.4, "counts of CA atom violation"), which follow
the AlphaFold2 flat-bottom definitions the released code calls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from atomflow_eval import io
from atomflow_eval.external import require_module

#: Bondi van der Waals radii in angstrom, with Rowland-Taylor updates for H.
VDW_RADII = {
    "H": 1.10, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
    "S": 1.80, "CL": 1.75, "BR": 1.85, "I": 1.98, "SE": 1.90, "B": 1.92,
    "SI": 2.10, "AS": 1.85, "ZN": 1.39, "FE": 2.00, "MG": 1.73, "CA": 2.31,
    "MN": 2.00, "CU": 1.40, "CO": 2.00, "NI": 1.63, "NA": 2.27, "K": 2.75,
    "HG": 1.55, "SN": 2.17, "PB": 2.02, "CD": 1.58, "MO": 2.00, "W": 2.00,
}
DEFAULT_VDW = 1.80

#: Atoms treated as apolar for the hydrophobic-interaction count.
HYDROPHOBIC_ELEMENTS = {"C", "S", "F", "CL", "BR", "I"}
#: Atoms treated as hydrogen-bond donors/acceptors on the heavy-atom criterion.
POLAR_ELEMENTS = {"N", "O", "S"}

# AlphaFold2 between-residue geometry constants (residue_constants.py).
C_N_BOND = (1.329, 1.341)          # (non-proline, proline)
C_N_BOND_STDDEV = (0.014, 0.016)
COS_CA_C_N = (-0.5203, 0.0353)     # (mean, stddev)
COS_C_N_CA = (-0.4473, 0.0311)


def vdw_radii(elements) -> np.ndarray:
    """Van der Waals radii for an array of element symbols."""
    return np.asarray([VDW_RADII.get(str(e).upper(), DEFAULT_VDW) for e in elements],
                      dtype=np.float64)


def clash_count(protein_coords, protein_elements, ligand_coords, ligand_elements,
                tolerance: float = 0.5) -> int:
    """Protein-ligand atom pairs closer than ``r_i + r_j - tolerance``.

    ``tolerance`` is PoseCheck's 0.5 A allowance, which keeps ordinary close
    contacts from being counted as clashes.  Pass ``tolerance=0.0`` for the
    literal "closer than the sum of the radii" reading.
    """
    protein_coords = np.asarray(protein_coords, dtype=np.float64)
    ligand_coords = np.asarray(ligand_coords, dtype=np.float64)
    if protein_coords.size == 0 or ligand_coords.size == 0:
        return 0
    r_p = vdw_radii(protein_elements)[:, None]
    r_l = vdw_radii(ligand_elements)[None, :]
    dist = np.linalg.norm(protein_coords[:, None, :] - ligand_coords[None, :, :], axis=-1)
    return int(np.count_nonzero(dist < (r_p + r_l - tolerance)))


def strain_energy(mol, conf_id: int = -1, max_iters: int = 200,
                  force_field: str = "UFF") -> float:
    """Ligand internal energy before minus after relaxation, in kcal/mol.

    The molecule is sanitized and protonated first, because a force field cannot
    be set up on the unsanitized, heavy-atom-only molecules the ATOMFLOW data
    pipeline emits.  Hydrogens are added with coordinates so that the pose energy
    refers to the generated heavy-atom geometry.
    """
    from rdkit import Chem
    from rdkit.Chem import AllChem

    work = Chem.Mol(mol)
    Chem.SanitizeMol(work)
    work = Chem.AddHs(work, addCoords=True)
    conf = work.GetConformer(conf_id)

    def make_field(target):
        if force_field.upper() == "UFF":
            return AllChem.UFFGetMoleculeForceField(target, confId=conf.GetId())
        props = AllChem.MMFFGetMoleculeProperties(target)
        if props is None:
            raise ValueError("MMFF parameters unavailable for this molecule")
        return AllChem.MMFFGetMoleculeForceField(target, props, confId=conf.GetId())

    field = make_field(work)
    if field is None:
        raise ValueError(f"{force_field} could not be set up for this molecule")
    pose_energy = float(field.CalcEnergy())
    field.Minimize(maxIts=max_iters)
    relaxed_energy = float(field.CalcEnergy())
    return pose_energy - relaxed_energy


@dataclass
class InteractionCounts:
    """Protein-ligand interaction counts (higher is better)."""

    hbond_donor: int        # ligand donates to a protein acceptor
    hbond_acceptor: int     # ligand accepts from a protein donor
    hydrophobic: int
    vdw_contact: int

    def total(self) -> int:
        return self.hbond_donor + self.hbond_acceptor + self.hydrophobic + self.vdw_contact

    def as_dict(self) -> dict:
        return asdict(self)


def count_interactions(protein: "io.Structure", ligand_mol, conf_id: int = -1,
                       hbond_cutoff: float = 3.5, hydrophobic_cutoff: float = 4.5,
                       vdw_tolerance: float = 0.5) -> InteractionCounts:
    """Geometric protein-ligand interaction counts.

    Criteria, chosen to follow ProLIF's defaults on heavy atoms only:

    * hydrogen bond - polar ligand atom within ``hbond_cutoff`` of a polar
      protein atom, split into donor and acceptor by whether the ligand atom
      carries an attached hydrogen or a lone pair (``GetTotalNumHs``);
    * hydrophobic - apolar ligand atom within ``hydrophobic_cutoff`` of an apolar
      protein atom;
    * van der Waals contact - any pair within ``r_i + r_j + vdw_tolerance`` that
      is not already counted as a clash.

    Angular criteria are not applied, because designed backbones from ATOMFLOW
    carry no side-chain hydrogens; treat these counts as a geometric proxy and
    use :func:`posecheck_metrics` where ProLIF's full criteria matter.
    """
    prot = protein.heavy()
    prot_coords = prot.coords
    prot_elements = np.asarray([str(e).upper() for e in prot.element])
    lig_coords = io.ligand_coords(ligand_mol, conf_id)
    lig_elements = io.ligand_elements(ligand_mol)
    heavy = lig_elements != "H"
    lig_coords = lig_coords[heavy]
    lig_elements = lig_elements[heavy]
    lig_atoms = [a for a in ligand_mol.GetAtoms() if a.GetSymbol().upper() != "H"]

    if prot_coords.size == 0 or lig_coords.size == 0:
        return InteractionCounts(0, 0, 0, 0)

    dist = np.linalg.norm(prot_coords[:, None, :] - lig_coords[None, :, :], axis=-1)
    radii_sum = vdw_radii(prot_elements)[:, None] + vdw_radii(lig_elements)[None, :]

    prot_polar = np.isin(prot_elements, list(POLAR_ELEMENTS))[:, None]
    lig_polar = np.isin(lig_elements, list(POLAR_ELEMENTS))[None, :]
    polar_pair = prot_polar & lig_polar & (dist < hbond_cutoff)

    has_h = np.asarray([a.GetTotalNumHs(includeNeighbors=True) > 0 for a in lig_atoms])[None, :]
    donor = int(np.count_nonzero(polar_pair & has_h))
    acceptor = int(np.count_nonzero(polar_pair & ~has_h))

    prot_apolar = np.isin(prot_elements, list(HYDROPHOBIC_ELEMENTS))[:, None]
    lig_apolar = np.isin(lig_elements, list(HYDROPHOBIC_ELEMENTS))[None, :]
    hydrophobic = int(np.count_nonzero(prot_apolar & lig_apolar & (dist < hydrophobic_cutoff)))

    contact = (dist < radii_sum + vdw_tolerance) & (dist >= radii_sum - 0.5)
    return InteractionCounts(hbond_donor=donor, hbond_acceptor=acceptor,
                             hydrophobic=hydrophobic,
                             vdw_contact=int(np.count_nonzero(contact)))


def posecheck_metrics(protein_pdb, ligand_mol) -> dict:
    """Clash, strain and interactions from the reference PoseCheck package."""
    posecheck = require_module("posecheck", "posecheck")
    checker = posecheck.PoseCheck()
    checker.load_protein_from_pdb(str(protein_pdb))
    checker.load_ligands_from_mols([ligand_mol])
    return {
        "clash": checker.calculate_clashes(),
        "strain": checker.calculate_strain_energy(),
        "interactions": checker.calculate_interactions(),
    }


# --------------------------------------------------------------------------
# Backbone violations (AlphaFold2 flat-bottom definitions)
# --------------------------------------------------------------------------

@dataclass
class BackboneViolations:
    """Counts and mean losses for peptide-bond geometry and steric overlap."""

    n_residues: int
    c_n_length_violations: int
    ca_c_n_angle_violations: int
    c_n_ca_angle_violations: int
    ca_clashes: int
    c_n_loss_mean: float
    ca_c_n_loss_mean: float
    c_n_ca_loss_mean: float

    def total_violations(self) -> int:
        return (self.c_n_length_violations + self.ca_c_n_angle_violations
                + self.c_n_ca_angle_violations + self.ca_clashes)

    def as_dict(self) -> dict:
        return asdict(self)


def ca_clash_count(ca_coords, min_distance: float = 3.8, separation: int = 2) -> int:
    """CA pairs separated by at least ``separation`` residues and closer than ``min_distance``.

    This is the "counts of CA atom violation" the paper uses as a convergence and
    sample-rejection criterion.  Consecutive CA atoms sit at ~3.8 A, so pairs
    closer than that which are not sequence neighbours indicate a fold passing
    through itself.
    """
    ca = np.asarray(ca_coords, dtype=np.float64)
    if ca.shape[0] < separation + 1:
        return 0
    dist = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=-1)
    i, j = np.triu_indices(ca.shape[0], k=separation)
    return int(np.count_nonzero(dist[i, j] < min_distance))


def backbone_violations(structure: "io.Structure", tolerance_factor: float = 12.0,
                        clash_min_distance: float = 3.8) -> BackboneViolations:
    """Peptide-bond length/angle violations and CA clashes for one structure.

    ``tolerance_factor`` is the number of standard deviations beyond which a bond
    length or angle counts as violated; 12 is the AlphaFold2 default that the
    released ATOMFLOW code passes as ``violation_tolerance_factor``.
    """
    from atomflow_eval.geometry import chain_breaks

    bb = io.backbone(structure)
    length = len(bb)
    bonded = ~chain_breaks(bb)
    if length < 2 or not np.any(bonded):
        return BackboneViolations(length, 0, 0, 0, ca_clash_count(bb.ca, clash_min_distance),
                                  0.0, 0.0, 0.0)

    c_prev, n_next = bb.c[:-1][bonded], bb.n[1:][bonded]
    ca_prev, ca_next = bb.ca[:-1][bonded], bb.ca[1:][bonded]
    is_proline = np.zeros(c_prev.shape[0], dtype=bool)  # residue names resolved below

    poly = structure.polymer()
    res_names = poly.res_name[poly.atom_name == "CA"]
    if res_names.shape[0] == length:
        is_proline = (res_names[1:][bonded] == "PRO")

    ideal = np.where(is_proline, C_N_BOND[1], C_N_BOND[0])
    stddev = np.where(is_proline, C_N_BOND_STDDEV[1], C_N_BOND_STDDEV[0])
    c_n = np.linalg.norm(c_prev - n_next, axis=1)
    c_n_error = np.abs(c_n - ideal)
    c_n_loss = np.maximum(c_n_error - tolerance_factor * stddev, 0.0)

    def unit(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    cos_ca_c_n = np.sum(unit(ca_prev - c_prev) * unit(n_next - c_prev), axis=1)
    cos_c_n_ca = np.sum(unit(c_prev - n_next) * unit(ca_next - n_next), axis=1)
    ca_c_n_error = np.abs(cos_ca_c_n - COS_CA_C_N[0])
    c_n_ca_error = np.abs(cos_c_n_ca - COS_C_N_CA[0])
    ca_c_n_loss = np.maximum(ca_c_n_error - tolerance_factor * COS_CA_C_N[1], 0.0)
    c_n_ca_loss = np.maximum(c_n_ca_error - tolerance_factor * COS_C_N_CA[1], 0.0)

    return BackboneViolations(
        n_residues=length,
        c_n_length_violations=int(np.count_nonzero(c_n_loss > 0)),
        ca_c_n_angle_violations=int(np.count_nonzero(ca_c_n_loss > 0)),
        c_n_ca_angle_violations=int(np.count_nonzero(c_n_ca_loss > 0)),
        ca_clashes=ca_clash_count(bb.ca, clash_min_distance),
        c_n_loss_mean=float(c_n_loss.mean()),
        ca_c_n_loss_mean=float(ca_c_n_loss.mean()),
        c_n_ca_loss_mean=float(c_n_ca_loss.mean()),
    )
