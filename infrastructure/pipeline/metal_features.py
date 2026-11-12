"""Metal descriptor block (module 2 - feature extraction).

The problem this solves: with `enable_sequence: False` the shipped model drops the
element one-hot, so the only per-atom chemistry reaching a weight matrix is the 80-bit
RDKit descriptor block - in which Zn2+, Mg2+ and Ca2+ are bit-identical. A metal is, to
the current network, an uncharacterised point with no bonds.

Rather than switch the 140-wide element one-hot back on (which would make 79 metal slots
near-zero-shot each), this adds a compact block of real chemistry that GENERALISES across
metals: a model that learns "hard, small, prefers 4-coordinate tetrahedral" transfers to a
metal it has seen twice.

The block is appended at the END of seq_feat, which makes the checkpoint surgery a clean
append of zero columns (see metal_surgery.py) rather than an insertion that would shift
every existing feature's column mapping.

IMPORTANT, per DATA_REQUIREMENTS.md: formal charge and oxidation state are DIFFERENT
quantities and are kept in separate slots. Oxidation state is never inferred from the
graph - it is carried only if supplied, and flagged unknown otherwise.

The table below is curated reference chemistry, approximate by design: it exists to give
the network a usable prior, not to be a reference work. Radii are ionic radii for the
common oxidation state in roughly octahedral coordination; hardness is Pearson absolute
hardness. Values are deliberately in one reviewable place so a chemist can correct them.

Every row is audited by tests/test_metal_table_consistency.py, which checks geometry
against coordination number, group and period against the atomic number, the d-electron
count against group minus oxidation state, and the ionic radius against the Shannon
(1976) effective CN-6 value. The conventions that audit enforces:
  * ionic radii are Shannon effective radii at CN 6, high spin where the spin states
    differ, even for rows whose preferred coordination number is not 6;
  * d_electrons is the VALENCE d count, so s- and p-block rows carry 0 - Sn(II) and
    Pb(II) do have a filled core d shell, but that is not what this field means;
  * geometry and preferred coordination number must agree, with "other" the escape hatch
    for coordination numbers that name no single geometry.
The hardness column agrees with published Pearson absolute hardness for the listed ion on
the s-block, group 10-12 and p-block rows. The values on V(IV), Cr(III), Mo(VI), W(VI),
Ru(II) and Rh(III) were NOT checked against a numeric source and may belong to a different
oxidation state (Cr(III) in particular looks like a Cr(II) value). They are left alone
rather than replaced with a guess; hardness is a soft prior, not a geometric constraint.
"""
import numpy as np

GEOMETRIES = ["tetrahedral", "square_planar", "octahedral", "linear", "other"]

# element: (group, period, common_oxidation_state, d_electrons, ionic_radius_A,
#           preferred_coordination_number, geometry, hardness_eV)
METAL_TABLE = {
    "LI": (1,  2, 1,  0, 0.76, 4, "tetrahedral",   35.1),
    "NA": (1,  3, 1,  0, 1.02, 6, "octahedral",    21.1),
    "K":  (1,  4, 1,  0, 1.38, 6, "octahedral",    13.6),
    "MG": (2,  3, 2,  0, 0.72, 6, "octahedral",    32.5),
    "CA": (2,  4, 2,  0, 1.00, 7, "other",         19.5),
    "SR": (2,  5, 2,  0, 1.18, 8, "other",         16.3),
    "BA": (2,  6, 2,  0, 1.35, 8, "other",         12.8),
    "V":  (5,  4, 4,  1, 0.58, 6, "octahedral",     7.3),
    "CR": (6,  4, 3,  3, 0.62, 6, "octahedral",     7.2),
    "MN": (7,  4, 2,  5, 0.83, 6, "octahedral",     9.0),
    "FE": (8,  4, 2,  6, 0.78, 6, "octahedral",     7.2),
    "CO": (9,  4, 2,  7, 0.75, 6, "octahedral",     8.2),
    "NI": (10, 4, 2,  8, 0.69, 6, "octahedral",     8.5),
    # Cu(II): CN 4 with square_planar, not CN 5. Square planar IS four-coordinate, so
    # the old pair could not both be right. Protein Cu(II) is 4-6 coordinate with
    # Jahn-Teller elongation of the axial pair: the equatorial four is the real geometric
    # preference and the axial pair is the weak, variable part. The 4-coordinate reading
    # keeps that information; CN 6 with "other" would discard the planarity and make Cu
    # geometrically indistinguishable from Ca, Pb and Sn (audit 2026-11).
    "CU": (11, 4, 2,  9, 0.73, 4, "square_planar",  8.3),
    "ZN": (12, 4, 2, 10, 0.74, 4, "tetrahedral",   10.9),
    "MO": (6,  5, 6,  0, 0.59, 6, "octahedral",     6.6),
    "W":  (6,  6, 6,  0, 0.60, 6, "octahedral",     6.5),
    # Ru(II): Shannon has no Ru(II) entry; 0.68 A is the Shannon Ru(III) CN-6 radius,
    # carried as a proxy and reported as unverified by the consistency test.
    "RU": (8,  5, 2,  6, 0.68, 6, "octahedral",     6.3),
    "RH": (9,  5, 3,  6, 0.67, 6, "octahedral",     6.0),
    "PD": (10, 5, 2,  8, 0.86, 4, "square_planar",  6.8),
    "AG": (11, 5, 1, 10, 1.15, 2, "linear",         6.9),
    "CD": (12, 5, 2, 10, 0.95, 6, "octahedral",    10.3),
    "PT": (10, 6, 2,  8, 0.80, 4, "square_planar",  8.0),
    "AU": (11, 6, 1, 10, 1.37, 2, "linear",         5.6),
    "HG": (12, 6, 2, 10, 1.02, 2, "linear",         7.7),
    "PB": (14, 6, 2,  0, 1.19, 6, "other",          8.5),
    # Sn(II): Shannon tabulates no CN-6 radius (only CN 8 = 1.22 A), so the former 1.18 A
    # was a CN-8-sized number sitting in a CN-6 column. 1.02 A is the CN-6 value reported
    # by "On the effective ionic radii for the tin(II) cation", ADS 2022JPCS..17110992S
    # (J. Phys. Chem. Solids 171, 110992). PROVENANCE: that value was read off the search
    # summary of the paper, not its full text, and a second source in the same search gave
    # 0.96 A -- so treat this row as provisional to about +/-0.06 A until someone reads the
    # article. It is still far closer to a CN-6 radius than 1.18 A was (audit 2026-11).
    "SN": (14, 5, 2,  0, 1.02, 6, "other",          7.9),
}
TRANSITION = {"V","CR","MN","FE","CO","NI","CU","ZN","MO","W","RU","RH","PD","AG","CD",
              "PT","AU","HG"}
DONOR_ELEMENTS = {"N", "O", "S", "SE", "P", "C", "CL", "BR", "I"}

# Field layout. Order is fixed; FIELDS is the single source of truth for METAL_FEAT_DIM.
FIELDS = [
    "is_metal", "is_transition_metal", "group_norm", "period_norm",
    "formal_charge_norm", "oxidation_state_known", "oxidation_state_norm",
    "d_electrons_norm", "ionic_radius_norm", "pref_coord_num_norm", "hardness_norm",
    "is_donor_candidate", "degree_norm",
] + ["geom_" + g for g in GEOMETRIES]
METAL_FEAT_DIM = len(FIELDS)          # 18


def atom_metal_features(element, formal_charge=0, degree=0, oxidation_state=None):
    """One atom -> METAL_FEAT_DIM floats. Non-metals get a near-zero vector."""
    el = (element or "").strip().upper()
    v = np.zeros(METAL_FEAT_DIM, dtype=np.float32)
    f = {k: i for i, k in enumerate(FIELDS)}
    v[f["degree_norm"]] = min(degree, 8) / 8.0
    v[f["formal_charge_norm"]] = max(-4, min(4, formal_charge)) / 4.0
    if el in DONOR_ELEMENTS:
        v[f["is_donor_candidate"]] = 1.0
    row = METAL_TABLE.get(el)
    if row is None:
        return v
    group, period, ox, dele, radius, cn, geom, hard = row
    v[f["is_metal"]] = 1.0
    v[f["is_transition_metal"]] = 1.0 if el in TRANSITION else 0.0
    v[f["group_norm"]] = group / 18.0
    v[f["period_norm"]] = period / 7.0
    # Oxidation state is only ever carried when supplied; the table's common value is a
    # prior, not a measurement, so it is marked unknown unless the caller provides one.
    if oxidation_state is not None:
        v[f["oxidation_state_known"]] = 1.0
        v[f["oxidation_state_norm"]] = max(-2, min(8, oxidation_state)) / 8.0
    v[f["d_electrons_norm"]] = dele / 10.0
    v[f["ionic_radius_norm"]] = radius / 2.0
    v[f["pref_coord_num_norm"]] = cn / 8.0
    v[f["hardness_norm"]] = min(hard, 40.0) / 40.0
    v[f["geom_" + geom]] = 1.0
    return v


def mol_metal_features(mol, oxidation_states=None):
    """RDKit mol -> [n_atoms, METAL_FEAT_DIM]. oxidation_states: {atom_idx: int}."""
    ox = oxidation_states or {}
    return np.stack([
        atom_metal_features(a.GetSymbol(), a.GetFormalCharge(), a.GetTotalDegree(),
                            ox.get(a.GetIdx()))
        for a in mol.GetAtoms()
    ]) if mol.GetNumAtoms() else np.zeros((0, METAL_FEAT_DIM), dtype=np.float32)


def complex_metal_features(n_protein_tokens, mol, oxidation_states=None):
    """Full-complex block: protein tokens are zero, ligand tokens carry the descriptor.

    Token order matches AtomFlow's: ligand atoms then protein residues, or the reverse,
    depending on entity order - the caller supplies the protein count and concatenates in
    whatever order the rest of the feature assembly uses.
    """
    lig = mol_metal_features(mol, oxidation_states)
    prot = np.zeros((n_protein_tokens, METAL_FEAT_DIM), dtype=np.float32)
    return prot, lig


def describe(vec):
    """Human-readable readout of one feature vector, for the critique and for review."""
    return {k: round(float(x), 4) for k, x in zip(FIELDS, vec) if x != 0}

def attach_to_batch(feats, mol, oxidation_states=None, entity_type_key="entity_type",
                    molecule_column=1):
    """Add a `metal_feat` [NUM_TOKEN, METAL_FEAT_DIM] block to a finished feature dict.

    This runs AFTER the feature pipeline rather than inside it, so the vendored data
    pipeline needs no edit: the only change in AtomFlow itself is the embedder reading
    the key. Protein tokens get zeros; molecule tokens get the ligand descriptor in
    ligand-atom order.

    `entity_type` is a per-token one-hot over (protein, molecule), so it tells us exactly
    which rows are ligand without assuming the two entities are contiguous or which comes
    first. The ligand rows are filled in RDKit atom order, which is the order the molecule
    entity used to emit its tokens.
    """
    import numpy as np, torch
    et = feats[entity_type_key]
    et_np = et.detach().cpu().numpy() if hasattr(et, "detach") else np.asarray(et)
    mol_rows = np.where(et_np[..., molecule_column] > 0.5)[0]
    n_tokens = et_np.shape[0]
    block = np.zeros((n_tokens, METAL_FEAT_DIM), dtype=np.float32)
    lig = mol_metal_features(mol, oxidation_states)
    if len(mol_rows) != len(lig):
        raise ValueError(
            f"ligand token count {len(mol_rows)} != ligand atom count {len(lig)}; "
            "the metal block would be misaligned with the tokens it describes")
    block[mol_rows] = lig
    feats = dict(feats)
    feats["metal_feat"] = torch.from_numpy(block)
    return feats, {"n_tokens": int(n_tokens), "n_ligand_tokens": int(len(mol_rows)),
                   "n_metal_atoms": int((lig[:, FIELDS.index("is_metal")] > 0).sum()),
                   "metal_feat_dim": METAL_FEAT_DIM}
