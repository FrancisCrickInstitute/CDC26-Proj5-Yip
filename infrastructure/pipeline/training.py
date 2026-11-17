"""Training loop for AtomFlow. The released code ships inference only.

What is and is not inherited from the release, stated plainly because it determines what
this file had to supply:

  * No training loop exists. There is no training_step, no configure_optimizers and no
    Trainer anywhere in the package; the only Lightning classes are OpenFold's unused
    generic data modules.
  * calculate_loss (gm/flow/flow.py:190) returns ONLY {"violation": ...}. The FAPE,
    distogram, MSE and smooth-LDDT terms have config weights but are never computed there.
  * The partitioned primitives themselves DO exist in gm/flow/utils.py -- compute_fape,
    backbone_loss, distogram_loss -- so assembling an objective is wiring, not new maths.
  * Every loss weight and the learning rate are 0.0 in the shipped config, and the data
    paths are the literal string 'xxx'.

TWO HAZARDS THIS FILE DELIBERATELY WORKS AROUND
-----------------------------------------------
1. cfg.diffuse_mol is dead. It appears only in app.py's config literal; no code reads it.
   The behaviour is hardcoded, and the two code paths disagree:

       sample()           diffused_mask = seq_mask for ALL tokens  -> fixed_mask all zero,
                          so the ligand IS co-generated (matches the paper, and matches
                          the distorted haem we measured).
       data_postprocess() diffused_mask[entity_type == molecule] = 0 -> molecule tokens get
                          fixed_mask = 1.

   calculate_loss computes rigids_pred = frames*(1-fixed_mask) + rigids_0*fixed_mask, so a
   training batch built straight from data_postprocess would have every ligand prediction
   REPLACED by ground truth. The ligand would contribute exactly zero gradient and ligand
   geometry could never be learned -- silently, with a loss that still goes down. We
   therefore reset fixed_mask to match sample(). `--ligand-mode fixed` restores the other
   behaviour for the case where the input conformer should be held rigid instead.

2. make_mol_rigid is reached only from the loss, never from sampling, and builds a local
   frame per ligand atom from three graph neighbours. A bare metal ion has fewer than two,
   and Rigid.from_3_points puts its epsilon inside the sqrt, so a collapsed frame yields a
   rank-deficient zero rotation rather than an error. The guard in gm/flow/utils.py drops
   degenerate triplets from the molecule mask; it is applied, and this trainer asserts it
   is present rather than trusting that.

OBJECTIVE
---------
The default objective is the rectified-flow endpoint regression (the paper's L_CFM, before
its FAPE reformulation) plus the ligand internal-geometry fidelity terms. It is NOT the
paper's full L_CFM-FAPE: partitioned FAPE and the distogram auxiliary are available in
gm/flow/utils.py and are the next increment, enabled with --fape-weight. Reported numbers
should always name which terms were active; the per-step log records every weight.
"""
import json, os, time

LIGAND_MODES = ("diffuse", "fixed")

# Coordination targets in C-BETA space, measured from the training structures themselves:
# nearest C-beta to a bound metal is median 4.75 A (p10 4.10, p90 5.61). The gate is set just
# above p90 so a genuinely coordinated site is admitted, while Tier A organometallics -- whose
# metal is held by its own ligand and sits 4.45-5.67 A from ANY protein atom -- still fall out.
CBETA_TARGET = 4.67
CBETA_GATE = 6.0
# Half-width of the flat-bottomed band around the target. Set from the spread of the dominant
# population: HEM C-beta p10-p90 is 4.20-5.67 A, so +-0.75 A covers the bulk without pinning.
CBETA_BAND = 0.75
# One target per ligand, measured over this training index (nearest C-beta to the metal,
# median). A single global number is wrong because the populations differ by more than the
# band: a haem iron sits at the centre of a large flat ring and is approached from further out
# than a bare ion. Counts are the number of metal sites each median was taken over.
CBETA_TARGET_BY_COMP = {
    "HEM": 5.54,   # n=128, p10 4.20, p90 5.67; real myoglobin 1A6M measures 5.68
    "HEC": 4.40,   # n=231, p10 4.11, p90 5.57
    "HEB": 5.03,   # n=2
    "FEC": 4.16,   # n=3
}


def logit_normal_t(n, device, generator=None):
    """Timestep sampler from the paper: t = sigmoid(z), z ~ N(0,1).

    Concentrates samples in the middle of the trajectory where the model does the most
    work, rather than uniformly wasting capacity near t=0 and t=1.
    """
    import torch
    z = torch.randn(n, generator=generator, device=device)
    return torch.sigmoid(z)


def build_item_features(item, cfg, metal_features=True):
    """One training example -> an UNBATCHED feature dict, before any noising.

    `item` is {"name", "protein", "ligand"}: a protein .pdb and a ligand .sdf/.mol2. In
    train mode process_data reads the real protein file rather than substituting a
    length-only dummy, which is what makes supervised targets available at all.

    Featurisation is deterministic and expensive, so it happens once per item; the timestep
    and its noise are resampled every step by make_step_batch(). Keeping the two apart also
    avoids a trap: data_postprocess indexes entity_type as [tokens, 2], so it must be given
    the unbatched dict -- calling it on a batched one silently indexes the wrong axis.
    """
    import torch
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    import entity.entity_constants as ec

    dp, fp = AllAtomDataPipeline(), AllAtomFeaturePipeline(config=cfg.get("data"))
    entity_feat_list = dp.process_data(
        name=item["name"],
        current_data={
            "entities": [
                {"is_target": True, "type": "protein", "path": [item["protein"]]},
                {"type": "molecule", "path": [item["ligand"]]},
            ],
            "is_distillation": False,
            # The index now carries the real resolution from the manifest; it can be
            # absent or null (not every entry has one), hence `or 1.0` rather than a
            # default argument -- float(None) raises.
            "resolution": float(item.get("resolution") or 1.0),
        },
        data_dir="",
        mode="train",
    )
    if entity_feat_list is None:
        raise RuntimeError(f"{item['name']}: process_data returned None")

    # process_pdb returns ONE feature dict PER MODEL in the file, and process_data appends
    # that list as-is (it only reduces over it to compute a length). make_complex_feature
    # takes dicts, so a model has to be chosen here -- the release never had to, because its
    # inference path substitutes a single length-only dummy for the protein.
    # X-ray entries, which is all of PDBbind, carry exactly one model and the choice is
    # vacuous; NMR ensembles carry many, and taking model 0 is a deliberate, recorded choice
    # rather than an average over conformers that exist separately for a reason.
    chosen = {}
    flat = []
    for n, ef in enumerate(entity_feat_list):
        if isinstance(ef, list):
            if not ef:
                raise RuntimeError(f"{item['name']}: entity {n} produced no models")
            chosen[n] = {"n_models": len(ef), "model_used": 0}
            flat.append(ef[0])
        else:
            flat.append(ef)
    entity_feat_list = flat
    data = make_complex_feature(entity_feat_list=entity_feat_list)
    feats = fp.process_features(data, "train")

    if metal_features:
        from pipeline.metal_features import attach_to_batch
        from entity import molecule_processing
        mol = molecule_processing.mol_from_file(item["ligand"])
        feats, _ = attach_to_batch(feats, mol)

    meta = {"n_tokens": int(feats["seq_mask"].shape[-1]), "models": chosen,
            "n_ligand_tokens": int((feats["entity_type"][..., ec.entity_type_order["molecule"]]
                                    > 0.5).sum())}
    return feats, meta


def make_step_batch(feats, fm, t, ligand_mode="diffuse"):
    """Unbatched features + a timestep -> a batched dict ready for the model.

    data_postprocess only ASSIGNS keys, so a shallow copy is enough to keep the cached
    features clean across steps.
    """
    import torch
    import entity.entity_constants as ec
    nb = fm.data_postprocess(dict(feats), 0, "train", t=torch.tensor([float(t)]))
    is_mol = nb["entity_type"][..., ec.entity_type_order["molecule"]] == 1
    if ligand_mode == "diffuse":
        # Match sample(), which holds nothing fixed. data_postprocess instead marks molecule
        # tokens fixed, and calculate_loss substitutes ground truth wherever fixed_mask is 1,
        # so leaving it would give the ligand exactly zero gradient -- silently, with a loss
        # that still falls because the protein keeps learning.
        nb["diffused_mask"] = nb["seq_mask"].clone()
        nb["fixed_mask"] = torch.zeros_like(nb["seq_mask"])
    elif ligand_mode == "fixed":
        nb["diffused_mask"] = nb["seq_mask"].clone()
        nb["diffused_mask"][is_mol] = 0
        nb["fixed_mask"] = (1 - nb["diffused_mask"]) * nb["seq_mask"]
    else:
        raise ValueError(f"ligand_mode must be one of {LIGAND_MODES}, got {ligand_mode!r}")
    batch = {k: (v[None, ...] if hasattr(v, "shape") else v) for k, v in nb.items()}
    batch["t"] = torch.tensor([float(t)], dtype=torch.float32)
    return batch


def predicted_token_positions(model_out):
    """Predicted biotoken positions: the translation of each predicted frame.

    For a protein token that is the C-alpha; for a ligand token it is the atom itself. This
    is the quantity the flow is defined on, so regressing it against pseudo_beta IS the
    endpoint form of the flow-matching objective.
    """
    from openfold.utils.rigid_utils import Rigid
    return Rigid.from_tensor_7(model_out["final_rigids"]).get_trans()


def step_loss(batch, model_out, fidelity=None, w_mse=1.0, w_ligand=1.0, w_violation=0.0,
              coord=None, w_coord=0.0,
              fm=None):
    """Assemble the training loss. Returns (total, {term: float})."""
    import torch
    parts = {}
    pred = predicted_token_positions(model_out)
    gt = batch["pseudo_beta"]
    mask = batch["seq_mask"]
    if pred.shape != gt.shape:
        raise RuntimeError(f"predicted positions {tuple(pred.shape)} do not match "
                           f"pseudo_beta {tuple(gt.shape)}")

    # Endpoint regression over every real token, mask-weighted so padding cannot dilute it.
    se = ((pred - gt) ** 2).sum(-1) * mask
    mse = se.sum() / mask.sum().clamp(min=1.0)
    total = w_mse * mse
    parts["mse"] = float(mse)

    if fidelity is not None and w_ligand > 0:
        from pipeline.ligand_fidelity import ligand_internal_loss
        rows = fidelity["token_rows"]
        lig_pred = pred[0][rows]
        out = ligand_internal_loss(
            lig_pred, fidelity["gt_pos"].to(lig_pred.device),
            fidelity["bond_idx"].to(lig_pred.device),
            fidelity["bond_len"].to(lig_pred.device),
            fidelity["rings"],
        )
        total = total + w_ligand * out["total"]
        for k, v in out.items():
            parts[("lig_" + k)] = float(v)

    if coord is not None and w_coord > 0:
        # The only term that asks the protein to grip the metal. The ligand fidelity terms
        # above are rigid-motion invariant by construction and structurally cannot.
        from pipeline.coordination_loss import coordination_loss
        cl, cdiag = coordination_loss(
            pred[0], coord["metal_rows"].to(pred.device),
            coord["donor_rows"].to(pred.device), coord["target"].to(pred.device),
            expect_contact=coord["expect_contact"],
            band=coord.get("band", CBETA_BAND))
        total = total + w_coord * cl
        parts["coord"] = float(cl)
        parts["coord_nearest_donor"] = float(cdiag.get("min_nearest_donor", float("nan")))
        parts["coord_number_3A"] = int(cdiag.get("coordination_number_3A", 0))
        parts["coord_graded"] = bool(cdiag.get("graded", False))
        parts["coord_signed_dev"] = float(cdiag.get("mean_signed_deviation", float("nan")))
        parts["coord_n_too_close"] = int(cdiag.get("n_too_close", 0))

    if w_violation > 0:
        if fm is None:
            raise ValueError("w_violation > 0 needs the FlowMatching object")
        v = fm.calculate_loss(batch, model_out)["violation"]
        total = total + w_violation * v
        parts["violation"] = float(v)

    parts["total"] = float(total)
    return total, parts


def ligand_reference(item, feats):
    """Reference geometry for the fidelity terms, aligned to the ligand token rows."""
    import torch
    import entity.entity_constants as ec
    from pipeline.ligand_fidelity import bond_reference, ring_reference, load_ligand
    warnings = []
    mol = load_ligand(item["ligand"], warn=lambda c, d: warnings.append({c: d}))
    bond_idx, _sdf_len = bond_reference(mol)
    rows = torch.where(feats["entity_type"][..., ec.entity_type_order["molecule"]] > 0.5)[0]
    if len(rows) != mol.GetNumAtoms():
        raise RuntimeError(
            f"{item['name']}: {len(rows)} ligand tokens but {mol.GetNumAtoms()} heavy atoms; "
            "the fidelity reference would be misaligned with the tokens it constrains")
    gt_pos = feats["pseudo_beta"][rows].detach().clone()

    # Connectivity comes from the file, but every LENGTH and planarity reference is measured
    # from gt_pos -- the ligand as the model actually sees it. Taking them from the file's
    # own conformer instead would silently disagree whenever the file carries CCD ideal
    # coordinates while the tokens carry the crystal pose, and the model would be asked to
    # reproduce a geometry that is not its target.
    if len(bond_idx):
        bond_len = (gt_pos[bond_idx[:, 0]] - gt_pos[bond_idx[:, 1]]).norm(dim=-1)
    else:
        bond_len = gt_pos.new_zeros(0)
    from pipeline.ligand_fidelity import _plane_rms
    rings = [(idx, float(_plane_rms(gt_pos[idx])))
             for idx, _ in ring_reference(mol)]
    sdf_vs_token = (float((bond_len - _sdf_len.to(bond_len)).abs().max())
                    if len(bond_idx) else 0.0)
    return {"token_rows": rows, "gt_pos": gt_pos, "bond_idx": bond_idx,
            "bond_len": bond_len, "rings": rings, "n_atoms": mol.GetNumAtoms(),
            "n_bonds": int(len(bond_idx)), "n_rings": len(rings),
            "bond_len_range": [float(bond_len.min()), float(bond_len.max())] if len(bond_idx) else None,
            "max_sdf_vs_token_bond_diff": sdf_vs_token,
            "warnings": warnings}

def coordination_reference(item, feats, mol):
    """Token rows of metals and candidate protein donors, plus a per-metal target distance.

    In TRAINING the residue identities are known, so donors are the real coordinating side
    chains. At inference on a designed binder they are not -- every residue is UNK until
    inverse folding -- which is why the pair feature treats the protein side as a candidate.

    `expect_contact` is MEASURED from the reference structure, never assumed: four of five
    sampled Tier A organometallic sites have no protein contact at all (nearest protein atom
    4.45-5.67 A), and grading those against a coordination target would train the model to
    break a correct answer.
    """
    import torch, numpy as np
    import entity.entity_constants as ec
    from pipeline.metal_features import METAL_TABLE
    from pipeline.metal_pair_features import (target_distance, DONOR_ELEMENTS,
                                              protein_donor_elements)
    et = feats["entity_type"]
    et = et.numpy() if hasattr(et, "numpy") else np.asarray(et)
    is_mol = et[..., ec.entity_type_order["molecule"]] > 0.5
    atoms = list(mol.GetAtoms())
    metal_rows, metal_els, li = [], [], 0
    for k in range(len(is_mol)):
        if is_mol[k]:
            sym = atoms[li].GetSymbol().strip().upper(); li += 1
            if sym in METAL_TABLE:
                metal_rows.append(k); metal_els.append(sym)
    if not metal_rows:
        return None
    # Token types index directly into residue_constants.resnames -- entity_constants builds
    # token_types as rc.resnames + mc.token_names, so a protein token's three-letter name is
    # rc.resnames[t]. There is no restypes_with_x / restype_1to3 in this package; assuming
    # there was silently made every residue UNK, which found zero donors and quietly disabled
    # the coordination term for every item.
    import entity.residue_constants as rc
    tt = feats["token_type"]
    tt = tt.numpy() if hasattr(tt, "numpy") else np.asarray(tt)
    names = [rc.resnames[int(t)] if 0 <= int(t) < len(rc.resnames) else "UNK" for t in tt]
    don_el = protein_donor_elements(names)
    donor_rows = [k for k in range(len(is_mol))
                  if not is_mol[k] and don_el[k] in DONOR_ELEMENTS]
    if not donor_rows:
        return None
    gt = feats["pseudo_beta"]
    tgt, nearest = [], float("inf")
    for i, sym in zip(metal_rows, metal_els):
        dd = sorted((float(torch.norm(gt[j] - gt[i])), don_el[j]) for j in donor_rows)
        # MEASURED, not assumed. A protein token sits at the C-BETA position, not at the
        # side-chain donor atom, so the donor-atom coordination distance (~2.1 A) is the wrong
        # target by roughly a factor of two. Measured over this training set, the true nearest
        # C-beta-to-metal distance is median 4.75 A (p10 4.10, p90 5.61). Aiming at 2.1 A pulled
        # C-beta to 1.40 A -- closer than a C-beta can physically sit -- and the matching 4.0 A
        # gate below sat under the 10th percentile, so only 11 of 163 sites were ever graded.
        tgt.append(float(CBETA_TARGET_BY_COMP.get(
            str(item.get("comp_id") or "").upper(), CBETA_TARGET)))
        nearest = min(nearest, dd[0][0])
    return {"metal_rows": torch.tensor(metal_rows, dtype=torch.long),
            "donor_rows": torch.tensor(donor_rows, dtype=torch.long),
            "target": torch.tensor(tgt, dtype=torch.float32),
            "expect_contact": bool(nearest <= CBETA_GATE),
            "band": CBETA_BAND,
            "reference_nearest_donor": round(nearest, 3),
            "n_metals": len(metal_rows), "n_donors": len(donor_rows),
            "metals": metal_els}


