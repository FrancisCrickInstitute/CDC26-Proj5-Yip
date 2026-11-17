"""Differentiable metal-coordination loss: the term that asks the protein to grip the metal.

WHY THIS IS THE DECISIVE TERM
-----------------------------
The ligand fidelity losses constrain the ligand's INTERNAL shape and are rigid-motion
invariant by construction -- a random rotation plus a 44 A translation changes them by
5.1e-08. They therefore cannot say anything about where the protein sits relative to the
metal. Measured consequence: our zinc design passed every backbone check with coordination
number 0 and the nearest protein donor 5.38 A away, and holding the haem conformer rigid left
the nearest donor at 6.742 A, marginally worse than co-generating it. Nothing in the objective
has ever asked for coordination.

WHAT IT PENALISES, AND WHAT IT DELIBERATELY DOES NOT
----------------------------------------------------
For each metal, the distance to its nearest candidate protein donor is pulled towards a target
appropriate to that metal/donor pair. Two design choices matter:

  * It is a TWO-SIDED BAND, not a one-sided hinge. It was a hinge, on the argument that
    pushing a donor outwards is the clash term's job. That argument was wrong and the error
    was measured: the clash term acts on atom-atom overlap near 2 A, but a haem ring needs the
    backbone held off at 5.5 A, so nothing in the objective opposed crowding. Aimed at 4.75 A
    with a free floor, the model drove C-beta to 3.58 A against a measured real-haem value of
    5.54 A (n=128 sites), and the generated backbone sat 3.41 A from the iron where sperm-whale
    myoglobin (1A6M) sits at 6.86 A. The band penalises both directions outside
    [target - band, target + band] and is flat inside it, so a site that is already correct is
    not pushed anywhere.

  * It grades only against the site's OWN expectation. Of five sampled Tier A organometallic
    sites, four have zero metal-protein contacts with nearest protein atoms 4.45-5.67 A away;
    only the palladium site has a contact, at 2.15 A. A fixed 1.9-2.3 A expectation would
    train the model to break a perfect reproduction of the other four. When `expect_contact`
    is False the term returns zero and reports the measured distance as an observation.

SOFT-MINIMUM OVER DONORS
------------------------
Using a hard `min` over candidate donors would send gradient to exactly one atom per step and
make the choice of partner jump discontinuously between steps. A softmin over candidates
spreads it across the plausible few, which is both better behaved and closer to the chemistry:
early in generation the model has not yet committed to which residue coordinates.
"""
import torch

__all__ = ["coordination_loss"]


def coordination_loss(pred_pos, metal_rows, donor_rows, target_dist,
                      expect_contact=True, temperature=1.0, max_consider=12.0,
                      band=None):
    """Pull each metal's nearest candidate donors towards their target distance.

    pred_pos     : [n_tokens, 3] predicted token positions (C-alpha for protein tokens).
    metal_rows   : LongTensor of token rows holding a metal.
    donor_rows   : LongTensor of candidate protein donor token rows.
    target_dist  : float, or [len(metal_rows)] tensor of per-metal targets in Angstrom.
    expect_contact: False for sites where the metal is genuinely not protein-coordinated.
    temperature  : softmin temperature in Angstrom.
    max_consider : donors beyond this are ignored, so a distant chain cannot dilute the softmin.
    band         : half-width of the flat-bottomed tolerance band in Angstrom. None reproduces
                   the original one-sided hinge and is kept only so the pre-existing parity
                   test still describes the thing it was written against.

    Returns (loss, diagnostics). The diagnostics are detached and named to match the m4
    coordination checks, so a training curve and a test report describe the same quantity.
    """
    diag = {}
    if len(metal_rows) == 0 or len(donor_rows) == 0:
        return pred_pos.new_zeros(()), {"n_metals": 0, "n_donors": int(len(donor_rows))}

    m = pred_pos[metal_rows]                      # [M, 3]
    d = pred_pos[donor_rows]                      # [D, 3]
    dist = torch.cdist(m[None], d[None]).squeeze(0)   # [M, D]

    if not torch.is_tensor(target_dist):
        target_dist = m.new_full((len(metal_rows),), float(target_dist))

    with torch.no_grad():
        nearest = dist.min(dim=1).values
        diag["nearest_donor_distance"] = nearest
        diag["min_nearest_donor"] = float(nearest.min())
        diag["coordination_number_3A"] = int((dist <= 3.0).sum())
        diag["n_metals"] = int(len(metal_rows))
        diag["n_donors"] = int(len(donor_rows))

    if not expect_contact:
        # Measured and reported, never graded. A site whose metal is held by its own organic
        # ligand is correct with no protein contact at all.
        diag["graded"] = False
        return pred_pos.new_zeros(()), diag

    # Soft minimum over candidate donors, restricted to those within max_consider.
    masked = dist.masked_fill(dist > max_consider, float("inf"))
    # A metal with no donor inside the window falls back to the hard nearest, so it is still
    # pulled rather than silently excused.
    no_candidate = torch.isinf(masked).all(dim=1)
    if no_candidate.any():
        masked = torch.where(no_candidate[:, None], dist, masked)
    w = torch.softmax(-masked / temperature, dim=1)
    soft_min = (w * torch.where(torch.isinf(masked), dist, masked)).sum(dim=1)

    # Two-sided band. `deviation` is signed; both tails are penalised once outside the band.
    # A one-sided hinge here let the model crowd the metal for free -- see module docstring.
    deviation = soft_min - target_dist
    if band is None:
        excess = torch.clamp(deviation, min=0.0)
    else:
        excess = torch.clamp(deviation.abs() - float(band), min=0.0)
    loss = torch.nn.functional.huber_loss(excess, torch.zeros_like(excess), delta=1.0)
    diag["graded"] = True
    with torch.no_grad():
        diag["soft_min_distance"] = soft_min
        diag["mean_excess_over_target"] = float(excess.mean())
        diag["max_excess_over_target"] = float(excess.max())
        diag["mean_signed_deviation"] = float(deviation.mean())
        diag["n_too_close"] = int((deviation < -(float(band) if band is not None else 0.0)).sum())
    return loss, diag

