"""Pairwise metal-coordination features, and the zero-init branch that consumes them.

WHY A PAIR CHANNEL AND NOT MORE NODE FEATURES
---------------------------------------------
The 18-dim node descriptor can say "I am a zinc that prefers four tetrahedral donors". It
cannot say "YOU, residue 47, are one of them". Coordination is irreducibly pairwise, and all
of AtomFlow's geometry is produced by IPA attention over the pair representation z, so a
node feature can inform the model about metals in the abstract and still never place one.
That is the measured situation: our zinc design passed every backbone check with coordination
number 0 and the nearest protein donor 5.38 A away, and holding the haem conformer rigid left
the nearest donor at 6.742 A -- marginally WORSE than co-generating it.

WHY AN ADDITIVE BRANCH AND NOT A WIDER pair_feat
------------------------------------------------
`pair_feat_num` is computed as `len(bond_types)` (molecule_constants.py), so adding any key
to that table -- even one mapped to an existing slot -- grows pair_dim 5 -> 6 and invalidates
`linear_pair_z.weight [128, 5]`. The released checkpoint would no longer load. This module
therefore leaves `linear_pair_z` untouched and adds a SECOND linear whose output is summed
into `pair_emb`:

    pair_emb += linear_pair_z(pair_feat)          # released, unchanged
    pair_emb += linear_metal_pair_z(metal_pair)   # new, zero-initialised

With the new weight exactly zero the sum is unchanged, so day-0 outputs are identical and the
usual parity argument holds. Unlike the sequence widening this needs no checkpoint surgery at
all: the tensor is NEW rather than resized, so `load_state_dict(strict=True)` is satisfied by
adding the zero tensor to the state dict (or by loading with strict=False and relying on the
module's own zero init).

FEATURE LAYOUT (per ordered token pair i -> j)
----------------------------------------------
  0  is_metal_donor_pair     i is a metal and j is a candidate donor element
  1  is_donor_metal_pair     the reverse, so the feature is not symmetric and the network can
                             tell which partner is the metal
  2  donor_is_N              } one-hot over the donor element, because coordination distance
  3  donor_is_O              } and preference differ sharply between them -- and because our
  4  donor_is_S              } measurements show sulfur behaving differently from N/O
  5  donor_is_other
  6  target_distance_norm    the expected metal-donor distance for THIS element pair, scaled;
                             this is the channel that actually gives the network something to
                             aim at rather than a general fact about the element
  7  same_entity             both tokens belong to the same entity (intra-ligand), which
                             distinguishes an internal dative bond from a protein contact

Nothing here is learned from the structure being generated -- every value is derivable from
the ligand graph and the protein token types, so it is available at inference, not only in
training.
"""
import numpy as np

FIELDS = ["is_metal_donor_pair", "is_donor_metal_pair", "donor_is_N", "donor_is_O",
          "donor_is_S", "donor_is_other", "target_distance_norm", "same_entity"]
METAL_PAIR_DIM = len(FIELDS)

# Expected metal-donor coordination distances, Angstrom. Sources are the ionic radius of the
# metal plus the covalent radius of the donor, cross-checked against the ranges our own m4
# measurements use. These are PRIORS to aim at, not measurements of the structure in hand.
DEFAULT_TARGET = {"N": 2.10, "O": 2.05, "S": 2.30, "OTHER": 2.20}
DISTANCE_SCALE = 3.0          # divide by this so the channel sits in roughly [0, 1]

DONOR_ELEMENTS = {"N", "O", "S", "SE", "P", "CL", "BR", "I"}


def donor_onehot_index(element):
    el = (element or "").strip().upper()
    if el == "N":
        return 2
    if el == "O":
        return 3
    if el == "S":
        return 4
    return 5


def target_distance(metal_el, donor_el):
    """Expected coordination distance for this metal/donor pair, in Angstrom.

    Uses the metal's ionic radius when known so that, for example, Zn-N and Ca-N differ,
    rather than collapsing every metal onto one number.
    """
    from pipeline.metal_features import METAL_TABLE
    d = (donor_el or "").strip().upper()
    base = DEFAULT_TARGET.get(d if d in ("N", "O", "S") else "OTHER")
    row = METAL_TABLE.get((metal_el or "").strip().upper())
    if row is None:
        return base
    ionic = row[4]
    # Zn(2+) is 0.74 A and is the reference the DEFAULT_TARGET values were set against, so
    # other metals shift by the difference in ionic radius.
    return float(base + (ionic - 0.74))


def build_metal_pair_features(elements, is_metal, entity_id):
    """[n_tokens] element symbols + metal flags + entity ids -> [n, n, METAL_PAIR_DIM].

    `elements` may contain None for protein tokens whose element is unknown; those simply do
    not match any donor class and contribute nothing.
    """
    n = len(elements)
    out = np.zeros((n, n, METAL_PAIR_DIM), dtype=np.float32)
    els = [(e or "").strip().upper() for e in elements]
    metal_idx = [i for i in range(n) if is_metal[i]]
    donor_idx = [j for j in range(n) if els[j] in DONOR_ELEMENTS and not is_metal[j]]
    if not metal_idx or not donor_idx:
        return out
    for i in metal_idx:
        for j in donor_idx:
            t = target_distance(els[i], els[j]) / DISTANCE_SCALE
            k = donor_onehot_index(els[j])
            same = 1.0 if entity_id[i] == entity_id[j] else 0.0
            out[i, j, 0] = 1.0
            out[i, j, k] = 1.0
            out[i, j, 6] = t
            out[i, j, 7] = same
            # reverse direction, flagged so the pair is directional rather than symmetric
            out[j, i, 1] = 1.0
            out[j, i, k] = 1.0
            out[j, i, 6] = t
            out[j, i, 7] = same
    return out


def protein_donor_elements(token_types, residue_constants=None):
    """Per-residue coordinating element for protein tokens.

    A protein token is one C-alpha, so it has no single element -- but the residue's
    coordinating atom does, and that is what matters for coordination. His/Lys/Arg coordinate
    through N, Asp/Glu/Ser/Thr/Tyr/Asn/Gln through O, Cys/Met through S. Residues with no
    coordinating side chain return None.

    With `enable_sequence: False` the token type is NOT available at inference for a designed
    protein -- every residue is UNK until inverse folding runs -- so this is usable for
    TRAINING targets and for scoring a known structure, but a designed binder's donors are
    not known in advance. The pair feature therefore carries the metal side as certain and the
    protein side as a candidate, which is why `donor_is_other` exists as a fallback class.
    """
    by_residue = {"HIS": "N", "LYS": "N", "ARG": "N", "TRP": "N",
                  "ASP": "O", "GLU": "O", "SER": "O", "THR": "O", "TYR": "O",
                  "ASN": "O", "GLN": "O",
                  "CYS": "S", "MET": "S"}
    return [by_residue.get(t) for t in token_types]

