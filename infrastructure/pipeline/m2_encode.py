"""Module 2 - Encoding.

Turns an Item into the model-ready tensors AtomFlow consumes. This is where the metal
representation is decided, and it is constrained by the released checkpoint:

    seq_dim = 147, pair_dim = 5

Any encoder that widens either dimension is incompatible with the released weights unless
the affected matrices are expanded with zero-initialised input columns (weight surgery),
so that day-0 outputs are unchanged. ENCODERS therefore records the dims it produces, and
the pipeline refuses to pair a widened encoder with an unsurgered checkpoint.
"""
import os
from .contracts import Encoded

BASELINE_SEQ_DIM = 147
BASELINE_PAIR_DIM = 5

ENCODERS = {
    # name: (seq_dim, pair_dim, description)
    "baseline": (BASELINE_SEQ_DIM, BASELINE_PAIR_DIM,
                 "Shipped encoding, unchanged. Metals are indistinguishable from one "
                 "another here; this is the control arm."),
}


def register(name, seq_dim, pair_dim, description):
    """Add an encoder variant. Used by the metal-representation experiments."""
    ENCODERS[name] = (seq_dim, pair_dim, description)


def checkpoint_compatible(encoder):
    seq_dim, pair_dim, _ = ENCODERS[encoder]
    return seq_dim == BASELINE_SEQ_DIM and pair_dim == BASELINE_PAIR_DIM


def run(cfg, run_path):
    """Encode every Item from m1. Returns a summary dict."""
    encoder = cfg["m2_encode"].get("encoder", "baseline")
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; choose from {sorted(ENCODERS)}")
    items_dir = os.path.join(run_path, "m1", "items")
    if not os.path.isdir(items_dir):
        raise RuntimeError("m2 requires m1 output; run m1 first")
    n = len([f for f in os.listdir(items_dir) if f.endswith(".json")])
    seq_dim, pair_dim, _ = ENCODERS[encoder]
    return {
        "encoder": encoder, "n_items_available": n,
        "seq_dim": seq_dim, "pair_dim": pair_dim,
        "checkpoint_compatible": checkpoint_compatible(encoder),
        "implemented": False,
        "note": ("Interface only. Encoding currently happens inside AtomFlow's own "
                 "data pipeline at generation time (see m4_test); lifting it here is the "
                 "work of the encoding module."),
    }
