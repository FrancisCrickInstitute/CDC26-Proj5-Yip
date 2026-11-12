"""Config loading. One YAML drives a whole run; every module reads its own section."""
import os, yaml

REPO    = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORK    = os.path.abspath(os.path.join(REPO, ".."))                  # proj5-yip/ruan_mar
PROJECT = os.path.abspath(os.path.join(WORK, ".."))                  # proj5-yip
DATA    = os.path.join(PROJECT, "data")
ATOMFLOW = os.path.join(REPO, "AtomFlow_ICLR2026", "AtomFlow")


def load(path):
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg.setdefault("paths", {})
    cfg["paths"].setdefault("data", DATA)
    cfg["paths"].setdefault("atomflow", ATOMFLOW)
    cfg["paths"].setdefault("runs", os.path.join(WORK, "runs"))
    for m in ("m1_preprocess", "m2_encode", "m3_train", "m4_test"):
        cfg.setdefault(m, {})
    return cfg


def run_dir(cfg, run_id):
    d = os.path.join(cfg["paths"]["runs"], run_id)
    os.makedirs(d, exist_ok=True)
    return d
