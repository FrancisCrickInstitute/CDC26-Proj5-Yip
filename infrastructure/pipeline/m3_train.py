"""Module 3 - Model training.

The released AtomFlow is inference-only: it ships no training loop, every loss weight is
0.0 and learning_rate is 0.0. Training therefore runs through the sibling reimplementation
at proj5-yip/pg/, which does have a loop, staged configs and a data loader.

This module is the adapter between the pipeline config and that trainer, so that training
is selected by config rather than by remembering a different command.
"""
import os

PG = "/nemo/project/proj-datachallenge/2026/proj5-yip/pg"


def backends():
    return {
        "pg": {
            "available": os.path.isfile(os.path.join(PG, "atomflow", "train.py")),
            "entrypoint": os.path.join(PG, "train.sbatch"),
            "configs": os.path.join(PG, "configs"),
            "note": "ghimirp's reimplementation. Has a training loop. Separate weights "
                    "from the released checkpoint - do not mix.",
        },
        "release": {
            "available": False,
            "note": "The authors' release cannot train: no training_step, no optimizer "
                    "config, all loss weights 0.0.",
        },
    }


def run(cfg, run_path):
    b = cfg["m3_train"].get("backend", "none")
    info = backends()
    if b == "none":
        return {"backend": "none", "skipped": True,
                "note": "No training requested. Testing the released checkpoint needs no "
                        "training step."}
    if b not in info:
        raise ValueError(f"unknown backend {b!r}; choose from {sorted(info)}")
    if not info[b]["available"]:
        raise RuntimeError(f"backend {b!r} unavailable: {info[b]['note']}")
    return {"backend": b, "implemented": False, "entrypoint": info[b]["entrypoint"],
            "note": "Adapter interface defined; dispatch to the pg trainer not wired yet."}
