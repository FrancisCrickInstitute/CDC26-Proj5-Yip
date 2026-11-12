"""Data contracts passed between modules.

One Item per training/eval example. Modules communicate ONLY through these records
and the files they name, so any module can be re-run or swapped without the others.

  m1 preprocess : manifest row            -> Item  (+ normalised structure files)
  m2 encode     : Item                    -> Encoded (.npz of model-ready tensors)
  m3 train      : [Encoded]               -> Checkpoint
  m4 test       : Checkpoint + [Item]     -> Design + Critique (+ aggregate report)
"""
from dataclasses import dataclass, field, asdict
from typing import Optional
import json, os

SOURCES = ("pdbbind", "scope", "finetune", "ligands")


@dataclass
class Item:
    item_id: str                      # unique, stable, filesystem-safe
    source: str                       # one of SOURCES
    split: str                        # train | val | test | excluded_similar_to_A
    # --- protein side ---
    protein_path: Optional[str] = None   # normalised structure written by m1
    n_res: Optional[int] = None
    primary_seq: Optional[str] = None
    # --- ligand side ---
    ligand_path: Optional[str] = None    # normalised ligand written by m1
    ligand_format: Optional[str] = None  # the format m1 chose (see m1_preprocess.FORMATS)
    comp_id: Optional[str] = None
    smiles: Optional[str] = None
    n_lig_heavy: Optional[int] = None
    # --- metal annotations (the reason this pipeline exists) ---
    has_metal: bool = False
    metals: list = field(default_factory=list)       # element symbols, e.g. ["ZN"]
    n_metal_atoms: int = 0
    tier: Optional[str] = None                        # A-D for finetune sites
    a_subtype: Optional[str] = None
    metal_protein_contacts: Optional[int] = None
    min_metal_protein_dist: Optional[float] = None
    # --- bookkeeping ---
    n_tokens: Optional[int] = None
    resolution: Optional[float] = None
    sample_weight: Optional[float] = None
    cluster: Optional[str] = None
    # Curation metadata is carried through m1 without constructing model features.
    contract_path: Optional[str] = None
    protein_pdb_path: Optional[str] = None
    metadata_path: Optional[str] = None
    requires_charge_mask: bool = False
    requires_donor_mask: bool = False
    curation_schema: Optional[str] = None
    curation_contract: Optional[dict] = None
    notes: list = field(default_factory=list)         # anything lossy or substituted

    def to_json(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)

    @staticmethod
    def from_json(path):
        with open(path) as fh:
            return Item(**json.load(fh))


@dataclass
class Encoded:
    item_id: str
    npz_path: str
    encoder: str              # which m2 variant produced it
    seq_dim: int              # must match the checkpoint unless weight surgery was done
    pair_dim: int
    n_tokens: int
    notes: list = field(default_factory=list)


@dataclass
class Critique:
    """Structured, machine-readable verdict on ONE generated design."""
    item_id: str
    design_path: str
    checks: list = field(default_factory=list)   # [{name, status, value, expected, detail}]
    verdict: str = "unknown"                      # pass | warn | fail | error

    def add(self, name, status, value=None, expected=None, detail=None, why=None,
            group=None):
        # `why` is a plain-English explanation of what the check means, so a reader
        # is never shown a bare variable name. `group` buckets related checks.
        self.checks.append({"name": name, "status": status, "value": value,
                            "expected": expected, "detail": detail,
                            "why": why, "group": group})

    def finalise(self):
        st = {c["status"] for c in self.checks}
        self.verdict = ("error" if "error" in st else
                        "fail" if "fail" in st else
                        "warn" if "warn" in st else
                        "pass" if st else "unknown")
        return self

    def to_json(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(asdict(self), fh, indent=2)
