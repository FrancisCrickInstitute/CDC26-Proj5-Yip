"""Self-consistency RMSD (paper section 5.2).

Protocol in the paper: eight sequences per designed backbone from LigandMPNN,
each folded with ESMFold, and the metric is the minimum RMSD between the design
and any refold.  Designability is the proportion of samples with scRMSD < 2 A
(Table 2).

The reduction - :func:`sc_rmsd` and :func:`designable_fraction` - is computed
here.  Sequence design and refolding are driven through adapters that require
the external tools; see :func:`design_sequences` and :func:`fold_sequences`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from atomflow_eval import io
from atomflow_eval.align import kabsch_rmsd, tm_score
from atomflow_eval.external import require_binary, require_module, run

SC_RMSD_THRESHOLD = 2.0
N_SEQUENCES = 8


@dataclass
class ScRmsdResult:
    """Per-design self-consistency outcome."""

    sc_rmsd: float
    best_index: int
    per_sequence_rmsd: list = field(default_factory=list)
    sc_tm: float | None = None

    def designable(self, threshold: float = SC_RMSD_THRESHOLD) -> bool:
        return self.sc_rmsd < threshold


def sc_rmsd(design_ca: np.ndarray, refold_cas, with_tm: bool = False) -> ScRmsdResult:
    """Minimum CA RMSD between a design and a set of refolded predictions.

    Parameters
    ----------
    design_ca:
        ``(L, 3)`` CA coordinates of the generated backbone.
    refold_cas:
        Iterable of ``(L, 3)`` CA coordinate arrays, one per designed sequence.
    with_tm:
        Also report the TM-score of the best-matching refold.
    """
    design_ca = np.asarray(design_ca, dtype=np.float64)
    refolds = [np.asarray(r, dtype=np.float64) for r in refold_cas]
    if not refolds:
        raise ValueError("no refolded structures supplied")
    values = []
    for refold in refolds:
        if refold.shape != design_ca.shape:
            raise ValueError(
                f"refold has {refold.shape[0]} residues, design has {design_ca.shape[0]}; "
                "scRMSD requires a one-to-one residue correspondence"
            )
        values.append(kabsch_rmsd(refold, design_ca))
    best = int(np.argmin(values))
    tm = tm_score(refolds[best], design_ca) if with_tm else None
    return ScRmsdResult(sc_rmsd=float(values[best]), best_index=best,
                        per_sequence_rmsd=[float(v) for v in values], sc_tm=tm)


def sc_rmsd_from_files(design_path, refold_paths, with_tm: bool = False) -> ScRmsdResult:
    """:func:`sc_rmsd` over PDB/mmCIF files."""
    design = io.load_structure(design_path).ca_coords()
    refolds = [io.load_structure(p).ca_coords() for p in refold_paths]
    return sc_rmsd(design, refolds, with_tm=with_tm)


def designable_fraction(values, threshold: float = SC_RMSD_THRESHOLD) -> float:
    """Proportion of samples with scRMSD below ``threshold`` (paper Table 2)."""
    values = np.asarray(list(values), dtype=np.float64)
    if values.size == 0:
        return float("nan")
    return float(np.mean(values < threshold))


def designability_table(records, threshold: float = SC_RMSD_THRESHOLD):
    """Reproduce Table 2: designable proportion overall and per ligand.

    ``records`` is an iterable of mappings with keys ``ligand`` and ``sc_rmsd``
    (optionally ``length`` and ``method``).
    """
    import pandas as pd

    frame = records if isinstance(records, pd.DataFrame) else pd.DataFrame(list(records))
    if frame.empty:
        raise ValueError("no records supplied")
    missing = {"ligand", "sc_rmsd"} - set(frame.columns)
    if missing:
        raise ValueError(f"records are missing columns: {sorted(missing)}")
    group_cols = [c for c in ("method",) if c in frame.columns]
    rows = []
    for keys, sub in (frame.groupby(group_cols) if group_cols else [((), frame)]):
        row = {}
        if group_cols:
            row.update(dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,))))
        row["overall"] = designable_fraction(sub["sc_rmsd"], threshold)
        for ligand, lig_sub in sub.groupby("ligand"):
            row[str(ligand)] = designable_fraction(lig_sub["sc_rmsd"], threshold)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Adapters for the external tools in the paper's protocol
# --------------------------------------------------------------------------

def design_sequences(complex_pdb, out_dir, n_sequences: int = N_SEQUENCES,
                     temperature: float = 0.1, seed: int = 2026,
                     model_type: str = "ligand_mpnn", extra_args=()) -> list:
    """Run LigandMPNN on a protein-ligand complex PDB and return the sequences.

    The paper designs eight sequences per backbone with LigandMPNN, which - unlike
    ProteinMPNN - conditions on the bound ligand atoms.  The complex PDB must
    therefore contain the ligand as HETATM records.
    """
    executable = require_binary("ligandmpnn")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run([
        executable,
        "--model_type", model_type,
        "--pdb_path", str(complex_pdb),
        "--out_folder", str(out_dir),
        "--number_of_batches", str(n_sequences),
        "--batch_size", "1",
        "--temperature", str(temperature),
        "--seed", str(seed),
        *extra_args,
    ])
    fasta = sorted((out_dir / "seqs").glob("*.fa")) + sorted((out_dir / "seqs").glob("*.fasta"))
    if not fasta:
        raise FileNotFoundError(f"LigandMPNN wrote no FASTA under {out_dir / 'seqs'}")
    return read_fasta(fasta[0])[1:]  # entry 0 is the input sequence


def read_fasta(path) -> list:
    """Return the sequences of a FASTA file in file order."""
    sequences, current = [], []
    for line in Path(path).read_text().splitlines():
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
                current = []
        elif line.strip():
            current.append(line.strip())
    if current:
        sequences.append("".join(current))
    return sequences


def fold_sequences(sequences, out_dir, device: str = "cpu", chunk_size: int | None = None) -> list:
    """Fold sequences with ESMFold and write one PDB per sequence.

    Requires ``esm`` with the ESMFold weights (~2.6 GB, downloaded on first use).
    """
    torch = require_module("torch", "esmfold")
    esm = require_module("esm", "esmfold")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = esm.pretrained.esmfold_v1().eval().to(device)
    if chunk_size is not None:
        model.set_chunk_size(chunk_size)
    paths = []
    with torch.no_grad():
        for index, sequence in enumerate(sequences):
            pdb = model.infer_pdb(sequence)
            path = out_dir / f"refold_{index:02d}.pdb"
            path.write_text(pdb)
            paths.append(path)
    return paths


def run_self_consistency(complex_pdb, work_dir, n_sequences: int = N_SEQUENCES,
                         device: str = "cpu", seed: int = 2026) -> ScRmsdResult:
    """End-to-end scRMSD: LigandMPNN -> ESMFold -> minimum RMSD.

    Both external stages must be installed; see
    :func:`atomflow_eval.external.capability_report`.
    """
    work_dir = Path(work_dir)
    sequences = design_sequences(complex_pdb, work_dir / "ligandmpnn",
                                 n_sequences=n_sequences, seed=seed)
    refolds = fold_sequences(sequences, work_dir / "esmfold", device=device)
    result = sc_rmsd_from_files(complex_pdb, refolds, with_tm=True)
    (work_dir / "sc_rmsd.json").write_text(json.dumps({
        "sc_rmsd": result.sc_rmsd,
        "best_index": result.best_index,
        "per_sequence_rmsd": result.per_sequence_rmsd,
        "sequences": sequences,
    }, indent=2))
    return result
