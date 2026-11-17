"""Per-sample scoring and paper-style summary tables."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from atomflow_eval import conformer, designability, geometry, io


def score_complex(protein_path, ligand_path=None, refold_paths=None,
                  clash_tolerance: float = 0.5, strain: bool = True) -> dict:
    """Self-contained metrics for one designed complex.

    Computes everything that needs no external tool: backbone violations, CA
    clashes, protein-ligand clash, ligand strain, interaction counts and - when
    ``refold_paths`` is given - scRMSD.  Metrics that fail for this sample are
    recorded as ``None`` with the reason under ``errors``.
    """
    record: dict = {"protein": str(protein_path), "ligand": str(ligand_path) if ligand_path else None}
    errors: dict = {}
    structure = io.load_structure(protein_path)
    record["n_residues"] = int(structure.ca_coords().shape[0])

    violations = conformer.backbone_violations(structure)
    record.update({f"bb_{k}": v for k, v in violations.as_dict().items() if k != "n_residues"})

    if refold_paths:
        try:
            result = designability.sc_rmsd_from_files(protein_path, refold_paths, with_tm=True)
            record["sc_rmsd"] = result.sc_rmsd
            record["sc_tm"] = result.sc_tm
            record["designable"] = result.designable()
        except Exception as exc:
            errors["sc_rmsd"] = str(exc)

    if ligand_path is not None:
        mol = io.load_ligand(ligand_path)
        heavy = structure.heavy()
        lig_coords = io.ligand_coords(mol)
        lig_elements = io.ligand_elements(mol)
        record["n_ligand_atoms"] = int(mol.GetNumAtoms())
        record["clash"] = conformer.clash_count(
            heavy.coords, heavy.element, lig_coords, lig_elements, tolerance=clash_tolerance)
        try:
            counts = conformer.count_interactions(structure, mol)
            record.update(counts.as_dict())
            record["interactions_total"] = counts.total()
        except Exception as exc:
            errors["interactions"] = str(exc)
        if strain:
            try:
                record["strain"] = conformer.strain_energy(mol)
            except Exception as exc:
                errors["strain"] = str(exc)
        try:
            record["bond_length_types"] = len(geometry.bond_lengths(mol))
        except Exception as exc:
            errors["bond_lengths"] = str(exc)

    if errors:
        record["errors"] = errors
    return record


def score_many(samples, **kwargs):
    """Score an iterable of ``(protein, ligand, refolds)`` triples into a frame.

    ``samples`` entries may be mappings with ``protein``/``ligand``/``refolds``
    keys, optionally carrying ``ligand_name``, ``length`` and ``method`` labels
    that are copied through to the output frame.
    """
    import pandas as pd

    rows = []
    for sample in samples:
        if isinstance(sample, dict):
            protein = sample["protein"]
            ligand = sample.get("ligand")
            refolds = sample.get("refolds")
            labels = {k: v for k, v in sample.items()
                      if k not in ("protein", "ligand", "refolds")}
        else:
            protein, ligand, refolds = (list(sample) + [None, None])[:3]
            labels = {}
        row = score_complex(protein, ligand, refolds, **kwargs)
        row.update(labels)
        rows.append(row)
    return pd.DataFrame(rows)


def summarise(frame, sc_rmsd_threshold: float = designability.SC_RMSD_THRESHOLD) -> dict:
    """Paper-style summary of a per-sample frame.

    Returns the Table 2 designability proportions when ``sc_rmsd`` is present,
    plus median/mean summaries of the conformer and affinity metrics that are.
    """
    summary: dict = {"n_samples": int(len(frame))}
    if "sc_rmsd" in frame:
        summary["designable_fraction"] = designability.designable_fraction(
            frame["sc_rmsd"].dropna(), sc_rmsd_threshold)
        if "ligand_name" in frame:
            import pandas as pd

            labelled = pd.DataFrame({
                "ligand": frame["ligand_name"].to_numpy(),
                "sc_rmsd": frame["sc_rmsd"].to_numpy(),
            }).dropna()
            if not labelled.empty:
                summary["designability_table"] = designability.designability_table(
                    labelled, sc_rmsd_threshold)
    for column in ("sc_rmsd", "clash", "strain", "interactions_total", "vina", "min_ipae",
                   "bb_ca_clashes", "pdbtm"):
        if column in frame and frame[column].notna().any():
            values = frame[column].dropna().to_numpy(dtype=float)
            summary[column] = {
                "n": int(values.size),
                "mean": float(np.mean(values)),
                "median": float(np.median(values)),
                "min": float(np.min(values)),
                "max": float(np.max(values)),
            }
    return summary


def write_report(frame, out_dir, prefix: str = "atomflow_eval") -> dict:
    """Write the per-sample table and the summary to ``out_dir``."""
    import json

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{prefix}_per_sample.csv"
    frame.to_csv(csv_path, index=False)
    summary = summarise(frame)
    table = summary.pop("designability_table", None)
    json_path = out_dir / f"{prefix}_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, default=str))
    paths = {"per_sample": csv_path, "summary": json_path}
    if table is not None:
        table_path = out_dir / f"{prefix}_designability.csv"
        table.to_csv(table_path, index=False)
        paths["designability"] = table_path
    return paths
