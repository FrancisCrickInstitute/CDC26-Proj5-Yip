"""Chemical validity via PoseBusters (paper section 5.2, appendix A.6).

The paper reports, on the extended evaluation set, the proportion of generated
conformers passing all 19 PoseBusters tests and the proportion passing at least
18.  :func:`bust` runs the checks and :func:`validity_summary` performs that
aggregation for any number of checks, so the summary stays correct if a future
PoseBusters release changes the test count.
"""

from __future__ import annotations

import numpy as np

from atomflow_eval.external import require_module

#: PoseBusters configuration to use when a protein is supplied but no reference
#: ligand pose exists - the ATOMFLOW setting, since the bound conformer is
#: exactly what the model generates.
DEFAULT_CONFIG = "dock"


def bust(ligand_mols, protein_pdb=None, true_ligand=None, config: str | None = None):
    """Run PoseBusters over generated ligand conformers.

    Parameters
    ----------
    ligand_mols:
        RDKit molecules with a 3D conformer, or paths to SDF/MOL files.
    protein_pdb:
        Receptor used for the intermolecular checks (volume overlap, distance to
        protein).  Omit for ligand-only checks.
    true_ligand:
        Reference pose, enabling the RMSD check.  Omit unless redocking.
    config:
        ``'mol'`` (ligand only), ``'dock'`` (ligand + protein) or ``'redock'``
        (ligand + protein + reference).  Defaults to the narrowest configuration
        consistent with the inputs.
    """
    posebusters = require_module("posebusters", "posebusters")
    if config is None:
        if true_ligand is not None:
            config = "redock"
        elif protein_pdb is not None:
            config = DEFAULT_CONFIG
        else:
            config = "mol"
    buster = posebusters.PoseBusters(config=config)
    kwargs = {}
    if true_ligand is not None:
        kwargs["mol_true"] = true_ligand
    if protein_pdb is not None:
        kwargs["mol_cond"] = str(protein_pdb)
    return buster.bust(list(ligand_mols), **kwargs, full_report=True)


def check_columns(frame) -> list:
    """Names of the boolean pass/fail columns in a PoseBusters report."""
    return [c for c in frame.columns if frame[c].dropna().isin([True, False]).all()
            and frame[c].dropna().size > 0]


def validity_summary(frame, near_miss: int = 1) -> dict:
    """Aggregate a PoseBusters report the way the paper reports it.

    Returns the number of checks, the proportion of conformers passing all of
    them, the proportion passing at least ``n_checks - near_miss``, and the
    per-check pass rate.
    """
    columns = check_columns(frame)
    if not columns:
        raise ValueError("no boolean check columns found in the PoseBusters report")
    passed = frame[columns].astype(bool)
    per_row = passed.sum(axis=1).to_numpy()
    n_checks = len(columns)
    return {
        "n_conformers": int(passed.shape[0]),
        "n_checks": n_checks,
        "pass_all": float(np.mean(per_row == n_checks)),
        f"pass_at_least_{n_checks - near_miss}": float(np.mean(per_row >= n_checks - near_miss)),
        "mean_checks_passed": float(np.mean(per_row)),
        "per_check_pass_rate": {c: float(passed[c].mean()) for c in columns},
    }
