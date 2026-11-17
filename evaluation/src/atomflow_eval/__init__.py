"""Evaluation metrics for ATOMFLOW.

Implements the metrics defined in "Design of Ligand-Binding Proteins with Atomic
Flow Matching" (ICLR 2026 submission), sections 5.2-5.4 and appendices A.5-A.6.

Two classes of metric live here:

* **Self-contained metrics** computed in-process from coordinates and molecular
  graphs with no external binaries or network weights: RMSD/TM-score algebra,
  self-consistency RMSD reduction, backbone and ligand bond geometry,
  Ramachandran distributions, steric clash counts, ligand strain energy,
  protein-ligand interaction counts, interface-PAE reduction, diversity
  clustering, and the speed harness.
* **Adapters** that drive an external tool and parse its output: LigandMPNN,
  ESMFold, Chai-1, AutoDock Vina, the Rosetta packer, PoseBusters, PoseCheck,
  MaxCluster, FoldSeek and PLIP.  Each raises
  :class:`~atomflow_eval.external.ToolUnavailable` with an install hint when the
  tool is absent, so a partial environment still yields the metrics it can.

:func:`atomflow_eval.external.capability_report` lists which metrics the current
environment can produce.
"""

__version__ = "0.1.0"

from atomflow_eval import (  # noqa: F401
    affinity,
    align,
    conformer,
    designability,
    diversity,
    external,
    geometry,
    io,
    report,
    speed,
    validity,
)

__all__ = [
    "affinity",
    "align",
    "conformer",
    "designability",
    "diversity",
    "external",
    "geometry",
    "io",
    "report",
    "speed",
    "validity",
]
