"""Discovery of, and uniform errors for, the external tools the paper uses.

The paper's evaluation protocol depends on nine third-party tools.  None of them
is importable as a pure-python dependency of this package, so every adapter goes
through :func:`require_binary` or :func:`require_module` and fails with an
actionable message rather than an ``ImportError`` or a ``FileNotFoundError``
deep inside a subprocess call.
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
from dataclasses import dataclass
from typing import Sequence


class ToolUnavailable(RuntimeError):
    """Raised when a metric needs an external tool that is not installed."""


#: Paper section -> (tool, kind, install hint).
TOOLS: dict[str, tuple[str, str, str]] = {
    "ligandmpnn": ("LigandMPNN", "binary", "github.com/dauparas/LigandMPNN (run_ligandmpnn entry point)"),
    "esmfold": ("ESMFold", "module", "pip install fair-esm[esmfold], or use the ESM Atlas API"),
    "chai1": ("Chai-1", "module", "pip install chai_lab"),
    "vina": ("AutoDock Vina", "binary", "conda install -c conda-forge vina, or pip install vina"),
    "rosetta": ("Rosetta packer", "binary", "Rosetta suite (fixbb / FastRelax); academic licence required"),
    "posebusters": ("PoseBusters", "module", "pip install posebusters"),
    "posecheck": ("PoseCheck", "module", "pip install posecheck (ProLIF + reduce backend)"),
    "maxcluster": ("MaxCluster", "binary", "www.sbg.bio.ic.ac.uk/~maxcluster/"),
    "foldseek": ("FoldSeek", "binary", "conda install -c conda-forge -c bioconda foldseek"),
    "plip": ("PLIP", "module", "pip install plip"),
    "tmtools": ("TM-align (tmtools)", "module", "pip install tmtools"),
    "prolif": ("ProLIF", "module", "pip install prolif MDAnalysis"),
}

#: Candidate executable names for binary tools, in order of preference.
BINARY_NAMES: dict[str, Sequence[str]] = {
    "ligandmpnn": ("run_ligandmpnn", "ligandmpnn"),
    "vina": ("vina", "vina_1.2.5_linux_x86_64", "autodock_vina"),
    "rosetta": ("fixbb", "fixbb.default.linuxgccrelease", "rosetta_scripts"),
    "maxcluster": ("maxcluster", "maxcluster64bit"),
    "foldseek": ("foldseek",),
    "tmalign": ("TMalign", "USalign"),
}


def find_binary(key: str) -> str | None:
    """Return the path of the first executable registered for ``key``, if any."""
    for name in BINARY_NAMES.get(key, (key,)):
        path = shutil.which(name)
        if path:
            return path
    return None


def require_binary(key: str) -> str:
    """Return the executable path for ``key`` or raise :class:`ToolUnavailable`."""
    path = find_binary(key)
    if path is None:
        name, _, hint = TOOLS.get(key, (key, "binary", "not registered"))
        raise ToolUnavailable(
            f"{name} is required for this metric but no executable was found on PATH "
            f"(looked for: {', '.join(BINARY_NAMES.get(key, (key,)))}). Install: {hint}"
        )
    return path


def have_module(name: str) -> bool:
    """True when ``name`` can be imported."""
    try:
        importlib.import_module(name)
    except Exception:
        return False
    return True


def require_module(name: str, key: str | None = None):
    """Import and return module ``name`` or raise :class:`ToolUnavailable`."""
    try:
        return importlib.import_module(name)
    except Exception as exc:  # pragma: no cover - exercised only without the dep
        label, _, hint = TOOLS.get(key or name, (name, "module", f"pip install {name}"))
        raise ToolUnavailable(f"{label} is required for this metric: {hint}") from exc


def run(cmd: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Run ``cmd``, capturing output and raising on a non-zero exit code."""
    proc = subprocess.run(list(cmd), capture_output=True, text=True, **kwargs)
    if proc.returncode != 0:
        raise ToolUnavailable(
            f"{cmd[0]} exited {proc.returncode}\n"
            f"stdout: {proc.stdout[-2000:]}\nstderr: {proc.stderr[-2000:]}"
        )
    return proc


@dataclass(frozen=True)
class Capability:
    metric: str
    section: str
    tool: str
    available: bool
    detail: str


def capability_report() -> list[Capability]:
    """Report which paper metrics the current environment can compute.

    Metrics listed with ``tool='-'`` are computed in-process and are always
    available.
    """
    mod_keys = {"posebusters": "posebusters", "posecheck": "posecheck", "chai1": "chai_lab",
                "esmfold": "esm", "plip": "plip", "tmtools": "tmtools", "prolif": "prolif"}
    rows: list[Capability] = []

    def add(metric, section, key):
        if key is None:
            rows.append(Capability(metric, section, "-", True, "computed in-process"))
            return
        name, kind, hint = TOOLS[key]
        if kind == "module":
            ok = have_module(mod_keys.get(key, key))
            detail = "importable" if ok else hint
        else:
            path = find_binary(key)
            ok = path is not None
            detail = path or hint
        rows.append(Capability(metric, section, name, ok, detail))

    add("scRMSD (reduction)", "5.2", None)
    add("scRMSD: sequence design", "5.2", "ligandmpnn")
    add("scRMSD: refolding", "5.2", "esmfold")
    add("PoseBusters validity", "5.2", "posebusters")
    add("PoseCheck clash/strain/interactions (reference backend)", "5.2", "posecheck")
    add("Clash, strain, interactions (in-process backend)", "5.2", None)
    add("Ligand bond-length distributions", "A.6", None)
    add("Ramachandran distributions", "A.6", None)
    add("Backbone violation counts", "A.4/5.2", None)
    add("AutoDock Vina score", "5.3", "vina")
    add("Side-chain packing for Vina", "5.3", "rosetta")
    add("min_ipAE (reduction)", "5.3", None)
    add("min_ipAE: PAE source", "5.3", "chai1")
    add("PLIP interaction profile", "5.3", "plip")
    add("Diversity clustering (reduction)", "5.4", None)
    add("Diversity: pairwise TM-score", "5.4", "tmtools")
    add("Diversity: MaxCluster backend", "5.4", "maxcluster")
    add("Novelty: pdbTM search", "5.4", "foldseek")
    add("Speed benchmark", "A.6", None)
    return rows
