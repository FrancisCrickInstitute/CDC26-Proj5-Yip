"""Binding-affinity proxies (paper section 5.3).

Two metrics, both acknowledged in the paper as in-silico proxies:

* **AutoDock Vina score** - side chains packed with the Rosetta packer, then the
  minimum docking score over the generated conformations.
* **min_ipAE** - the lowest interaction Predicted Aligned Error between protein
  and ligand tokens, taken from Chai-1 run on the LigandMPNN-designed sequences,
  following the AlphaProteo protocol.

The PAE reduction is pure array work and lives here; Vina, the Rosetta packer and
PLIP are adapters.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from atomflow_eval.external import require_binary, require_module, run


def min_ipae(pae: np.ndarray, is_ligand, symmetric: bool = True) -> float:
    """Minimum interaction PAE between protein and ligand tokens.

    Parameters
    ----------
    pae:
        ``(T, T)`` predicted-aligned-error matrix over tokens, in angstrom.
        ``pae[i, j]`` is the expected error in token ``j`` when the prediction is
        aligned on token ``i``.
    is_ligand:
        Length-``T`` boolean mask selecting ligand tokens.
    symmetric:
        Take the minimum over both off-diagonal blocks (protein-aligned-on-ligand
        and ligand-aligned-on-protein).  With ``False`` only the
        protein-row/ligand-column block is used.
    """
    pae = np.asarray(pae, dtype=np.float64)
    mask = np.asarray(is_ligand, dtype=bool)
    if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
        raise ValueError(f"expected a square PAE matrix, got {pae.shape}")
    if mask.shape[0] != pae.shape[0]:
        raise ValueError(f"mask length {mask.shape[0]} does not match PAE size {pae.shape[0]}")
    if not mask.any() or mask.all():
        raise ValueError("PAE matrix must contain both protein and ligand tokens")
    block = pae[np.ix_(~mask, mask)]
    if symmetric:
        return float(min(block.min(), pae[np.ix_(mask, ~mask)].min()))
    return float(block.min())


def mean_ipae(pae: np.ndarray, is_ligand) -> float:
    """Mean interaction PAE over both off-diagonal blocks, for reference."""
    pae = np.asarray(pae, dtype=np.float64)
    mask = np.asarray(is_ligand, dtype=bool)
    return float(np.mean(np.concatenate([
        pae[np.ix_(~mask, mask)].ravel(), pae[np.ix_(mask, ~mask)].ravel()
    ])))


def chai1_pae(fasta_path, out_dir, device: str = "cpu", num_trunk_recycles: int = 3,
              num_diffn_timesteps: int = 200, seed: int = 2026):
    """Run Chai-1 on a protein+ligand FASTA and return ``(pae, is_ligand)``.

    The FASTA follows Chai-1's convention: ``>protein|name=A`` for the designed
    sequence and ``>ligand|name=LIG`` with a SMILES string for the ligand.
    """
    chai_lab = require_module("chai_lab.chai1", "chai1")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    candidates = chai_lab.run_inference(
        fasta_file=Path(fasta_path),
        output_dir=out_dir,
        num_trunk_recycles=num_trunk_recycles,
        num_diffn_timesteps=num_diffn_timesteps,
        seed=seed,
        device=device,
        use_esm_embeddings=True,
    )
    npz = sorted(out_dir.glob("scores.model_idx_*.npz"))
    if not npz:
        raise FileNotFoundError(f"Chai-1 wrote no score archive under {out_dir}")
    data = np.load(npz[0])
    if "pae" not in data:
        raise KeyError(f"no 'pae' array in {npz[0]}; found {list(data)}")
    return data["pae"], candidates


def write_chai_fasta(sequence: str, ligand_smiles: str, path, protein_name: str = "A",
                     ligand_name: str = "LIG") -> Path:
    """Write the two-record FASTA Chai-1 expects for a protein-ligand complex."""
    path = Path(path)
    path.write_text(
        f">protein|name={protein_name}\n{sequence}\n"
        f">ligand|name={ligand_name}\n{ligand_smiles}\n"
    )
    return path


# --------------------------------------------------------------------------
# AutoDock Vina
# --------------------------------------------------------------------------

_VINA_SCORE_RE = re.compile(r"^\s*Estimated Free Energy of Binding\s*:\s*(-?\d+\.?\d*)",
                            re.MULTILINE)
_VINA_TABLE_RE = re.compile(r"^\s*1\s+(-?\d+\.?\d*)", re.MULTILINE)


def vina_score(receptor_pdbqt, ligand_pdbqt, score_only: bool = True,
               center=None, box_size=(25.0, 25.0, 25.0), exhaustiveness: int = 8,
               seed: int = 2026) -> float:
    """AutoDock Vina score of one pose, in kcal/mol.

    With ``score_only=True`` the generated pose is scored where it stands, which
    is what the paper reports for designed complexes.  With ``score_only=False``
    the ligand is redocked into a box centred on ``center`` and the top pose's
    score is returned.
    """
    executable = require_binary("vina")
    cmd = [executable, "--receptor", str(receptor_pdbqt), "--ligand", str(ligand_pdbqt)]
    if score_only:
        cmd.append("--score_only")
    else:
        if center is None:
            raise ValueError("docking needs a box centre; pass center=(x, y, z)")
        cmd += ["--center_x", str(center[0]), "--center_y", str(center[1]),
                "--center_z", str(center[2]),
                "--size_x", str(box_size[0]), "--size_y", str(box_size[1]),
                "--size_z", str(box_size[2]),
                "--exhaustiveness", str(exhaustiveness), "--seed", str(seed)]
    stdout = run(cmd).stdout
    match = _VINA_SCORE_RE.search(stdout) or _VINA_TABLE_RE.search(stdout)
    if not match:
        raise ValueError(f"could not parse a Vina score from:\n{stdout[-2000:]}")
    return float(match.group(1))


def min_vina_score(receptor_pdbqt, ligand_pdbqts, **kwargs) -> float:
    """Minimum Vina score over several conformations of the same ligand."""
    scores = [vina_score(receptor_pdbqt, path, **kwargs) for path in ligand_pdbqts]
    if not scores:
        raise ValueError("no ligand poses supplied")
    return float(min(scores))


def pack_side_chains(complex_pdb, out_dir, extra_args=()) -> Path:
    """Pack side chains onto a designed backbone with the Rosetta packer.

    The paper packs side chains before scoring with Vina, since ATOMFLOW emits
    backbone frames and a ligand conformer but no side-chain atoms.
    """
    executable = require_binary("rosetta")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run([executable, "-in:file:s", str(complex_pdb), "-out:path:all", str(out_dir),
         "-packing:repack_only", "-overwrite", *extra_args])
    packed = sorted(out_dir.glob("*.pdb"))
    if not packed:
        raise FileNotFoundError(f"the Rosetta packer wrote no PDB under {out_dir}")
    return packed[0]


def prepare_pdbqt(path, out_path=None, is_receptor: bool = False) -> Path:
    """Convert a PDB/SDF to PDBQT with Meeko, falling back to Open Babel."""
    path = Path(path)
    out_path = Path(out_path) if out_path else path.with_suffix(".pdbqt")
    try:
        import meeko
    except Exception:
        import shutil
        obabel = shutil.which("obabel")
        if obabel is None:
            from atomflow_eval.external import ToolUnavailable
            raise ToolUnavailable(
                "PDBQT conversion needs either Meeko (pip install meeko) or Open Babel "
                "(conda install -c conda-forge openbabel)"
            )
        args = [obabel, str(path), "-O", str(out_path)]
        if is_receptor:
            args += ["-xr"]
        run(args)
        return out_path
    from rdkit import Chem

    mol = Chem.MolFromMolFile(str(path), removeHs=False) if path.suffix.lower() in (".sdf", ".mol") \
        else Chem.MolFromPDBFile(str(path), removeHs=False)
    if mol is None:
        raise ValueError(f"RDKit could not parse {path} for PDBQT conversion")
    mol = Chem.AddHs(mol, addCoords=True)
    prep = meeko.MoleculePreparation()
    setups = prep.prepare(mol)
    text, ok, error = meeko.PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        raise ValueError(f"Meeko failed on {path}: {error}")
    out_path.write_text(text)
    return out_path


def plip_profile(complex_pdb) -> dict:
    """Interaction profile of a protein-ligand complex via PLIP.

    Used in the paper for the luminespib (2GJ) case study to show which chemical
    interactions a designed binder forms.
    """
    plip_structure = require_module("plip.structure.preparation", "plip")
    complex_obj = plip_structure.PDBComplex()
    complex_obj.load_pdb(str(complex_pdb))
    complex_obj.analyze()
    profile = {}
    for key, site in complex_obj.interaction_sets.items():
        profile[key] = {
            "hydrophobic": len(site.hydrophobic_contacts),
            "hbond_ldon": len(site.hbonds_ldon),
            "hbond_pdon": len(site.hbonds_pdon),
            "pi_stacking": len(site.pistacking),
            "salt_bridges": len(site.saltbridge_lneg) + len(site.saltbridge_pneg),
            "water_bridges": len(site.water_bridges),
            "halogen_bonds": len(site.halogen_bonds),
            "metal_complexes": len(site.metal_complexes),
        }
    return profile
