"""Datasets over the data-challenge manifests.

Three sources, one item format:
  pdbbind  pretrain/pdbbind.csv  protein (.pdb, chains touching the ligand) + ligand .sdf
  scope    pretrain/scope.csv    protein only (.cif.gz)
  finetune finetune/manifest.csv protein (.cif.gz) + metal-ligand .sdf

Path roots differ between manifests (fine-tune/SCOPe paths are relative to `data/`,
PDBbind paths to the project root), so `resolve_path` tries both.

Splits: `split` excludes everything homologous to Tier A -- use it for the stage-2
evaluation. `split_no_exclusion` keeps those items in train and reproduces the paper.
Redundancy is handled by sampling with `sample_weight` (= 1 / cluster_size).

Parsed items are cached as .npz (one file per item) because gemmi/RDKit parsing is far
slower than the GPU step; the cache is keyed by item id and is safe to delete.
"""
from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset

from . import features as F

RDLogger.DisableLog("rdApp.*")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data"
PROCESSED = DATA / "processed"

BACKBONE = ("N", "CA", "C")


def resolve_path(rel: str) -> Path:
    """Manifests mix roots: 'processed/...' is relative to data/, 'data/...' to the project."""
    for base in (DATA, PROJECT_ROOT, PROCESSED):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(rel)


# --------------------------------------------------------------------------- parsing
DONOR_ELEMENTS = {"N", "O", "S", "P"}


def _protein_from_structure(st: gemmi.Structure, keep_chains: set[str] | None):
    """Backbone coordinates of complete residues, plus each residue's donor atoms.

    Returns (xyz (R,3,3), res_idx, chain_idx, donors) where `donors` is a ragged list of
    (k, 3) arrays holding every N/O/S/P atom of that residue -- side chains included. Those
    are the atoms that actually coordinate a metal: in myoglobin the Fe-NE2 distance is
    2.20 A while the same residue's CA is 6.49 A away, so a CA-only representation cannot
    express coordination at all.
    """
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    xyz, res_idx, chain_idx, donors = [], [], [], []
    for ci, chain in enumerate(st[0]):
        if keep_chains is not None and chain.name not in keep_chains:
            continue
        for res in chain:
            info = gemmi.find_tabulated_residue(res.name)
            if not (info and info.is_amino_acid()):
                continue
            atoms = {}
            for name in BACKBONE:
                a = res.find_atom(name, "*")
                if a is not None:
                    atoms[name] = [a.pos.x, a.pos.y, a.pos.z]
            if len(atoms) != 3:        # incomplete backbone: the frame is undefined
                continue
            xyz.append([atoms[n] for n in BACKBONE])
            res_idx.append(res.seqid.num)
            chain_idx.append(ci)
            d = [[a.pos.x, a.pos.y, a.pos.z] for a in res
                 if a.element.name in DONOR_ELEMENTS]
            donors.append(np.asarray(d, dtype=np.float32).reshape(-1, 3))
    if not xyz:
        return None
    return (np.asarray(xyz, dtype=np.float32), np.asarray(res_idx, dtype=np.int64),
            np.asarray(chain_idx, dtype=np.int64), donors)


def load_protein(path: Path, keep_chains: set[str] | None = None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        st = gemmi.read_structure(str(path))
    return _protein_from_structure(st, keep_chains)


def load_ligand(path: Path):
    """Unsanitised load (metal complexes fail sanitisation) -> (mol, positions (A,3))."""
    mol = Chem.MolFromMolFile(str(path), sanitize=False, removeHs=False)
    if mol is None or mol.GetNumConformers() == 0:
        return None
    mol = Chem.RWMol(mol)
    # Drop hydrogens: the data package is mostly heavy-atom only, so keep that consistent.
    for a in reversed([a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() == 1]):
        mol.RemoveAtom(a)
    mol = mol.GetMol()
    if mol.GetNumAtoms() == 0:
        return None
    pos = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
    if not np.isfinite(pos).all():
        return None
    return mol, pos


def build_item(protein_path: Path | None, ligand_path: Path | None,
               keep_chains: set[str] | None = None) -> dict | None:
    """Parse one complex into plain arrays. Ligand tokens come first, then residues."""
    lig_feat = np.zeros((0, F.TOKEN_FEAT_DIM), dtype=np.float32)
    lig_pos = np.zeros((0, 3), dtype=np.float32)
    triplets = np.zeros((0, 3), dtype=np.int64)
    bond_feat = coord_feat = None
    metal_idx = np.zeros((0,), dtype=np.int64)
    if ligand_path is not None:
        got = load_ligand(ligand_path)
        if got is None:
            return None
        mol, lig_pos = got
        # The mol is unsanitised, so RDKit has perceived no aromaticity at all (measured:
        # GetIsAromatic() is False on every atom of every ligand in the package). Both
        # properties are recovered here, from the ligand's own atoms only -- never from the
        # protein, which is the thing being designed.
        arom_atoms, arom_bonds = F.perceive_aromatic_rings(mol, lig_pos)
        hapt = F.haptic_pairs(mol)
        lig_feat = F.ligand_token_features(mol, aromatic_atoms=arom_atoms)
        bond_feat, coord_feat = F.ligand_bond_features(
            mol, aromatic_bonds=arom_bonds, haptic=hapt)
        triplets = F.atom_frame_triplets(mol)
        metal_idx = np.asarray(
            [a.GetIdx() for a in mol.GetAtoms() if F.is_metal(a.GetSymbol())],
            dtype=np.int64)
    n_lig = len(lig_pos)

    bb = np.zeros((0, 3, 3), dtype=np.float32)
    rel_pos, donors = None, []
    if protein_path is not None:
        got = load_protein(protein_path, keep_chains)
        if got is None:
            return None
        bb, res_idx, chain_idx, donors = got
        rel_pos = F.relative_position_features(res_idx, chain_idx)
    n_res = len(bb)
    if n_lig + n_res == 0:
        return None

    token_feat = np.concatenate([lig_feat, F.residue_token_features(n_res)], axis=0)
    pair_feat = F.assemble_pair_features(n_lig, bond_feat, coord_feat, rel_pos)

    # Ground-truth metal-protein coordination: for every metal atom, the distance to the
    # CLOSEST donor atom (N/O/S/P, side chains included) of each residue. This is a training
    # TARGET, never an input feature -- the protein is being designed, so at generation time
    # there is no residue whose identity or rotamer we could condition on.
    metal_res_dist = np.full((len(metal_idx), n_res), np.inf, dtype=np.float32)
    for a, mi in enumerate(metal_idx):
        m = lig_pos[mi]
        for r, dn in enumerate(donors):
            if len(dn):
                metal_res_dist[a, r] = float(np.sqrt(((dn - m) ** 2).sum(-1).min()))
    metal_res_dist[~np.isfinite(metal_res_dist)] = 99.0
    pos = np.concatenate([lig_pos, bb[:, 1, :]], axis=0)        # CA for residues
    if not np.isfinite(pos).all():
        return None
    return dict(
        pos=pos.astype(np.float32),
        token_feat=token_feat.astype(np.float32),
        pair_feat=pair_feat.astype(np.float32),
        backbone=bb.astype(np.float32),                          # (n_res, 3, 3) N, CA, C
        triplets=triplets.astype(np.int64),                      # (n_lig, 3)
        is_ligand=np.concatenate([np.ones(n_lig), np.zeros(n_res)]).astype(np.float32),
        n_lig=np.int64(n_lig), n_res=np.int64(n_res),
        metal_idx=metal_idx,
        metal_res_dist=metal_res_dist,
    )


# --------------------------------------------------------------------------- dataset
@dataclass
class Source:
    name: str
    manifest: Path
    id_col: str
    protein_col: str | None
    ligand_col: str | None
    chains_col: str | None = None


SOURCES = {
    "pdbbind": Source("pdbbind", PROCESSED / "pretrain/pdbbind.csv", "pdb",
                      "protein_path", "ligand_path", "contact_chains"),
    "scope": Source("scope", PROCESSED / "pretrain/scope.csv", "sid", "path", None),
    "finetune": Source("finetune", PROCESSED / "finetune/manifest.csv", "site_id",
                       "protein_path", "ligand_path"),
}


class ComplexDataset(Dataset):
    """Items from one manifest, filtered by split and token budget.

    protein_only=True drops the ligand (stage 1 of the paper trains on protein alone).
    `sample_weight` from the manifest is exposed for the weighted sampler.
    """

    def __init__(self, source: str, split: str, split_col: str = "split",
                 max_tokens: int = 512, protein_only: bool = False,
                 cache_dir: Path | None = None, tiers: list[str] | None = None,
                 usable_only: bool = False, limit: int | None = None):
        src = SOURCES[source]
        df = pd.read_csv(src.manifest, low_memory=False)
        if split != "all":
            df = df[df[split_col] == split]
        if tiers:
            df = df[df["tier"].isin(tiers)]
        if usable_only:
            df = df[(df["fits_512"] == True) & (df["lig_complete"] == True)  # noqa: E712
                    & (df["resolution"] <= 3.0)]
        if "n_tokens" in df and max_tokens:
            # n_tokens counts residues + ligand heavy atoms; protein-only items are smaller.
            budget = df["n_tokens"] - (df["n_lig_heavy"].fillna(0) if protein_only else 0)
            df = df[budget <= max_tokens]
        df = df.reset_index(drop=True)
        if limit:
            df = df.iloc[:limit].reset_index(drop=True)
        if len(df) == 0:
            raise ValueError(f"no items for {source}/{split_col}={split}")
        self.src, self.df, self.protein_only = src, df, protein_only
        self.weights = (df["sample_weight"].to_numpy(dtype=np.float64)
                        if "sample_weight" in df else np.ones(len(df)))
        # Versioned by the feature layout: a stale .npz from an older layout would load
        # with the wrong channel count and train on silently wrong features.
        self.cache_dir = (Path(cache_dir) / f"v{F.FEATURE_VERSION}" / source
                          if cache_dir else None)
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.df)

    def _parse(self, row) -> dict | None:
        prot = resolve_path(row[self.src.protein_col]) if self.src.protein_col else None
        lig = None
        if not self.protein_only and self.src.ligand_col:
            lig = resolve_path(row[self.src.ligand_col])
        chains = None
        if self.src.chains_col and isinstance(row.get(self.src.chains_col), str):
            chains = {c.strip() for c in row[self.src.chains_col].split(",") if c.strip()}
        return build_item(prot, lig, chains)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        key = f"{row[self.src.id_col]}{'_prot' if self.protein_only else ''}"
        path = self.cache_dir / f"{key}.npz" if self.cache_dir else None
        if path is not None and path.exists():
            try:
                with np.load(path) as z:
                    return {k: z[k] for k in z.files}
            except Exception:
                path.unlink(missing_ok=True)    # truncated cache file: reparse
        try:
            item = self._parse(row)
        except Exception as e:                  # a handful of files are known to be odd
            warnings.warn(f"{key}: {e}")
            item = None
        if item is None:
            return None
        if path is not None:
            tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
            np.savez(tmp, **item)               # write-then-rename keeps the cache atomic
            tmp.replace(path)
        return item


class MixtureDataset(Dataset):
    """Samples several datasets in fixed proportion (the paper samples SCOPe and PDBbind
    equally). Indices are drawn by the sampler, so this just concatenates and remaps."""

    def __init__(self, datasets: list[Dataset], proportions: list[float] | None = None):
        self.datasets = datasets
        self.offsets = np.cumsum([0] + [len(d) for d in datasets])
        p = np.asarray(proportions if proportions else [1.0] * len(datasets), dtype=np.float64)
        p = p / p.sum()
        w = []
        for ds, frac in zip(datasets, p):
            dw = np.asarray(ds.weights, dtype=np.float64)
            w.append(dw / dw.sum() * frac)      # within-set weight x across-set proportion
        self.weights = np.concatenate(w)

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, i):
        k = int(np.searchsorted(self.offsets, i, side="right") - 1)
        return self.datasets[k][i - self.offsets[k]]


def collate(batch: list[dict | None]) -> dict | None:
    """Pad a batch to the longest item. Returns None if every item failed to parse."""
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    n = max(len(b["pos"]) for b in batch)
    bsz = len(batch)
    out = dict(
        pos=torch.zeros(bsz, n, 3),
        token_feat=torch.zeros(bsz, n, F.TOKEN_FEAT_DIM),
        pair_feat=torch.zeros(bsz, n, n, F.PAIR_FEAT_DIM),
        backbone=torch.zeros(bsz, n, 3, 3),
        triplets=torch.zeros(bsz, n, 3, dtype=torch.long),
        is_ligand=torch.zeros(bsz, n),
        mask=torch.zeros(bsz, n),
        is_metal=torch.zeros(bsz, n),
        coord_dist=torch.zeros(bsz, n, n),      # metal -> residue donor distance (A)
        coord_mask=torch.zeros(bsz, n, n),      # which (metal, residue) pairs are supervised
    )
    for i, b in enumerate(batch):
        m, n_lig, n_res = len(b["pos"]), int(b["n_lig"]), int(b["n_res"])
        out["pos"][i, :m] = torch.from_numpy(b["pos"])
        out["token_feat"][i, :m] = torch.from_numpy(b["token_feat"])
        out["pair_feat"][i, :m, :m] = torch.from_numpy(b["pair_feat"])
        out["is_ligand"][i, :m] = torch.from_numpy(b["is_ligand"])
        out["mask"][i, :m] = 1.0
        if n_res:
            out["backbone"][i, n_lig:m] = torch.from_numpy(b["backbone"])
        # Triplets index into the token sequence; ligand atoms occupy [0, n_lig).
        tri = torch.arange(n, dtype=torch.long)[:, None].repeat(1, 3)
        if n_lig:
            tri[:n_lig] = torch.from_numpy(b["triplets"])
        out["triplets"][i] = tri

        # Scatter the (n_metal, n_res) target into the (N, N) token grid, symmetrically.
        midx = b.get("metal_idx")
        if midx is not None and len(midx) and n_res:
            d = torch.from_numpy(np.asarray(b["metal_res_dist"], dtype=np.float32))
            rows = torch.from_numpy(np.asarray(midx, dtype=np.int64))
            cols = torch.arange(n_lig, m, dtype=torch.long)
            out["is_metal"][i, rows] = 1.0
            grid_r = rows[:, None].expand(-1, len(cols))
            grid_c = cols[None, :].expand(len(rows), -1)
            out["coord_dist"][i, grid_r, grid_c] = d
            out["coord_dist"][i, grid_c, grid_r] = d
            out["coord_mask"][i, grid_r, grid_c] = 1.0
            out["coord_mask"][i, grid_c, grid_r] = 1.0
    return out
