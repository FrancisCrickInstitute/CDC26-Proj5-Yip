"""Headless runner for the ORIGINAL AtomFlow release.

app.py is a gradio app; the model call underneath it is just predict(smiles, length).
This reuses that path without the web UI, so binders can be generated in batch and
scored. It imports app.py's config verbatim rather than restating it, so there is no
chance of silently diverging from the released settings.

  python run_atomflow.py --smiles-name OQO --length 120 --out out/OQO.pdb
  python run_atomflow.py --smiles "C[S@@+](...)" --name SAM --length 150 --out out/SAM.pdb

Reports, for each generated structure: the number of protein residues and ligand atoms,
and every metal-to-protein contact under 3.0 A -- the cheap, model-free check of whether
the designed protein actually coordinates the metal.
"""
from __future__ import annotations

import argparse
import ast
import os
import sys
import time
from pathlib import Path

ATOMFLOW_DIR = Path(os.environ.get(
    "ATOMFLOW_DIR",
    "/camp/home/ghimirp/cdc26-proj5/AtomFlow_ICLR2026/AtomFlow"))

# AtomFlow expects to run from its own directory: app.py does sys.path.insert(0,'./atomflow/')
# and the vendored openfold/gm/model/data packages are resolved from there.
os.chdir(ATOMFLOW_DIR)
sys.path.insert(0, str(ATOMFLOW_DIR))
sys.path.insert(0, str(ATOMFLOW_DIR / "atomflow"))

METALS = {
    "LI", "NA", "K", "RB", "CS", "BE", "MG", "CA", "SR", "BA", "AL", "GA", "IN", "TL",
    "SN", "PB", "BI", "SC", "TI", "V", "CR", "MN", "FE", "CO", "NI", "CU", "ZN",
    "Y", "ZR", "NB", "MO", "TC", "RU", "RH", "PD", "AG", "CD", "LA", "CE", "PR", "ND",
    "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "HF", "TA", "W", "RE",
    "OS", "IR", "PT", "AU", "HG", "TH", "U",
}
DONORS = {"N", "O", "S", "P"}


def load_config():
    """Pull the cfg literal straight out of app.py without importing gradio."""
    src = (ATOMFLOW_DIR / "app.py").read_text()
    start = src.index("cfg=DictConfig(")
    expr = src[start + len("cfg=DictConfig("):]
    depth, end = 0, None
    for i, ch in enumerate(expr):
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                end = i
                break
            depth -= 1
    from omegaconf import DictConfig
    return DictConfig(ast.literal_eval(expr[:end]))


def parse_pdb_atoms(pdb_text: str):
    """(element, resname, chain, resseq, atom_name, xyz) for every ATOM/HETATM line."""
    out = []
    for line in pdb_text.splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        try:
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
        except ValueError:
            continue
        el = line[76:78].strip().upper() or line[12:16].strip()[:1].upper()
        out.append((el, line[17:20].strip(), line[21], line[22:26].strip(),
                    line[12:16].strip(), xyz, line.startswith("HETATM")))
    return out


def report_structure(pdb_text: str, label: str):
    atoms = parse_pdb_atoms(pdb_text)
    prot = [a for a in atoms if not a[6]]
    het = [a for a in atoms if a[6]]
    residues = {(a[2], a[3]) for a in prot}
    print(f"[{label}] {len(residues)} protein residues, {len(prot)} protein atoms, "
          f"{len(het)} ligand atoms")
    metals = [a for a in atoms if a[0] in METALS and a[6]]
    if not metals:
        print(f"[{label}] no metal atom in the generated complex")
        return
    for m in metals:
        contacts = []
        for p in prot:
            if p[0] not in DONORS:
                continue
            d = sum((m[5][k] - p[5][k]) ** 2 for k in range(3)) ** 0.5
            if d <= 3.0:
                contacts.append((round(d, 2), f"{p[1]}{p[3]}", p[4]))
        contacts.sort()
        print(f"[{label}] metal {m[0]}: {len(contacts)} protein donor(s) within 3.0 A"
              + (": " + ", ".join(f"{d} A {res} {an}" for d, res, an in contacts[:6])
                 if contacts else " -- NOT coordinated"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", default=None, help="SMILES string; overrides --smiles-name")
    ap.add_argument("--smiles-name", default="OQO",
                    help="name from the bundled example_smiles.txt")
    ap.add_argument("--name", default=None, help="label for output (defaults to smiles-name)")
    ap.add_argument("--length", type=int, default=120, help="designed protein length")
    ap.add_argument("--out", default=None, help="write the generated PDB here")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    import torch
    torch.manual_seed(args.seed)

    smiles, label = args.smiles, args.name or args.smiles_name
    if smiles is None:
        for line in (ATOMFLOW_DIR / "example_smiles.txt").read_text().splitlines():
            if not line.strip():
                continue
            name, _, smi = line.split(",", 2)
            if name == args.smiles_name:
                smiles = smi.strip()
                break
        if smiles is None:
            sys.exit(f"{args.smiles_name} not in example_smiles.txt")
    print(f"ligand {label}: {smiles}\nlength: {args.length}", flush=True)

    cfg = load_config()
    from gm import FlowMatching
    from model.denoise import Denoise
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    from atomflow_utils import get_generation_pdb

    print(f"cuda available: {torch.cuda.is_available()}", flush=True)
    model = Denoise(cfg)
    fm = FlowMatching(model=model, cfg=cfg)
    state = torch.load("checkpoint/atomflow.pt", map_location="cpu")
    fm.load_state_dict(state, strict=True)
    print(f"checkpoint loaded: {sum(p.numel() for p in model.parameters())/1e6:.1f}M params",
          flush=True)

    data_pipeline = AllAtomDataPipeline()
    feature_pipeline = AllAtomFeaturePipeline(config=cfg.get("data"))
    entity_feat_list = data_pipeline.process_data(
        name="EXP",
        current_data={
            "entities": [
                {"is_target": True, "length": args.length, "type": "protein"},
                {"path": [f"{smiles}.smiles"], "type": "molecule"},
            ],
            "is_distillation": False,
            "resolution": 1.0,
        },
        data_dir="",
        mode="predict",
    )
    data = make_complex_feature(entity_feat_list=entity_feat_list)
    feats = feature_pipeline.process_features(data, "predict")
    batch = fm.data_postprocess(feats, 0, "predict")
    for k in batch:
        batch[k] = batch[k][None, ...].to("cuda:0")

    t0 = time.time()
    with torch.no_grad():
        model.to("cuda:0").eval()
        result = fm.sample(batch)
    pdb = get_generation_pdb(batch, result)
    print(f"sampled in {time.time()-t0:.1f}s", flush=True)

    report_structure(pdb, label)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(pdb)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
