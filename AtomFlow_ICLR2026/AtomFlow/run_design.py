"""Headless AtomFlow inference - no gradio, saves a PDB.

Usage (from the AtomFlow directory):
    python run_design.py --smiles "N[Pt](N)(Cl)Cl" --length 100 --out cisplatin.pdb
    python run_design.py --example OQO --length 100 --out oqo_baseline.pdb

Replicates app.py's predict() exactly, with two fixes:
  * torch.load(..., weights_only=False)  - torch >=2.6 changed the default to True,
    which makes the shipped checkpoint fail to load.
  * cfg is read straight out of app.py, so it can never drift from the app.
"""
import argparse, os, re, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, "./atomflow/")

from omegaconf import DictConfig  # noqa: E402
import torch  # noqa: E402


def load_cfg():
    """Pull the cfg literal out of app.py instead of duplicating it here."""
    src = open("app.py", "r", encoding="utf-8").read()
    m = re.search(r"^cfg=DictConfig\(.*\)$", src, re.M)
    if not m:
        raise RuntimeError("could not find the cfg assignment in app.py")
    ns = {"DictConfig": DictConfig}
    exec(m.group(0), ns)
    return ns["cfg"]


def load_examples():
    ex = {}
    with open("example_smiles.txt", "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            name, _, smiles = line.split(",")
            ex[name.strip()] = smiles.strip()
    return ex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smiles", help="ligand SMILES")
    ap.add_argument("--example", help="name from example_smiles.txt, e.g. OQO")
    ap.add_argument("--length", type=int, default=100, help="binder residue count (100-225)")
    ap.add_argument("--out", default="design.pdb")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.example:
        smiles = load_examples()[args.example]
    elif args.smiles:
        smiles = args.smiles
    else:
        ap.error("give --smiles or --example")

    if not torch.cuda.is_available():
        sys.exit("CUDA unavailable - AtomFlow needs a GPU (it hardcodes cuda:0).")
    if args.seed is not None:
        torch.manual_seed(args.seed)

    print(f"ligand SMILES : {smiles}")
    print(f"binder length : {args.length} residues")
    print(f"gpu           : {torch.cuda.get_device_name(0)}")

    from gm import FlowMatching
    from model.denoise import Denoise
    from data.data_pipeline import AllAtomDataPipeline, make_complex_feature
    from data.feature_pipeline import AllAtomFeaturePipeline
    from atomflow_utils import get_generation_pdb

    cfg = load_cfg()
    model = Denoise(cfg)
    fm = FlowMatching(model=model, cfg=cfg)

    print("loading checkpoint/atomflow.pt ...")
    state_dict = torch.load("checkpoint/atomflow.pt", weights_only=False)
    fm.load_state_dict(state_dict, strict=True)

    print("featurising ligand ...")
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
    batch = feature_pipeline.process_features(data, "predict")
    batch = fm.data_postprocess(batch, 0, "predict")

    for k in batch:
        batch[k] = batch[k][None, ...].to("cuda:0")

    # how many ligand-atom tokens actually made it through
    try:
        tt = batch["token_type"][0]
        print(f"tokens        : {tt.shape[0]} total")
    except Exception:
        pass

    print("sampling (this takes a minute) ...")
    with torch.no_grad():
        model.to("cuda:0").eval()
        result = fm.sample(batch)

    pdb = get_generation_pdb(batch, result)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(pdb)
    print(f"\nwrote {os.path.abspath(args.out)}  ({len(pdb.splitlines())} lines)")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
