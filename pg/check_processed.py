"""Independent audit of data/processed manifests and splits (proj5-yip).

Checks: row counts vs README, duplicate IDs, cluster->split purity across datasets,
Tier-A leakage (no Tier-A cluster in train, excluded_similar_to_A logic),
split vs split_no_exclusion consistency, sample_weight = 1/cluster_size,
file existence for every manifest path, and a random load test of files.
Run from project root: pixi run python pg/check_processed.py
"""
import gzip
import os
import random
import sys

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data")
P = os.path.join(DATA, "processed")
random.seed(2026)
problems = []


def flag(msg):
    problems.append(msg)
    print("  !! " + msg)


def resolve(path):
    """Manifests mix 'processed/...' (rel. to data/) and 'data/...' (rel. to root)."""
    for base in (DATA, ROOT, P):
        full = os.path.join(base, path)
        if os.path.exists(full):
            return full
    return None


ft = pd.read_csv(os.path.join(P, "finetune/manifest.csv"), low_memory=False)
pb = pd.read_csv(os.path.join(P, "pretrain/pdbbind.csv"), low_memory=False)
sc = pd.read_csv(os.path.join(P, "pretrain/scope.csv"), low_memory=False)
sets = {"finetune": (ft, "site_id"), "pdbbind": (pb, "pdb"), "scope": (sc, "sid")}

print("== 1. Row counts / duplicates / missing values")
expected = {"finetune": 16499, "pdbbind": 19037, "scope": 14383}
for name, (df, key) in sets.items():
    print(f"{name}: {len(df)} rows (README {expected[name]}), unique {key}: {df[key].nunique()}")
    if len(df) != expected[name]:
        flag(f"{name} row count {len(df)} != README {expected[name]}")
    if df[key].duplicated().any():
        flag(f"{name}: {df[key].duplicated().sum()} duplicated {key}")
    for col in ("split", "split_no_exclusion", "cluster", "cluster_size", "sample_weight"):
        n = df[col].isna().sum()
        if n:
            flag(f"{name}: {n} NaN in {col}")
print("finetune tier counts:", ft["tier"].value_counts().sort_index().to_dict(), "(README A252 B396 C10664 D5187)")

print("\n== 2. Split crosstabs")
for name, (df, _) in sets.items():
    print(f"-- {name}: split x split_no_exclusion")
    print(pd.crosstab(df["split"], df["split_no_exclusion"]).to_string())

print("\n== 3. Cluster -> split purity (pooled across all datasets)")
allc = pd.concat([df[["cluster", "split", "split_no_exclusion"]].assign(ds=n) for n, (df, _) in sets.items()])
ft_a = ft[ft["tier"] == "A"]
for col in ("split", "split_no_exclusion"):
    sub = allc
    if col == "split":
        sub = allc[allc[col] != "excluded_similar_to_A"]
    nspl = sub.groupby("cluster")[col].nunique()
    bad = nspl[nspl > 1]
    print(f"{col}: {len(nspl)} clusters, {len(bad)} span >1 split")
    if len(bad):
        flag(f"{len(bad)} clusters span multiple values of {col}, e.g. {list(bad.index[:5])}")

print("\n== 4. Tier-A leakage")
a_clusters = set(ft_a["cluster"])
print(f"Tier A: {len(ft_a)} sites in {len(a_clusters)} clusters; splits {ft_a['split'].value_counts().to_dict()}")
if (ft_a["split"] == "train").any() or (ft_a["split_no_exclusion"] == "train").any():
    flag("Tier A sites present in train")
for name, (df, _) in sets.items():
    in_a = df["cluster"].isin(a_clusters)
    nonA = in_a & ~((df.get("tier") == "A") if "tier" in df else False)
    tr = df[in_a & (df["split"] == "train")]
    exc = df[in_a & (df["split"] == "excluded_similar_to_A")]
    print(f"{name}: {int(nonA.sum())} non-A items share a Tier-A cluster; "
          f"{len(exc)} marked excluded, {len(tr)} in train (must be 0)")
    if len(tr):
        flag(f"{name}: {len(tr)} items in Tier-A clusters are in split=train")
    stray = df[(df["split"] == "excluded_similar_to_A") & ~in_a]
    if len(stray):
        flag(f"{name}: {len(stray)} items excluded_similar_to_A but not in a Tier-A cluster")
    # split_no_exclusion of A-homologs: README says they go to train
    if "tier" in df:
        hom = df[in_a & (df["tier"] != "A")]
    else:
        hom = df[in_a]
    print(f"   A-homologs split_no_exclusion: {hom['split_no_exclusion'].value_counts().to_dict()}")
# test/val clusters overlap between datasets is expected (same cluster -> same split); report train/test sharing
tr_cl = set(allc.loc[allc["split"] == "train", "cluster"])
te_cl = set(allc.loc[allc["split"].isin(["test", "val"]), "cluster"])
if tr_cl & te_cl:
    flag(f"{len(tr_cl & te_cl)} clusters appear in both train and val/test")

print("\n== 5. cluster_size / sample_weight consistency")
sizes = allc.groupby("cluster").size()
for name, (df, _) in sets.items():
    recount = df["cluster"].map(sizes)
    mism = (recount != df["cluster_size"]).sum()
    wbad = ((df["sample_weight"] - 1.0 / df["cluster_size"]).abs() > 1e-3 * (1.0 / df["cluster_size"]) + 1e-5).sum()
    print(f"{name}: cluster_size != pooled recount in {mism} rows; sample_weight != 1/cluster_size in {wbad} rows")
    if wbad:
        flag(f"{name}: {wbad} rows with sample_weight != 1/cluster_size")
    if mism:
        # pooled vs per-dataset vs mmseqs member count - report only, definition may differ
        per = df.groupby("cluster")["cluster"].transform("size")
        print(f"   (per-dataset recount mismatches: {(per != df['cluster_size']).sum()})")

print("\n== 6. Usable-subset counts (fits_512 & lig_complete & res<=3.0)")
u = ft[(ft["fits_512"] == True) & (ft["lig_complete"] == True) & (ft["resolution"] <= 3.0)]
print(pd.crosstab(u["tier"], u["split"]).to_string())
print("pdbbind fits_512:", int((pb["fits_512"] == True).sum()), "(README 14,617)")

print("\n== 7. File existence (all rows)")
checks = [("finetune", ft, ["protein_path", "ligand_path"]),
          ("pdbbind", pb, ["protein_path", "pocket_path", "ligand_path"]),
          ("scope", sc, ["path"])]
resolved = {}
for name, df, cols in checks:
    for col in cols:
        paths = df[col].astype(str)
        res = paths.map(resolve)
        resolved[(name, col)] = res
        miss = res.isna().sum()
        print(f"{name}.{col}: {miss} missing of {len(df)}; e.g. {paths.iloc[0]}")
        if miss:
            flag(f"{name}.{col}: {miss} files missing, e.g. {list(paths[res.isna()].head(3))}")

print("\n== 8. Random load test")
import gemmi
from rdkit import Chem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


def load_cif(fp):
    st = gemmi.read_structure(fp)
    return sum(len(r) for ch in st[0] for r in ch)


def load_pdb(fp):
    st = gemmi.read_structure(fp)
    return sum(1 for ch in st[0] for r in ch)


def load_sdf(fp):
    m = Chem.MolFromMolFile(fp, sanitize=False, removeHs=False)
    if m is None:
        raise ValueError("MolFromMolFile returned None")
    if m.GetNumConformers() == 0:
        raise ValueError("no conformer")
    return m.GetNumAtoms()


tests = [("finetune", "protein_path", load_cif), ("finetune", "ligand_path", load_sdf),
         ("pdbbind", "protein_path", load_pdb), ("pdbbind", "ligand_path", load_sdf),
         ("scope", "path", load_cif)]
for name, col, fn in tests:
    res = resolved[(name, col)].dropna()
    idx = random.sample(list(res.index), min(300, len(res)))
    # always include all Tier A ligand files
    if name == "finetune":
        idx = sorted(set(idx) | set(ft_a.index.intersection(res.index)))
    fails = []
    for i in idx:
        try:
            fn(res[i])
        except Exception as e:  # noqa: BLE001
            fails.append((res[i], str(e)[:80]))
    print(f"{name}.{col}: {len(idx)} loaded, {len(fails)} failed")
    if fails:
        flag(f"{name}.{col}: {len(fails)}/{len(idx)} failed to load, e.g. {fails[:3]}")

# ligand heavy-atom count in SDF vs manifest for Tier A
mm = 0
for i, r in ft_a.iterrows():
    fp = resolved[("finetune", "ligand_path")][i]
    if fp is None:
        continue
    m = Chem.MolFromMolFile(fp, sanitize=False, removeHs=False)
    if m is None:
        continue
    heavy = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() > 1)
    if heavy != r["n_lig_heavy"]:
        mm += 1
print(f"Tier A: SDF heavy atoms != n_lig_heavy in {mm} of {len(ft_a)}")
if mm:
    flag(f"Tier A: {mm} ligand SDFs disagree with n_lig_heavy")

print("\n== SUMMARY")
print(f"{len(problems)} problem(s)")
for p in problems:
    print(" - " + p)
sys.exit(0)
