"""Data inventory scan for proj5-yip. Read-only. Writes one text report to stdout."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 60)

ROOT = Path("/nemo/project/proj-datachallenge/2026/proj5-yip")
DATA = ROOT / "data"
P = DATA / "processed"


def hdr(t):
    print("\n\n" + "=" * 100)
    print("## " + t)
    print("=" * 100)


def sub(t):
    print("\n--- " + t + " ---")


# ------------------------------------------------------------------ sizes
hdr("SIZES")
for d in ["pdb_mmcif", "pdbbind", "biolip", "ccd", "scope", "tmqm", "derived", "processed"]:
    p = DATA / d
    try:
        r = subprocess.run(["du", "-sh", str(p)], capture_output=True, text=True, timeout=2400)
        print(f"{d:12s} {r.stdout.strip()}")
    except Exception as e:
        print(f"{d:12s} du failed: {e}")
    sys.stdout.flush()

sub("file counts (raw mirrors)")
for d, pat in [("pdb_mmcif", "*/*.cif.gz"), ("processed/pretrain/scope", "*.cif.gz"),
               ("processed/ligands/ccd_metal", "*.sdf")]:
    n = sum(1 for _ in (DATA / d).glob(pat))
    print(f"{d:34s} {n} files")
sub("pdbbind layout")
for sd in sorted((DATA / "pdbbind").iterdir()):
    print(" ", sd.name, "dir" if sd.is_dir() else "file")
pl = DATA / "pdbbind" / "P-L"
if pl.is_dir():
    for sd in sorted(pl.iterdir()):
        n = sum(1 for _ in sd.iterdir()) if sd.is_dir() else 0
        print(f"  P-L/{sd.name}: {n} entries")
sub("finetune sites dirs")
for t in "ABCD":
    d = P / "finetune" / "sites" / t
    n = sum(1 for _ in d.iterdir()) if d.is_dir() else -1
    print(f"  sites/{t}: {n} dirs")

# ------------------------------------------------------------------ load
hdr("MANIFEST SHAPES / SCHEMA")
ft = pd.read_csv(P / "finetune/manifest.csv", low_memory=False)
pb = pd.read_csv(P / "pretrain/pdbbind.csv", low_memory=False)
sc = pd.read_csv(P / "pretrain/scope.csv", low_memory=False)
cc = pd.read_csv(P / "ligands/ccd_metal_ligands.csv", low_memory=False)
raw = pd.read_csv(P / "finetune/sites_raw.csv", low_memory=False)
scm = pd.read_csv(P / "pretrain/scope_manifest.csv", low_memory=False)
pbm = pd.read_csv(P / "pretrain/pdbbind_manifest.csv", low_memory=False)

for name, df in [("finetune/manifest.csv", ft), ("pretrain/pdbbind.csv", pb),
                 ("pretrain/scope.csv", sc), ("ligands/ccd_metal_ligands.csv", cc),
                 ("finetune/sites_raw.csv", raw), ("pretrain/scope_manifest.csv", scm),
                 ("pretrain/pdbbind_manifest.csv", pbm)]:
    sub(f"{name}  rows={len(df)}  cols={len(df.columns)}")
    info = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "n_null": df.isna().sum(),
        "n_uniq": df.nunique(dropna=True),
        "example": [str(df[c].dropna().iloc[0])[:46] if df[c].notna().any() else "" for c in df.columns],
    })
    print(info.to_string())

# ------------------------------------------------------------------ splits
hdr("SPLITS")
for name, df in [("pdbbind", pb), ("scope", sc), ("finetune", ft)]:
    sub(name)
    print("split:")
    print(df.split.value_counts(dropna=False).to_string())
    print("split_no_exclusion:")
    print(df.split_no_exclusion.value_counts(dropna=False).to_string())
    print(f"n_clusters(split): {df.cluster.nunique()}  null clusters: {int(df.cluster.isna().sum())}")

sub("clusters per split (unique cluster ids)")
for name, df in [("pdbbind", pb), ("scope", sc), ("finetune", ft)]:
    print(name, df.groupby("split").cluster.nunique().to_dict())

sub("cross-dataset cluster overlap")
cl_pb, cl_sc, cl_ft = set(pb.cluster.dropna()), set(sc.cluster.dropna()), set(ft.cluster.dropna())
print("pdbbind&scope", len(cl_pb & cl_sc), "pdbbind&finetune", len(cl_pb & cl_ft),
      "scope&finetune", len(cl_sc & cl_ft), "all three", len(cl_pb & cl_sc & cl_ft))
a_cl = set(ft[ft.tier == "A"].cluster.dropna())
print("Tier A clusters:", len(a_cl))
print("Tier A clusters by split:", ft[ft.tier == "A"].groupby("split").cluster.nunique().to_dict())
print("pdbbind rows in a Tier A cluster:", int(pb.cluster.isin(a_cl).sum()))
print("scope rows in a Tier A cluster:", int(sc.cluster.isin(a_cl).sum()))
print("finetune non-A rows in a Tier A cluster:",
      int(ft[(ft.tier != "A") & ft.cluster.isin(a_cl)].shape[0]))

sub("cluster_size / sample_weight")
for name, df in [("pdbbind", pb), ("scope", sc), ("finetune", ft)]:
    print(name, "cluster_size:", df.cluster_size.describe().round(3).to_dict())
    print(name, "sample_weight:", df.sample_weight.describe().round(5).to_dict())
    print(name, "sum(sample_weight) == effective n:", round(float(df.sample_weight.sum()), 2))

# ------------------------------------------------------------------ tiers
hdr("TIERS")
sub("tier counts (finetune manifest)")
print(ft.tier.value_counts().sort_index().to_string())
sub("tier x split")
print(pd.crosstab(ft.tier, ft.split, margins=True).to_string())
sub("tier x split_no_exclusion")
print(pd.crosstab(ft.tier, ft.split_no_exclusion, margins=True).to_string())
sub("a_subtype x split (all)")
print(pd.crosstab(ft[ft.tier == "A"].a_subtype, ft[ft.tier == "A"].split, margins=True).to_string())
sub("CCD library: category x tier")
print(pd.crosstab(cc.category, cc.tier, margins=True).to_string())
sub("CCD library: coord_source, transition_metal")
print(cc.coord_source.value_counts(dropna=False).to_string())
print(cc.transition_metal.value_counts(dropna=False).to_string())
print("ccd rows:", len(cc), " sdf files referenced:", cc.sdf.notna().sum())

# ------------------------------------------------------------------ usability
hdr("USABILITY FLAGS")
sub("finetune flags")
print("fits_512:"); print(ft.fits_512.value_counts(dropna=False).to_string())
print("lig_complete:"); print(ft.lig_complete.value_counts(dropna=False).to_string())
print("resolution: n_null =", int(ft.resolution.isna().sum()))
print(ft.resolution.describe().round(3).to_string())
print("resolution <= 3.0:", int((ft.resolution <= 3.0).sum()),
      " > 3.0:", int((ft.resolution > 3.0).sum()))
sub("lig_complete by tier (fraction partial)")
print(pd.crosstab(ft.tier, ft.lig_complete, normalize="index").round(4).to_string())
print(pd.crosstab(ft.tier, ft.lig_complete).to_string())
sub("fits_512 by tier")
print(pd.crosstab(ft.tier, ft.fits_512).to_string())
print(pd.crosstab(ft.tier, ft.fits_512, normalize="index").round(4).to_string())
sub("stepwise filter attrition (finetune, all rows)")
m1 = ft.fits_512 == True
m2 = m1 & (ft.lig_complete == True)
m3 = m2 & (ft.resolution <= 3.0)
print(f"all={len(ft)}  fits_512={int(m1.sum())}  +lig_complete={int(m2.sum())}  +res<=3.0={int(m3.sum())}")
sub("usable (fits_512 & lig_complete & res<=3) tier x split")
use = ft[m3]
print(pd.crosstab(use.tier, use.split, margins=True).to_string())
sub("usable tier x split_no_exclusion")
print(pd.crosstab(use.tier, use.split_no_exclusion, margins=True).to_string())
sub("usable a_subtype x split")
print(pd.crosstab(use[use.tier == "A"].a_subtype, use[use.tier == "A"].split, margins=True).to_string())
sub("usable: unique clusters per tier x split")
print(use.groupby(["tier", "split"]).cluster.nunique().to_string())

sub("metal_protein_contacts / min_metal_protein_dist")
print(ft.metal_protein_contacts.describe().round(3).to_string())
print("contacts == 0 (metal not coordinated by protein):", int((ft.metal_protein_contacts == 0).sum()))
print(ft.min_metal_protein_dist.describe().round(3).to_string())
print("by tier, mean contacts:")
print(ft.groupby("tier").metal_protein_contacts.agg(["mean", "median", "count"]).round(3).to_string())
print("by tier, n with 0 contacts:")
print(ft.assign(z=ft.metal_protein_contacts == 0).groupby("tier").z.sum().to_string())
print("n_metal_atoms by tier:")
print(ft.groupby("tier").n_metal_atoms.agg(["min", "median", "max", "sum"]).to_string())
print("in_pdbbind:", ft.in_pdbbind.value_counts().to_dict())

sub("pdbbind flags")
print("fits_512:"); print(pb.fits_512.value_counts(dropna=False).to_string())
print("resolution n_null =", int(pb.resolution.isna().sum()))
print(pb.resolution.describe().round(3).to_string())
print("res<=3.0:", int((pb.resolution <= 3.0).sum()))
print("has_metal:", pb.has_metal.value_counts().to_dict())
print("in_finetune_pdb:", pb.in_finetune_pdb.value_counts().to_dict())
print("fits_512 & res<=3.0:", int(((pb.fits_512 == True) & (pb.resolution <= 3.0)).sum()))
print("year:", pb.year.describe().round(1).to_dict())

# ------------------------------------------------------------------ tokens
hdr("TOKEN DISTRIBUTIONS")
QS = [0.05, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]


def tokstats(label, s_tokens):
    s_tokens = pd.Series(s_tokens).dropna()
    n = len(s_tokens)
    q = s_tokens.quantile(QS).round(1).to_dict()
    print(f"{label:34s} n={n:6d} mean={s_tokens.mean():7.1f} min={s_tokens.min():5.0f} "
          f"max={s_tokens.max():6.0f} " + " ".join(f"p{int(k*100)}={v:.0f}" for k, v in q.items()))
    for cut in (200, 384, 512):
        k = int((s_tokens <= cut).sum())
        print(f"{'':34s}   <= {cut}: {k:6d}  ({100.0*k/n:5.1f}%)")


sub("n_tokens by source")
tokstats("pdbbind n_tokens", pb.n_tokens)
tokstats("finetune n_tokens", ft.n_tokens)
tokstats("scope n_res (no n_tokens col)", sc.n_res)
sub("n_tokens by tier (finetune)")
for t in sorted(ft.tier.unique()):
    tokstats(f"tier {t}", ft[ft.tier == t].n_tokens)
sub("n_tokens by tier, usable subset only")
for t in sorted(use.tier.unique()):
    tokstats(f"tier {t} usable", use[use.tier == t].n_tokens)
sub("n_tokens by a_subtype (tier A)")
for st in sorted(ft[ft.tier == "A"].a_subtype.dropna().unique()):
    tokstats(f"A/{st}", ft[(ft.tier == "A") & (ft.a_subtype == st)].n_tokens)
sub("protein-only budget (n_tokens - n_lig_heavy) == n_res")
tokstats("pdbbind n_res", pb.n_res)
tokstats("finetune n_res", ft.n_res)
print("pdbbind: n_tokens - n_lig_heavy == n_res for all rows?",
      bool((pb.n_tokens - pb.n_lig_heavy == pb.n_res).all()))
print("finetune: n_tokens - n_lig_heavy == n_res for all rows?",
      bool((ft.n_tokens - ft.n_lig_heavy == ft.n_res).all()))
sub("n_lig_heavy")
tokstats("pdbbind n_lig_heavy", pb.n_lig_heavy)
tokstats("finetune n_lig_heavy", ft.n_lig_heavy)
for t in sorted(ft.tier.unique()):
    print(f"  tier {t} n_lig_heavy:", ft[ft.tier == t].n_lig_heavy.describe().round(2).to_dict())

# ------------------------------------------------------------------ dataset emulation
hdr("ComplexDataset EMULATION (exact filters from pg/atomflow/data.py)")


def emulate(source, df, split, split_col="split", max_tokens=512, protein_only=False,
            tiers=None, usable_only=False):
    d = df
    if split != "all":
        d = d[d[split_col] == split]
    if tiers:
        d = d[d["tier"].isin(tiers)]
    if usable_only:
        d = d[(d["fits_512"] == True) & (d["lig_complete"] == True) & (d["resolution"] <= 3.0)]
    if "n_tokens" in d and max_tokens:
        budget = d["n_tokens"] - (d["n_lig_heavy"].fillna(0) if protein_only else 0)
        d = d[budget <= max_tokens]
    return len(d)


print(f"{'source':9s} {'split_col':20s} {'split':22s} {'prot_only':9s} {'usable':6s} {'max_tok':7s} {'n':>7s}")
for split_col in ("split", "split_no_exclusion"):
    for split in ("train", "val", "test", "excluded_similar_to_A"):
        for mt in (512,):
            for po in (False, True):
                n = emulate("pdbbind", pb, split, split_col, mt, po)
                print(f"{'pdbbind':9s} {split_col:20s} {split:22s} {str(po):9s} {'-':6s} {mt:<7d} {n:7d}")
for split_col in ("split", "split_no_exclusion"):
    for split in ("train", "val", "test", "excluded_similar_to_A"):
        n = emulate("scope", sc, split, split_col)
        print(f"{'scope':9s} {split_col:20s} {split:22s} {'n/a':9s} {'-':6s} {'none':7s} {n:7d}")
for split_col in ("split", "split_no_exclusion"):
    for split in ("train", "val", "test", "excluded_similar_to_A"):
        for uo in (False, True):
            n = emulate("finetune", ft, split, split_col, 512, False, None, uo)
            print(f"{'finetune':9s} {split_col:20s} {split:22s} {'False':9s} {str(uo):6s} {512:<7d} {n:7d}")
sub("finetune per-tier, usable_only=True, max_tokens=512, split col 'split'")
for t in "ABCD":
    for split in ("train", "val", "test", "excluded_similar_to_A"):
        n = emulate("finetune", ft, split, "split", 512, False, [t], True)
        print(f"  tier {t} {split:24s} {n:6d}")
sub("finetune tier A test, usable, max_tokens sweep")
for mt in (200, 256, 384, 512):
    n = emulate("finetune", ft, "test", "split", mt, False, ["A"], True)
    print(f"  max_tokens={mt:4d}: {n}")
sub("NOTE scope has no n_tokens / n_lig_heavy column")
print("scope columns:", list(sc.columns))
print("'n_tokens' in scope:", "n_tokens" in sc.columns, " 'n_lig_heavy' in scope:",
      "n_lig_heavy" in sc.columns)
print("scope n_res min/max:", float(sc.n_res.min()), float(sc.n_res.max()))
print("scope n_res > 512:", int((sc.n_res > 512).sum()))

# ------------------------------------------------------------------ metals
hdr("METALS")
mex = ft.assign(metal=ft.metals.fillna("").str.split(",")).explode("metal")
mex = mex[mex.metal != ""]
sub("metal element x tier (site counts)")
ct = pd.crosstab(mex.metal, mex.tier, margins=True).sort_values("All", ascending=False)
print(ct.to_string())
sub("metal element x tier, usable subset")
mu = use.assign(metal=use.metals.fillna("").str.split(",")).explode("metal")
mu = mu[mu.metal != ""]
print(pd.crosstab(mu.metal, mu.tier, margins=True).sort_values("All", ascending=False).to_string())
sub("Tier A: metal x split (site counts)")
ma = mex[mex.tier == "A"]
print(pd.crosstab(ma.metal, ma.split, margins=True).sort_values("All", ascending=False).to_string())
sub("Tier A: metal x a_subtype")
print(pd.crosstab(ma.metal, ma.a_subtype, margins=True).sort_values("All", ascending=False).to_string())
sub("distinct comp_id per tier")
print(ft.groupby("tier").comp_id.nunique().to_string())
sub("top 15 comp_id per tier (redundancy)")
for t in "ABCD":
    print(f" tier {t}:", ft[ft.tier == t].comp_id.value_counts().head(15).to_dict())
sub("distinct PDB entries per tier")
print(ft.groupby("tier").pdb.nunique().to_string())

# ------------------------------------------------------------------ gaps
hdr("KNOWN GAPS")
sub("sites_raw.csv status")
vc = raw.status.value_counts(dropna=False)
print(vc.to_string())
print("total rows:", len(raw))
print("status ok:", int((raw.status == 'ok').sum()), " -> manifest rows:", len(ft),
      " difference (no modelled metal, dropped):", int((raw.status == 'ok').sum()) - len(ft))
sub("sites_raw ok rows with n_metal_atoms < 1 (dropped by 40_splits)")
ok = raw[raw.status == "ok"]
nm = ok[ok.n_metal_atoms.fillna(0) < 1]
print("count:", len(nm))
print(nm[["site_id", "tier", "comp_id", "metals", "n_lig_heavy"]].to_string())
sub("sites_raw non-ok by tier")
print(pd.crosstab(raw[raw.status != "ok"].tier, raw[raw.status != "ok"].status.str.slice(0, 40)).to_string())
sub("scope_manifest status")
print(scm.status.value_counts(dropna=False).to_string())
print("rows:", len(scm), " -> scope.csv rows:", len(sc))
sub("pdbbind_manifest status")
print(pbm.status.value_counts(dropna=False).to_string())
print("rows:", len(pbm), " -> pdbbind.csv rows:", len(pb))

sub("FILE EXISTENCE CHECK (resolve_path logic: data/, project root, data/processed/)")
BASES = [DATA, ROOT, P]


def resolve(rel):
    for b in BASES:
        if (b / str(rel)).exists():
            return b
    return None


def check(df, cols, label):
    miss = {c: 0 for c in cols}
    base_used = {c: {} for c in cols}
    bad = []
    for _, r in df.iterrows():
        for c in cols:
            v = r[c]
            if not isinstance(v, str):
                miss[c] += 1
                continue
            b = resolve(v)
            if b is None:
                miss[c] += 1
                if len(bad) < 15:
                    bad.append((c, v))
            else:
                base_used[c][str(b)] = base_used[c].get(str(b), 0) + 1
    print(f"{label}: rows={len(df)}")
    for c in cols:
        print(f"   {c}: missing={miss[c]}  roots={base_used[c]}")
    if bad:
        print("   examples of missing:", bad)


check(ft, ["protein_path", "ligand_path"], "finetune/manifest.csv")
check(sc, ["path"], "pretrain/scope.csv")
check(pb, ["protein_path", "pocket_path", "ligand_path"], "pretrain/pdbbind.csv")
check(cc, ["sdf"], "ligands/ccd_metal_ligands.csv")

# ------------------------------------------------------------------ tmqm
hdr("tmQM")
try:
    import pyarrow.parquet as pq
    f = pq.ParquetFile(P / "ligands/tmqm.parquet")
    print("rows:", f.metadata.num_rows, " row_groups:", f.metadata.num_row_groups)
    print("schema:")
    print(f.schema_arrow)
    t = f.read_row_group(0).slice(0, 2).to_pydict()
    for k, v in t.items():
        sv = str(v[0])
        print(f"  {k}: {sv[:110]}")
except Exception as e:
    print("tmqm read failed:", e)

print("\n\nDATAINV_FINISHED")
