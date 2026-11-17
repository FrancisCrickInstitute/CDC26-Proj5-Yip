"""Follow-up: the PDBbind organometallic rows and the combined organometallic pool."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path("/nemo/project/proj-datachallenge/2026/proj5-yip")
DATA = ROOT / "data"
R = {}
USABLE = lambda d: d.fits_512 & d.lig_complete & (d.resolution <= 3.0)

mf = pd.read_csv(DATA / "processed/finetune/manifest.csv", dtype={"comp_id": str})
pb = pd.read_csv(DATA / "processed/pretrain/pdbbind.csv", dtype={"ligand_code": str})
ccd = pd.read_csv(DATA / "derived/ccd_metal_ligands.csv", dtype={"comp_id": str})
A = mf[mf.tier == "A"]
Au = A[USABLE(A)]
Aclust = set(A.cluster.unique())
Apdb = set(A.pdb.str.lower())

pb["ccd_cat"] = pb.ligand_code.map(ccd.set_index("comp_id").category)
om = pb[pb.ccd_cat == "organometallic"].copy()
om["pdb_l"] = om.pdb.str.lower()
print("pdbbind organometallic rows:", len(om))
print("distinct clusters:", om.cluster.nunique())
print("all inside Tier A clusters:", bool(om.cluster.isin(Aclust).all()),
      "- rows inside:", int(om.cluster.isin(Aclust).sum()))
print("pdb codes that are ALSO Tier A sites:", sorted(set(om.pdb_l) & Apdb))
print("n with fits_512:", int(om.fits_512.sum()), "n_res median:", om.n_res.median(),
      "n_tokens median:", om.n_tokens.median())
print("\nper-row detail:")
print(om[["pdb", "ligand_code", "cluster", "n_res", "n_tokens", "fits_512",
          "n_metal_atoms", "resolution"]].to_string(index=False))
R["pdbbind_om"] = dict(rows=int(len(om)), clusters=int(om.cluster.nunique()),
                       in_A_clusters=int(om.cluster.isin(Aclust).sum()),
                       also_tierA_pdb=sorted(set(om.pdb_l) & Apdb),
                       fits512=int(om.fits_512.sum()),
                       clusters_list=sorted(om.cluster.unique()))

# which Tier A clusters do they share, and do those clusters hold usable Tier A TEST sites?
sh = sorted(set(om.cluster) & Aclust)
print("\nshared clusters (%d):" % len(sh))
for c in sh:
    a = A[A.cluster == c]
    au = Au[Au.cluster == c]
    print(f"  {c:16s} pdbbind_om={int((om.cluster==c).sum()):2d}  tierA_sites={len(a):2d} "
          f"(usable {len(au)}, splits {a.split.value_counts().to_dict()})")
R["shared_clusters"] = {c: dict(pb_om=int((om.cluster == c).sum()), A_sites=int((A.cluster == c).sum()),
                                A_usable=int((Au.cluster == c).sum()),
                                A_splits=A[A.cluster == c].split.value_counts().to_dict())
                        for c in sh}
free = om[~om.cluster.isin(set(Au.cluster))]
print("\npdbbind organometallic rows in clusters with NO usable Tier A site: %d "
      "(clusters %s)" % (len(free), sorted(free.cluster.unique())))
R["pb_om_free_of_usableA"] = dict(rows=int(len(free)), clusters=sorted(free.cluster.unique()))

# combined organometallic pool, cluster level
pool = pd.concat([
    Au.assign(src="tierA")[["src", "cluster", "pdb"]],
    om.assign(src="pdbbind")[["src", "cluster", "pdb"]],
])
print("\ncombined usable-ish organometallic pool: %d items in %d clusters"
      % (len(pool), pool.cluster.nunique()))
cs = pool.cluster.value_counts()
R["pool"] = dict(items=int(len(pool)), clusters=int(pool.cluster.nunique()))
print("\nre-split simulation over the combined pool (test = k largest clusters):")
for k in (8, 10, 12, 15, 18, 20):
    test_cl = set(cs.index[:k])
    tr = pool[~pool.cluster.isin(test_cl)]
    te = pool[pool.cluster.isin(test_cl)]
    teA = te[te.src == "tierA"]
    print(f"  k={k:2d}: test={len(te):3d} items ({len(teA)} Tier A) in {k:2d} clusters | "
          f"train={len(tr):3d} items in {tr.cluster.nunique():2d} clusters "
          f"({int((tr.src=='pdbbind').sum())} from pdbbind)")
    R.setdefault("resplit_pool", {})[str(k)] = dict(
        test_items=int(len(te)), test_tierA=int(len(teA)),
        train_items=int(len(tr)), train_clusters=int(tr.cluster.nunique()),
        train_pdbbind=int((tr.src == "pdbbind").sum()))

# how much Tier B + C + D train is left untouched (the non-organometallic baseline)
tr = mf[(mf.split == "train") & USABLE(mf)]
print("\nreference: usable train B/C/D = %s, clusters %d"
      % (tr.tier.value_counts().to_dict(), tr.cluster.nunique()))
R["bcd_train"] = dict(by_tier=tr.tier.value_counts().to_dict(), clusters=int(tr.cluster.nunique()),
                      eff=float(tr.sample_weight.sum()))
print("effective size sum(sample_weight) = %.1f" % tr.sample_weight.sum())

Path(ROOT / "pg/runs/stage2_scan2.json").write_text(json.dumps(R, indent=1, default=str))
print("\nwrote pg/runs/stage2_scan2.json")
