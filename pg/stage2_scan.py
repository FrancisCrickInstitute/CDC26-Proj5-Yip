"""Stage-2 training-data scan for the organometallic fine-tune (proj5-yip).

Measures what can serve as Stage 2 training data that is NOT Tier A and not
homologous to it. Read-only; writes one JSON + a text log.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("/nemo/project/proj-datachallenge/2026/proj5-yip")
DATA = ROOT / "data"
OUT = ROOT / "pg/runs/stage2_scan.json"
R = {}


def p(*a):
    print(*a)
    sys.stdout.flush()


def head(t):
    p("\n" + "=" * 78)
    p(t)
    p("=" * 78)


USABLE = lambda d: d.fits_512 & d.lig_complete & (d.resolution <= 3.0)
USABLE_STRICT = lambda d: d.fits_512 & d.lig_complete & (d.resolution > 0) & (d.resolution <= 3.0)

# ---------------------------------------------------------------- manifest
mf = pd.read_csv(DATA / "processed/finetune/manifest.csv", dtype={"comp_id": str})
p(f"manifest rows={len(mf)} cols={len(mf.columns)}")
R["manifest_rows"] = int(len(mf))
R["tier_counts"] = mf.tier.value_counts().to_dict()

B = mf[mf.tier == "B"].copy()
A = mf[mf.tier == "A"].copy()

head("1. TIER B PROFILE")
p("split counts:\n" + B.split.value_counts().to_string())
R["B_split"] = B.split.value_counts().to_dict()
p(f"\ndistinct comp_id={B.comp_id.nunique()}  distinct pdb={B.pdb.nunique()}  clusters={B.cluster.nunique()}")
R["B_ncomp"] = int(B.comp_id.nunique()); R["B_npdb"] = int(B.pdb.nunique())
R["B_nclust"] = int(B.cluster.nunique())

p("\ncomp_id counts (all B):\n" + B.comp_id.value_counts().head(25).to_string())
R["B_comp_all"] = B.comp_id.value_counts().head(25).to_dict()
p("\nmetals (all B):\n" + B.metals.value_counts().head(20).to_string())
R["B_metals_all"] = B.metals.value_counts().head(20).to_dict()

head("2. TIER B FILTER CASCADE (train split only)")
Bt = B[B.split == "train"].copy()
steps = [
    ("train rows", pd.Series(True, index=Bt.index)),
    ("+ fits_512", Bt.fits_512),
    ("+ lig_complete", Bt.fits_512 & Bt.lig_complete),
    ("+ resolution<=3.0 (code filter)", USABLE(Bt)),
    ("+ 0<resolution<=3.0 (strict)", USABLE_STRICT(Bt)),
]
cascade = []
for name, m in steps:
    sub = Bt[m]
    cascade.append(dict(step=name, rows=int(len(sub)), clusters=int(sub.cluster.nunique()),
                        comp_ids=int(sub.comp_id.nunique()), pdbs=int(sub.pdb.nunique())))
    p(f"{name:35s} rows={len(sub):5d} clusters={sub.cluster.nunique():4d} "
      f"comp_ids={sub.comp_id.nunique():3d} pdbs={sub.pdb.nunique():4d}")
R["B_train_cascade"] = cascade

# individual filter losses on B train
p("\nindividual filter pass rates on B train (n=%d):" % len(Bt))
for col, m in [("fits_512", Bt.fits_512), ("lig_complete", Bt.lig_complete),
               ("res<=3.0", Bt.resolution <= 3.0), ("res sentinel -1", Bt.resolution == -1.0)]:
    p(f"  {col:16s} true={int(m.sum()):5d}  false={int((~m).sum()):5d}")
R["B_train_filters"] = {"fits_512": int(Bt.fits_512.sum()),
                        "lig_complete": int(Bt.lig_complete.sum()),
                        "res_le3": int((Bt.resolution <= 3.0).sum()),
                        "res_sentinel": int((Bt.resolution == -1.0).sum()),
                        "n": int(len(Bt))}

Bu = Bt[USABLE(Bt)]
p("\nB train usable: comp_id counts:\n" + Bu.comp_id.value_counts().to_string())
R["B_train_usable_comp"] = Bu.comp_id.value_counts().to_dict()
p("\nB train usable: metals:\n" + Bu.metals.value_counts().to_string())
R["B_train_usable_metals"] = Bu.metals.value_counts().to_dict()
cs = Bu.cluster.value_counts()
p("\nB train usable: cluster sizes (within-subset):\n" + cs.to_string())
R["B_train_usable_cluster_sizes"] = cs.to_dict()
p("\nB train usable n_tokens: " + str(Bu.n_tokens.describe().round(1).to_dict()))
R["B_train_usable_tokens"] = {k: float(v) for k, v in Bu.n_tokens.describe().items()}
p("B train usable n_lig_heavy: " + str(Bu.n_lig_heavy.describe().round(1).to_dict()))
p("B train usable n_metal_atoms: " + str(Bu.n_metal_atoms.value_counts().to_dict()))
R["B_train_usable_nmetal"] = Bu.n_metal_atoms.value_counts().to_dict()
p("B train usable metal_protein_contacts==0: %d / %d"
  % (int((Bu.metal_protein_contacts == 0).sum()), len(Bu)))
R["B_train_usable_nocontact"] = int((Bu.metal_protein_contacts == 0).sum())
p("\nB all n_tokens quantiles: " + str(B.n_tokens.quantile([.5, .75, .9, .95]).round(0).to_dict()))
R["B_tokens_q"] = {str(k): float(v) for k, v in B.n_tokens.quantile([.5, .75, .9, .95]).items()}

# effective size by sample_weight
p("\nB train usable sum(sample_weight)=%.2f" % Bu.sample_weight.sum())
R["B_train_usable_effsize"] = float(Bu.sample_weight.sum())

head("3. HOMOLOGY: TIER B vs TIER A")
Aclust = set(A.cluster.unique())
R["A_nclust"] = len(Aclust)
p(f"Tier A clusters: {len(Aclust)}")
Bin = B[B.cluster.isin(Aclust)]
p(f"Tier B rows sharing a cluster with Tier A: {len(Bin)}  clusters={Bin.cluster.nunique()}")
p("  their split values: " + str(Bin.split.value_counts().to_dict()))
R["B_in_Aclusters"] = dict(rows=int(len(Bin)), clusters=int(Bin.cluster.nunique()),
                           splits=Bin.split.value_counts().to_dict())
p(f"Tier B train rows in a Tier A cluster: {int(Bt.cluster.isin(Aclust).sum())} (expect 0)")
R["B_train_in_Aclusters"] = int(Bt.cluster.isin(Aclust).sum())
p("Tier B comp_ids that also occur in Tier A: "
  + str(sorted(set(B.comp_id) & set(A.comp_id))))
R["AB_shared_comp"] = sorted(set(B.comp_id) & set(A.comp_id))
p("Tier B pdb entries that also appear in Tier A: %d"
  % len(set(B.pdb) & set(A.pdb)))
R["AB_shared_pdb"] = len(set(B.pdb) & set(A.pdb))

head("4. TIER A RE-SPLIT HEADROOM (the alternative to Tier B)")
Au = A[USABLE(A)]
p(f"Tier A rows={len(A)} usable={len(Au)} clusters(all)={A.cluster.nunique()} "
  f"clusters(usable)={Au.cluster.nunique()}")
p("usable by split: " + str(Au.split.value_counts().to_dict()))
R["A_usable"] = dict(rows=int(len(Au)), clusters=int(Au.cluster.nunique()),
                     by_split=Au.split.value_counts().to_dict())
acs = Au.cluster.value_counts()
p("\nTier A usable cluster sizes (desc):\n" + acs.to_string())
R["A_usable_cluster_sizes"] = acs.to_dict()
# how much training data is freed if we keep the k largest-coverage clusters as test
for k in (10, 12, 15, 20, 25):
    test_cl = set(acs.index[:0])  # choose test = k clusters with most sites (worst case for train)
    test_cl = set(acs.index[:k])
    tr = Au[~Au.cluster.isin(test_cl)]
    p(f"  hold out {k:2d} clusters as test -> test rows={int(Au.cluster.isin(test_cl).sum()):3d}, "
      f"train rows={len(tr):3d} in {tr.cluster.nunique():2d} clusters")
R["A_resplit"] = {str(k): dict(train_rows=int(len(Au[~Au.cluster.isin(set(acs.index[:k]))])),
                               train_clusters=int(Au[~Au.cluster.isin(set(acs.index[:k]))].cluster.nunique()),
                               test_rows=int(Au.cluster.isin(set(acs.index[:k])).sum()))
                  for k in (10, 12, 15, 20, 25)}
# transition-metal-only subset
Aom = Au[Au.a_subtype == "transition_metal_organometallic"]
p(f"\nTier A usable transition_metal_organometallic: rows={len(Aom)} clusters={Aom.cluster.nunique()}")
R["A_usable_tm"] = dict(rows=int(len(Aom)), clusters=int(Aom.cluster.nunique()))
p("Tier A usable val: rows=%d clusters=%d" % (len(Au[Au.split == "val"]),
                                              Au[Au.split == "val"].cluster.nunique()))

head("5. EXCLUDED_SIMILAR_TO_A POOL (B/C/D rows lost to the homology filter)")
exc = mf[mf.split == "excluded_similar_to_A"]
p("rows by tier: " + str(exc.tier.value_counts().to_dict()))
excu = exc[USABLE(exc)]
p("usable rows by tier: " + str(excu.tier.value_counts().to_dict()))
p("usable clusters: %d" % excu.cluster.nunique())
R["excluded_pool"] = dict(rows=exc.tier.value_counts().to_dict(),
                          usable=excu.tier.value_counts().to_dict(),
                          usable_clusters=int(excu.cluster.nunique()))

head("6. SITES_RAW LOSSES, ORGANOMETALLIC-SPECIFIC")
raw = pd.read_csv(DATA / "processed/finetune/sites_raw.csv", dtype={"comp_id": str})
p(f"sites_raw rows={len(raw)}")
rawA = raw[raw.tier == "A"]
p("Tier A raw rows=%d  status:\n%s" % (len(rawA), rawA.status.value_counts().to_string()))
R["rawA_status"] = rawA.status.value_counts().to_dict()
lost = rawA[rawA.status != "ok"]
p("\nlost Tier A sites:\n" + lost[["site_id", "comp_id", "metals", "status"]].to_string(index=False))
R["rawA_lost"] = lost[["site_id", "comp_id", "status"]].to_dict("records")
rawB = raw[raw.tier == "B"]
p("\nTier B raw rows=%d  lost=%d" % (len(rawB), int((rawB.status != "ok").sum())))
R["rawB_lost"] = int((rawB.status != "ok").sum())
# organometallic comp_ids present in raw but absent from manifest
missA = set(rawA.comp_id) - set(A.comp_id)
p("Tier A comp_ids in raw but not in manifest: %s" % sorted(missA))
R["rawA_comp_missing"] = sorted(missA)

head("7. CCD ORGANOMETALLIC INVENTORY vs WHAT WAS USED")
ccd = pd.read_csv(DATA / "derived/ccd_metal_ligands.csv", dtype={"comp_id": str})
p("category counts:\n" + ccd.category.value_counts().to_string())
R["ccd_categories"] = ccd.category.value_counts().to_dict()
om = ccd[ccd.category == "organometallic"]
cc = ccd[ccd.category == "carbonyl_cyanide_carbide"]
oc = pd.read_csv(DATA / "derived/organometallic_counts.csv", dtype={"comp_id": str})
oc_om = oc[oc.category == "organometallic"]
in_bl = oc_om[oc_om.n_pdb_entries > 0]
p(f"organometallic CCD components: {len(om)}; with BioLiP usage: {len(in_bl)}; "
  f"in manifest Tier A: {A.comp_id.nunique()}")
R["om_ccd"] = dict(total=int(len(om)), in_biolip=int(len(in_bl)),
                   in_manifest=int(A.comp_id.nunique()),
                   biolip_pdb_entries=int(in_bl.n_pdb_entries.sum()),
                   biolip_sites=int(in_bl.n_sites.sum()))
gap = in_bl[~in_bl.comp_id.isin(set(A.comp_id))]
p(f"\norganometallic components present in BioLiP but NOT in the manifest: {len(gap)}, "
  f"covering {int(gap.n_pdb_entries.sum())} PDB entries / {int(gap.n_sites.sum())} BioLiP sites")
p(gap[["comp_id", "name", "metals", "n_organyl_MC", "n_pdb_entries", "n_sites"]]
  .sort_values("n_pdb_entries", ascending=False).head(25).to_string(index=False))
R["om_gap"] = dict(n_comp=int(len(gap)), pdb_entries=int(gap.n_pdb_entries.sum()),
                   sites=int(gap.n_sites.sum()),
                   top=gap.sort_values("n_pdb_entries", ascending=False)
                   .head(15)[["comp_id", "n_pdb_entries", "n_sites"]].to_dict("records"))
p("\nM-C bond content declared in the CCD, by category (sum over components):")
for cat, g in ccd.groupby("category"):
    p(f"  {cat:28s} organyl={int(g.n_organyl_MC.sum()):5d} CO={int(g.n_carbonyl_MC.sum()):5d} "
      f"CN={int(g.n_cyanide_MC.sum()):5d} carbide={int(g.n_carbide_MC.sum()):4d}")
R["ccd_MC_by_cat"] = {cat: dict(organyl=int(g.n_organyl_MC.sum()), co=int(g.n_carbonyl_MC.sum()),
                                cn=int(g.n_cyanide_MC.sum()), carbide=int(g.n_carbide_MC.sum()))
                      for cat, g in ccd.groupby("category")}
# per-site M-C totals for tier B via comp_id join
mc = ccd.set_index("comp_id")[["n_organyl_MC", "n_carbonyl_MC", "n_cyanide_MC", "n_carbide_MC"]]
Bj = B.join(mc, on="comp_id")
p("\nTier B per-site CCD M-C totals: organyl=%d CO=%d CN=%d carbide=%d (sum over 396 sites)"
  % (Bj.n_organyl_MC.sum(), Bj.n_carbonyl_MC.sum(), Bj.n_cyanide_MC.sum(), Bj.n_carbide_MC.sum()))
R["B_site_MC"] = dict(organyl=int(Bj.n_organyl_MC.sum()), co=int(Bj.n_carbonyl_MC.sum()),
                      cn=int(Bj.n_cyanide_MC.sum()), carbide=int(Bj.n_carbide_MC.sum()))
Buj = Bj[USABLE(Bj)]
p("Tier B usable-train subset M-C: organyl=%d CO=%d CN=%d carbide=%d"
  % (Buj[Buj.split == "train"].n_organyl_MC.sum(), Buj[Buj.split == "train"].n_carbonyl_MC.sum(),
     Buj[Buj.split == "train"].n_cyanide_MC.sum(), Buj[Buj.split == "train"].n_carbide_MC.sum()))
Aj = A.join(mc, on="comp_id")
p("Tier A per-site CCD M-C totals: organyl=%d CO=%d CN=%d carbide=%d"
  % (Aj.n_organyl_MC.sum(), Aj.n_carbonyl_MC.sum(), Aj.n_cyanide_MC.sum(), Aj.n_carbide_MC.sum()))
R["A_site_MC"] = dict(organyl=int(Aj.n_organyl_MC.sum()), co=int(Aj.n_carbonyl_MC.sum()),
                      cn=int(Aj.n_cyanide_MC.sum()), carbide=int(Aj.n_carbide_MC.sum()))

head("8. PDBBIND — FULL-SET ORGANOMETALLIC CHECK (ligand_code join)")
pb = pd.read_csv(DATA / "processed/pretrain/pdbbind.csv", dtype={"ligand_code": str})
p(f"pdbbind rows={len(pb)}  distinct ligand_code={pb.ligand_code.nunique()}")
p("has_metal: " + str(pb.has_metal.value_counts().to_dict()))
p("n_metal_atoms>0: %d" % int((pb.n_metal_atoms > 0).sum()))
R["pdbbind"] = dict(rows=int(len(pb)), has_metal=pb.has_metal.value_counts().to_dict(),
                    n_metal_gt0=int((pb.n_metal_atoms > 0).sum()))
cat = ccd.set_index("comp_id").category
pb["ccd_cat"] = pb.ligand_code.map(cat)
p("\npdbbind ligand_code matched to a metal-containing CCD component:\n"
  + pb.ccd_cat.value_counts(dropna=False).to_string())
R["pdbbind_ccd_cat"] = {str(k): int(v) for k, v in pb.ccd_cat.value_counts(dropna=False).items()}
omhit = pb[pb.ccd_cat == "organometallic"]
p("\npdbbind rows whose ligand is an ORGANOMETALLIC CCD component: %d" % len(omhit))
if len(omhit):
    p(omhit[["pdb", "ligand_code", "split", "n_lig_heavy", "n_metal_atoms", "fits_512"]]
      .head(40).to_string(index=False))
R["pdbbind_om"] = omhit[["pdb", "ligand_code", "split"]].to_dict("records")[:40]
cchit = pb[pb.ccd_cat == "carbonyl_cyanide_carbide"]
p("pdbbind rows whose ligand is carbonyl/cyanide/carbide: %d  %s"
  % (len(cchit), cchit.ligand_code.value_counts().to_dict()))
R["pdbbind_cc"] = dict(n=int(len(cchit)), codes=cchit.ligand_code.value_counts().to_dict())
# overlap with finetune
p("\npdbbind rows flagged in_finetune_pdb: %d" % int(pb.in_finetune_pdb.sum()))
pbA = pb[pb.pdb.isin(set(A.pdb))]
p("pdbbind entries that are Tier A PDB entries: %d" % len(pbA))
R["pdbbind_in_tierA_pdb"] = int(len(pbA))

head("9. TMQM — LIGAND-ONLY ORGANOMETALLIC POOL (sampled M-C perception)")
try:
    tm = pd.read_parquet(DATA / "processed/ligands/tmqm.parquet")
    p(f"tmqm rows={len(tm)} cols={list(tm.columns)[:15]}")
    R["tmqm_rows"] = int(len(tm))
    rng = np.random.default_rng(2026)
    idx = rng.choice(len(tm), size=min(3000, len(tm)), replace=False)
    TRANS = set("SC TI V CR MN FE CO NI CU ZN Y ZR NB MO TC RU RH PD AG CD HF TA W RE OS IR PT AU HG".split())
    # covalent radii (A) for the distance rule used in the earlier bond diagnostic
    CR = {"C": 0.76}
    MR = 1.45  # generic transition-metal covalent radius; deliberately coarse
    nmc = 0
    tot = 0
    mcbonds = 0
    for i in idx:
        row = tm.iloc[int(i)]
        els = list(row["elements"])
        xyz = np.asarray(row["coords"], dtype=float).reshape(-1, 3)
        els = [e.upper() for e in els]
        mi = [j for j, e in enumerate(els) if e in TRANS]
        ci = [j for j, e in enumerate(els) if e == "C"]
        tot += 1
        if not mi or not ci:
            continue
        d = np.linalg.norm(xyz[mi][:, None, :] - xyz[ci][None, :, :], axis=-1)
        nb = int((d <= (MR + CR["C"] + 0.45)).sum())
        if nb:
            nmc += 1
            mcbonds += nb
    p(f"tmqm sample n={tot}: complexes with >=1 M-C contact (<=2.66 A) = {nmc} ({100*nmc/tot:.1f}%), "
      f"total M-C contacts = {mcbonds}")
    R["tmqm_sample"] = dict(n=tot, with_MC=nmc, frac=round(nmc / tot, 4), mc_contacts=mcbonds)
except Exception as e:
    p("tmqm failed: %r" % (e,))
    R["tmqm_error"] = repr(e)

head("10. CCD LIGAND LIBRARY — organometallic SDFs available without protein")
lig = pd.read_csv(DATA / "processed/ligands/ccd_metal_ligands.csv", dtype={"comp_id": str})
p("library rows=%d; tier counts:\n%s" % (len(lig), lig.tier.value_counts().to_string()))
ligA = lig[lig.tier == "A"]
p("\nTier-A-chemistry ligands in the library: %d; coord_source:\n%s"
  % (len(ligA), ligA.coord_source.value_counts().to_string()))
p("of those, comp_id NOT used by any Tier A site: %d"
  % int((~ligA.comp_id.isin(set(A.comp_id))).sum()))
R["lig_library"] = dict(rows=int(len(lig)), tierA=int(len(ligA)),
                        coord_source=ligA.coord_source.value_counts().to_dict(),
                        tierA_unused=int((~ligA.comp_id.isin(set(A.comp_id))).sum()))

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(R, indent=1, default=str))
p("\nwrote %s" % OUT)
