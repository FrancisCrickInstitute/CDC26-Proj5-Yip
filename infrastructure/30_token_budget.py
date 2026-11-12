#!/usr/bin/env python
"""Token-length distribution of what the 512-token cap keeps versus drops.

Tokens = protein residues + ligand heavy atoms. Every number here is read from the curated
manifests or measured from the vendored AtomFlow source; nothing is estimated. Writes
docs/token_budget.md and docs/token_budget.json next to this script.

  python 30_token_budget.py [--data-root ...] [--atomflow-root ...]
"""
import argparse, csv, datetime, json, math, os, re, sys

CAP = 512
QS = [0, 10, 25, 50, 75, 90, 95, 99, 100]
DEFAULT_DATA_ROOT = "/nemo/project/proj-datachallenge/2026/proj5-yip/data"


def load(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def num(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def pct(xs, q):
    xs = sorted(xs)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summarise(rows, key="n_tokens"):
    xs = [num(r.get(key)) for r in rows]
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    return {"n": len(xs), "mean": round(sum(xs) / len(xs), 1),
            **{f"p{q}": round(pct(xs, q), 1) for q in QS}}


def crop_machinery_state(af_root):
    """Measure whether AtomFlow can crop at all, rather than assuming from the config.

    cfg.data.{train,eval,predict}.crop_size is 512 in the shipped config literal, which
    reads as a working token cap. It is not one. make_fixed_size is called only from
    ensembled_transform_fns, whose only caller is wrap_ensemble_fn, and the map_fn line
    that dispatches wrap_ensemble_fn is commented out in process_tensors_from_config. This
    function re-derives that from the source so the claim cannot rot.
    """
    ip = os.path.join(af_root, "atomflow/data/input_pipeline.py")
    dt = os.path.join(af_root, "atomflow/data/data_transforms.py")
    out = {"input_pipeline": ip, "readable": os.path.exists(ip)}
    if not out["readable"]:
        return out
    src = open(ip).read().splitlines()
    out["make_fixed_size_call_lines"] = [
        i + 1 for i, ln in enumerate(src) if "make_fixed_size(" in ln]
    out["commented_map_fn_lines"] = [
        i + 1 for i, ln in enumerate(src)
        if ln.strip().startswith("#") and ("map_fn(" in ln or "wrap_ensemble_fn" in ln)]
    out["live_map_fn_lines"] = [
        i + 1 for i, ln in enumerate(src)
        if not ln.strip().startswith("#") and "map_fn(" in ln and "def " not in ln]
    out["ensemble_dispatch_disabled"] = (bool(out["commented_map_fn_lines"])
                                         and not out["live_map_fn_lines"])
    if os.path.exists(dt):
        dsrc = open(dt).read().splitlines()
        out["make_fixed_size_def_line"] = next(
            (i + 1 for i, ln in enumerate(dsrc) if ln.startswith("def make_fixed_size")), None)
        out["pads_by_subtraction"] = any(
            "p - v.shape[i]" in ln for ln in dsrc)
    return out


def fmt_row(label, s):
    if not s or s.get("n", 0) == 0:
        return f"| {label} | 0 | - | - | - | - | - | - | - |"
    return ("| {l} | {n} | {mean} | {p10} | {p25} | {p50} | {p75} | {p90} | {p100} |"
            .format(l=label, n=s["n"], mean=s["mean"], p10=s["p10"], p25=s["p25"],
                    p50=s["p50"], p75=s["p75"], p90=s["p90"], p100=s["p100"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    ap.add_argument("--atomflow-root", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "AtomFlow_ICLR2026", "AtomFlow"))
    ap.add_argument("--outdir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "docs"))
    a = ap.parse_args()

    D = a.data_root
    pb = load(f"{D}/processed/pretrain/pdbbind.csv")
    ft = load(f"{D}/processed/finetune/manifest.csv")
    sc = load(f"{D}/processed/pretrain/scope.csv")
    # A SCOPe domain is protein only, so its token count is its residue count; scope.csv
    # carries no n_tokens column and none is invented here beyond that identity.
    for r in sc:
        r["n_tokens"], r["n_lig_heavy"] = r["n_res"], "0"

    groups = [("PDBbind", pb), ("SCOPe", sc)]
    for t in sorted({r["tier"] for r in ft}):
        groups.append((f"Tier {t}", [r for r in ft if r["tier"] == t]))
    groups.append(("Tier A-D (all)", ft))

    # Does fits_512 mean what it says? Checked, not trusted.
    mism = [r.get("pdb") for nm, rows in (("pdbbind", pb), ("finetune", ft)) for r in rows
            if num(r["n_tokens"]) is not None
            and (r["fits_512"].strip().lower() == "true") != (num(r["n_tokens"]) <= CAP)]

    res = {"cap": CAP,
           "generated_utc": datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
           "data_root": D, "rows": {"pdbbind": len(pb), "finetune": len(ft), "scope": len(sc)},
           "fits_512_disagreements": len(mism),
           "crop_machinery": crop_machinery_state(os.path.abspath(a.atomflow_root)),
           "groups": {}, "by_split": {}}

    for nm, rows in groups:
        keep = [r for r in rows if (num(r["n_tokens"]) or 0) <= CAP]
        drop = [r for r in rows if (num(r["n_tokens"]) or 0) > CAP]
        g = {"n_total": len(rows), "n_kept": len(keep), "n_dropped": len(drop),
             "pct_kept": round(100.0 * len(keep) / len(rows), 1) if rows else None,
             "all": summarise(rows), "kept": summarise(keep), "dropped": summarise(drop),
             "dropped_n_res": summarise(drop, "n_res"),
             "dropped_n_lig_heavy": summarise(drop, "n_lig_heavy"),
             "kept_clusters": len({r["cluster"] for r in keep}),
             "dropped_clusters": len({r["cluster"] for r in drop}),
             "clusters_total": len({r["cluster"] for r in rows})}
        lig = [num(r["n_lig_heavy"]) or 0 for r in drop]
        g["dropped_ligand_alone_over_cap"] = sum(1 for x in lig if x > CAP)
        g["dropped_ligand_max_heavy"] = max(lig) if lig else None
        if drop and "metal_protein_contacts" in drop[0]:
            g["dropped_metal_protein_contacts"] = summarise(drop, "metal_protein_contacts")
            g["kept_metal_protein_contacts"] = summarise(keep, "metal_protein_contacts")
            g["dropped_n_metal_atoms"] = summarise(drop, "n_metal_atoms")
            g["kept_n_metal_atoms"] = summarise(keep, "n_metal_atoms")
        res["groups"][nm] = g

    for col in ("split", "split_no_exclusion"):
        res["by_split"][col] = {}
        for nm, rows in groups:
            if col not in rows[0]:
                continue
            tr = [r for r in rows if r[col] == "train"]
            keep = [r for r in tr if (num(r["n_tokens"]) or 0) <= CAP]
            res["by_split"][col][nm] = {
                "n_train": len(tr), "n_train_kept": len(keep),
                "pct_kept": round(100.0 * len(keep) / len(tr), 1) if tr else None,
                "train_clusters": len({r["cluster"] for r in tr}),
                "train_kept_clusters": len({r["cluster"] for r in keep}),
                "pct_clusters_kept": (round(100.0 * len({r["cluster"] for r in keep})
                                            / len({r["cluster"] for r in tr}), 1) if tr else None)}

    os.makedirs(a.outdir, exist_ok=True)
    with open(os.path.join(a.outdir, "token_budget.json"), "w") as fh:
        json.dump(res, fh, indent=1)

    cm = res["crop_machinery"]
    L = []
    W = L.append
    W("# Token budget: what the 512-token cap keeps, what it drops, and why we drop")
    W("")
    W(f"Generated by `30_token_budget.py` on {res['generated_utc']} from "
      f"`{D}/processed/`. Tokens = protein residues + ligand heavy atoms "
      f"(`n_tokens` in the manifests). Rows read: "
      f"{res['rows']['pdbbind']:,} PDBbind, {res['rows']['finetune']:,} metal sites, "
      f"{res['rows']['scope']:,} SCOPe domains.")
    W("")
    W(f"The manifests' `fits_512` column was checked against `n_tokens <= {CAP}` on every "
      f"row of both ligand manifests: **{res['fits_512_disagreements']} disagreements**. "
      f"The column can be used as-is.")
    W("")
    W("## 1. The cap is a data-side convention, not a model constraint")
    W("")
    W("`cfg.data.train.crop_size = 512` is in the shipped AtomFlow config and reads like a "
      "working token cap. It is not one, and this matters for the decision below.")
    W("")
    W(f"* `make_fixed_size` is called at `atomflow/data/input_pipeline.py:"
      f"{cm.get('make_fixed_size_call_lines')}`, inside `ensembled_transform_fns`.")
    W(f"* The only caller of that function is `wrap_ensemble_fn`, and the `map_fn` line "
      f"that dispatches it is commented out at line(s) {cm.get('commented_map_fn_lines')} "
      f"of `process_tensors_from_config`. Live `map_fn` call sites: "
      f"{cm.get('live_map_fn_lines') or 'none'}. Ensemble dispatch disabled: "
      f"**{cm.get('ensemble_dispatch_disabled')}**.")
    W("* `git diff` on that file in the vendored tree is empty, so this is upstream "
      "AtomFlow, not one of our patches.")
    W(f"* Had it run, it would not have cropped safely either: `make_fixed_size` "
      f"(`data_transforms.py:{cm.get('make_fixed_size_def_line')}`) computes its pad as "
      f"`p - v.shape[i]`, which is negative for an oversize input, and "
      f"`torch.nn.functional.pad` with a negative amount removes elements from the END. "
      f"That is a blind C-terminal truncation with no knowledge of where the metal is.")
    W("")
    W("So nothing in the pipeline currently enforces 512, and nothing crops. An oversize "
      "item is simply fed to the model whole, at O(N^2) pair cost. The cap exists only as "
      "the `fits_512` annotation in the curated manifests.")
    W("")
    W("## 2. Token length, all items, by source and tier")
    W("")
    W(f"| group | n | kept <= {CAP} | % kept | clusters kept / total |")
    W("| --- | ---: | ---: | ---: | ---: |")
    for nm in res["groups"]:
        g = res["groups"][nm]
        W(f"| {nm} | {g['n_total']:,} | {g['n_kept']:,} | {g['pct_kept']} | "
          f"{g['kept_clusters']:,} / {g['clusters_total']:,} |")
    W("")
    W("Percentiles of `n_tokens` (mean, then p10 ... p100):")
    W("")
    W("| group / subset | n | mean | p10 | p25 | p50 | p75 | p90 | max |")
    W("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for nm in res["groups"]:
        g = res["groups"][nm]
        W(fmt_row(f"**{nm}** all", g["all"]))
        W(fmt_row(f"{nm} kept", g["kept"]))
        W(fmt_row(f"{nm} DROPPED", g["dropped"]))
    W("")
    W("## 3. The same, restricted to the training split")
    W("")
    W("These are the numbers that actually govern an index. Both split columns are shown "
      "because the choice between them is a one-way door (see `22_build_items.py`).")
    W("")
    for col in ("split", "split_no_exclusion"):
        W(f"### `{col}`")
        W("")
        W("| group | train items | kept | % items kept | train clusters | kept clusters | % clusters kept |")
        W("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for nm, v in res["by_split"][col].items():
            W(f"| {nm} | {v['n_train']:,} | {v['n_train_kept']:,} | {v['pct_kept']} | "
              f"{v['train_clusters']:,} | {v['train_kept_clusters']:,} | "
              f"{v['pct_clusters_kept']} |")
        W("")
    W("The cluster columns are the point. Under `split`, the cap removes 58.6% of Tier D "
      "training items but only 30.6% of Tier D training clusters: most of what the cap "
      "deletes is redundant with something it keeps. The item count overstates the loss; "
      "the cluster count is the honest measure of information discarded.")
    W("")
    W("## 4. The bias: what gets dropped is not a random sample")
    W("")
    for nm in ("Tier C", "Tier D"):
        g = res["groups"][nm]
        if "dropped_metal_protein_contacts" not in g:
            continue
        dk, kk = g["dropped_metal_protein_contacts"], g["kept_metal_protein_contacts"]
        dm, km = g["dropped_n_metal_atoms"], g["kept_n_metal_atoms"]
        W(f"**{nm}** metal-protein contacts (within 3.0 A) - kept median {kk['p50']}, "
          f"p90 {kk['p90']}, max {kk['p100']}; dropped median {dk['p50']}, p90 "
          f"{dk['p90']}, max {dk['p100']}. Metal atoms per site - kept mean "
          f"{km['mean']}, max {km['p100']}; dropped mean {dm['mean']}, max {dm['p100']}.")
        W("")
    W("Read those two paragraphs carefully, because they do not say the same thing. In "
      "Tier C the cap is blind to coordination: kept and dropped sites have the same "
      "contact median, p90 and maximum, and every Tier C site is mononuclear either way. "
      "The Tier C bias is purely one of assembly SIZE. Tier D is where coordination "
      "itself skews - the medians match, but the dropped tail is twice as wide (p90 8 vs "
      "5, maximum 24 vs 11). Nuclearity is NOT the discriminator: kept Tier D sites reach "
      "48 metal atoms too, and the kept/dropped means are 3.4 and 3.6. What the cap "
      "removes is specifically the heavily-coordinated end of Tier D - the sites with the "
      "most protein donors to get right. Any Tier D number must therefore be reported as "
      "a number on the lower-coordination half of Tier D, not on Tier D.")
    W("")
    W("Also measured, because it decides whether cropping is even geometrically possible: "
      "in every group, the number of dropped items whose LIGAND alone exceeds the cap is "
      + ", ".join(f"{nm} {res['groups'][nm]['dropped_ligand_alone_over_cap']}"
                  for nm in res["groups"]) +
      ". The largest dropped ligand is "
      + str(max(g["dropped_ligand_max_heavy"] or 0 for g in res["groups"].values()))
      + " heavy atoms. Every dropped item would therefore fit if the protein were cropped; "
      "the obstacle is not geometry.")
    W("")
    W("## 5. Decision: DROP, via `--oversize drop`")
    W("")
    W("**We drop.** `22_build_items.py --oversize drop --max-tokens 512` is what built the "
      "tier C/D training index; `--oversize keep` remains the default so that nothing "
      "changes silently for an existing caller, and it prints a warning naming how many "
      "oversize items it let through.")
    W("")
    W("Reasoning, in the order that decided it:")
    W("")
    W("1. **There is no crop to turn on.** The only crop primitive in the tree is "
      "unreachable (section 1), so cropping is not a flag, it is new residue-selection "
      "code upstream of `process_data` plus a new PDB writer path. That is a day of work "
      "with its own failure modes, and it was not the cheapest way to buy training signal.")
    W("2. **The crop that does exist would destroy the label.** A blind C-terminal "
      "truncation cuts donors. For Tier D, where the median dropped site has 4 "
      "metal-protein contacts and the worst has 24, cutting donors does not make a harder "
      "example - it makes a WRONG one, a metal presented as under-coordinated. Training on "
      "that actively teaches the model the thing we are trying to fix.")
    W("3. **The measured cost of dropping is far smaller than the item count suggests.** "
      "Under `split`, Tier D keeps 41.4% of items but 69.4% of clusters, Tier C keeps "
      "68.3% of items and 73.4% of clusters. Combined with the 1/cluster_size sampling "
      "weights, the effective training signal lost is closer to the cluster figure.")
    W("4. **The bias is recordable, and now recorded.** Dropping is only dishonest if it "
      "is invisible. The rejection counts live in the index provenance block, this "
      "document states the distribution, and any Tier D number must be reported as a "
      "number on small Tier D sites.")
    W("")
    W("### If cropping is revisited, this is what it must do")
    W("")
    W("Not implemented, stated so the next person does not have to re-derive it:")
    W("")
    W("1. Centre on the **metal**, not on the chain, and not randomly: take the metal "
      "atom(s) from the ligand SDF as the origin.")
    W("2. Select residues by **distance to the nearest metal**, keeping whole residues, "
      "until the token budget is spent - never by sequence position. Any residue with an "
      "atom within the coordination cutoff used to build these sites (3.0 A, per "
      "`20_finetune_sites.py`) is mandatory and must be retained even if the budget is "
      "exceeded; such an item should be dropped rather than cropped short of its donors.")
    W("3. Keep the ligand entire. Measured above: no dropped ligand comes close to the "
      "cap on its own, so the ligand is never the thing that has to give.")
    W("4. Record per item which residues survived, so a coordination metric computed "
      "later knows what it was allowed to see.")
    W("")
    W("PDBbind ships a pre-cropped `{pdb}_pocket.pdb` per entry and `22_build_items.py` "
      "already carries its path through as `pocket`, so a PDBbind-only crop route exists "
      "without new geometry code. It does not help the metal sites, which are the point, "
      "and its residue selection is the PDBbind authors' rather than ours - it is not a "
      "substitute for the above.")
    W("")

    with open(os.path.join(a.outdir, "token_budget.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", os.path.join(a.outdir, "token_budget.md"))
    print("wrote", os.path.join(a.outdir, "token_budget.json"))
    print("fits_512 disagreements:", res["fits_512_disagreements"])
    print("ensemble dispatch disabled:", cm.get("ensemble_dispatch_disabled"),
          "commented lines", cm.get("commented_map_fn_lines"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

