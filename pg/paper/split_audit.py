#!/usr/bin/env python3
"""Audit the Stage 2 indices against the shared split manifest.

The paper claims 6,271 training and 143 validation sites in 641 and 35 sequence clusters
with no overlap. The shared manifest carries TWO split columns that are not interchangeable:

  split                 - also holds out everything sharing an MMseqs2 cluster with a Tier A
                          site, as 'excluded_similar_to_A'
  split_no_exclusion    - keeps those in train, letting the model see Tier A homologues

Training under the wrong one is a one-way door: the contamination is already in the weights.
This reports which column our indices are consistent with, and whether any test / val /
excluded_similar_to_A item entered training. Read-only.
"""
import csv, json, pathlib, collections, sys

PG = pathlib.Path("/nemo/project/proj-datachallenge/2026/proj5-yip/pg")
MANIFEST = pathlib.Path("/nemo/project/proj-datachallenge/2026/proj5-yip/data/processed"
                        "/finetune/manifest.csv")

man = {}
with open(MANIFEST, newline="") as fh:
    for row in csv.DictReader(fh):
        man[row["site_id"]] = row
print("manifest rows: %d" % len(man))
print("example site_id: %s" % next(iter(man)))

INDICES = [("stage2 train", PG / "organometallic/stage2/stage2_train.json"),
           ("stage2 val",   PG / "organometallic/stage2/stage2_val.json"),
           ("tierA test",   PG / "organometallic/tierA/tierA_test.json"),
           ("tierA val",    PG / "organometallic/tierA/tierA_val.json")]

loaded = {}
for label, path in INDICES:
    if not path.exists():
        print("\n%-14s MISSING %s" % (label, path))
        continue
    items = json.load(open(path))
    names = [it["name"] if isinstance(it, dict) else it for it in items]
    loaded[label] = names
    matched = [n for n in names if n in man]
    print("\n=== %s: %d items, %d matched in manifest (%.1f%%)"
          % (label, len(names), len(matched), 100.0 * len(matched) / max(len(names), 1)))
    if not matched:
        print("   NO MATCHES -- name scheme differs; first few: %s" % names[:3])
        continue
    for col in ("split", "split_no_exclusion"):
        c = collections.Counter(man[n][col] for n in matched)
        print("   %-20s %s" % (col, dict(c)))
    tiers = collections.Counter(man[n]["tier"] for n in matched)
    print("   %-20s %s" % ("tier", dict(tiers)))
    clusters = {man[n]["cluster"] for n in matched}
    print("   %-20s %d distinct" % ("manifest cluster", len(clusters)))

# the decisive checks
tr = [n for n in loaded.get("stage2 train", []) if n in man]
va = [n for n in loaded.get("stage2 val", []) if n in man]
if tr:
    print("\n================ LEAKAGE CHECKS (manifest 'split' column) ================")
    bad = collections.Counter(man[n]["split"] for n in tr
                              if man[n]["split"] not in ("train",))
    print("non-train items inside our TRAIN index: %s" % (dict(bad) or "NONE"))
    ctr = {man[n]["cluster"] for n in tr}
    cva = {man[n]["cluster"] for n in va}
    print("train clusters %d / val clusters %d / SHARED %d"
          % (len(ctr), len(cva), len(ctr & cva)))
    if ctr & cva:
        print("  shared examples: %s" % sorted(ctr & cva)[:10])
    # Tier A homologue exposure is the one-way door
    excl = [n for n in tr if man[n]["split"] == "excluded_similar_to_A"]
    print("train items sharing an MMseqs2 cluster with a Tier A site: %d" % len(excl))
    if excl:
        print("  -> our Stage 2 training set is consistent with 'split_no_exclusion',")
        print("     i.e. the model saw Tier A homologues. Tier A zero-shot numbers are")
        print("     NOT clean zero-shot. Examples: %s" % excl[:6])
    else:
        print("  -> consistent with the stricter 'split' column: no Tier A homologues.")
