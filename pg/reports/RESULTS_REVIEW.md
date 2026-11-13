# Results review — organometallic AtomFlow, 2026-11-13 11:30 GMT

Status of every result produced so far, what each one supports, and what is still unmeasured.
Written while Stage 2 is still running, so the Stage 2 section is interim.

Companion documents: `pg/ORGANOMETALLIC_PIPELINE.md` (design and reproduction),
`pg/DATA_INVENTORY.md` (data), `pg/reports/interim_2026-11-13/` (curves and raw metrics).

---

## 1. What was being tested

Can AtomFlow, pre-trained on organic protein–ligand complexes, be adapted to organometallic
chemistry without damaging what it already knows?

The design splits that into two stages, because the data does not exist to do it in one:

- **Stage 1** — tmQM ligand-only warm-up. Trains **only the new organometallic input columns**,
  every pre-existing weight frozen. Question: can the new inputs learn anything at all?
- **Stage 2** — full fine-tune on tiers B/C/D (protein + metal-ligand complexes) with a 20 %
  tmQM co-mix. Question: does coordination chemistry transfer into the full model?
- **Tier A** — organometallic sites, held out entirely. Never trained on, never selected on.
  Reported as zero-shot transfer.

The reason Tier A is held out rather than trained on is measured, not stylistic: tiers B, C and D
contain **zero organyl metal–carbon bonds** between them. Tier A has 944. The fine-tune is
therefore *metal-generic* — it teaches coordination geometry, not the eta^n / M-aryl chemistry Tier A
is actually made of. There is no organometallic protein–ligand training data in this package
outside Tier A itself.

---

## 2. Stage 1 — complete, job 63913767

10,000 optimizer steps, 8 h 49 m, finished 02:17. 40 validation evaluations.

**The freeze held.** 10,752 effective trainable parameters (0.187 % of the model); the run's own
check confirms every protein-learned weight is bit-identical afterwards. An earlier exploratory
run showed the new columns growing monotonically (0 → 1.526) while old-column drift stayed at
exactly 0.00e+00. So gradients reached the intended parameters and nothing else moved.

| metric | start~ | end~ | change | t |
|---|---|---|---|---|
| val/loss | 2.340 | 2.229 | −4.7 % | **−11.2** |
| val/distogram | 3.610 | 3.336 | −7.6 % | **−11.9** |
| val/fape | 0.563 | 0.532 | −5.6 % | **−10.2** |
| val/coord_fape | 0.759 | 0.752 | −0.9 % | −6.9 |
| val/smoothlddt | 0.628 | 0.641 | **+2.1 % (worse)** | **+10.4** |

(start~/end~ = mean of first/last 3 evaluations; all are losses, lower is better; |t| > ~2.5 is
beyond evaluation noise.)

**Verdict: the mechanism works, the gain is small, and one metric moves the wrong way.**
Total loss improves with high confidence, driven by distogram and FAPE. But smoothLDDT degrades
with equally high confidence. Both effects are real; they are not the same size as each other in
importance, and nothing here says which matters more for the end goal.

Because of the smoothLDDT constraint, checkpoint selection admitted only 13 of 40 evaluations and
picked **step 3,750**, paying +0.042 val/loss versus the unconstrained best at step 8,499. Stage 2
started from step 3,750.

**Caveat that limits the whole Stage 1 result:** the validation subset is the first 200 records of
`tmqm_val.json`, which inherits the parquet's metal ordering — groups 3–7 only, **no Ni, Pd, Ru,
Pt or Fe**. Stage 1 was therefore validated on the simplest chemistry present, and on none of the
metals that dominate Tier A.

---

## 3. Stage 2 — interim, job 63953938 still running

Full fine-tune (5.74 M trainable), 143 B/C/D validation sites, 7 evaluations at steps 244–1,714.
Running since 02:38 on an A100 at ~64 min per 250 steps, ~5× slower than Stage 1. It will hit its
12 h limit at **~14:38 near step 2,750**; `max_steps=10,000` is unreachable. Step checkpoints and
metrics survive the timeout.

| metric | start~ | end~ | change | t |
|---|---|---|---|---|
| val/coord_restraint | 1.069 | 0.618 | **−42.2 %** | **−3.0** |
| val/loss | 5.725 | 5.389 | −5.9 % | −1.6 |
| val/coord_fape | 0.617 | 0.604 | −2.1 % | −1.1 |
| val/distogram | 1.665 | 1.765 | +6.0 % | +1.5 |
| val/fape | 2.131 | 2.371 | +11.3 % (worse) | +2.0 |
| val/smoothlddt | 0.724 | 0.752 | **+3.9 % (worse)** | **+3.1** |
| val/violation | 16.42 | 17.68 | +7.7 % | −0.1 |

**Verdict: coordination geometry is being learned; global structure quality is degrading.**
That is the honest reading of the two significant columns. coord_restraint — the term Stage 2
exists to teach — drops 42 %. smoothLDDT worsens beyond noise, and FAPE is nearly there.
Total val loss drifts down but stays inside noise.

Two corrections to earlier readings of this same run, both mine:

- At 6 evaluations I reported coord_fape as improving (t = −2.7). Step 1,714 went back up and the
  trend is now t = −1.1. **That signal was noise.** Only coord_restraint survives.
- I earlier wrote that step ~2,750 is "about 0.4 epochs". Wrong — it omitted the ×8 gradient
  accumulation. 2,750 × 8 ≈ 22,000 samples over a 7,839-sample plan is **~2.8 epochs**, confirmed
  by the log's validation spacing (every 0.25 epoch ≈ 245 steps, so one epoch ≈ 980 steps).
  **This matters for interpretation:** each training site has been seen ~3 times, so the
  flat-to-worsening global metrics cannot be dismissed as insufficient exposure.

Checkpoint selection recommends **step 734** (4 of 7 admissible). Only the first three evaluations
sit under the smoothLDDT threshold, so later checkpoints will keep being excluded unless that
trend reverses — which is itself a finding about the run, not just about the rule.

---

## 4. Tier A zero-shot evaluation — built and smoke-tested, NOT run

**No Tier A results exist yet.** Job 63969021 is queued behind Stage 2 and starts when it ends.

What is ready:

- **Dataset** (job 63969019, 20 s): 111 test sites in 25 clusters, 11 val sites in 5 clusters,
  **0 failures**. Test subtypes: 99 transition-metal organometallic, 7 cobalamin, 5 organo-main-group
  (Hg/Sn/Pb). Built with the identical filters and `cif_gz_to_pdb` conversion Stage 2 used, so a
  Tier A record is preprocessed exactly like the records the models were fine-tuned on — any
  difference in handling would otherwise masquerade as a transfer effect.
- **Evaluation** (`eval_tierA.py`): paired denoising losses. Fixed noise grid (t = 0.1…0.9), 2 fixed
  draws each, RNG reseeded per (site, t, draw) so **every checkpoint denoises identical inputs**;
  self-conditioning off for all models; all 111 sites, not the 25 % subsample in-training
  validation used. Four models: untuned baseline, Stage 1 selected, Stage 2 step 750, Stage 2 final.
- **Statistics** (`eval_tierA_report.py`): Tier A test has only ~25 independent clusters, and sites
  within a cluster are near-duplicates, so every comparison is at **cluster level** with a paired
  bootstrap CI. Site-level errors would badly overstate certainty.
- **Pre-specified primary result, fixed before any Tier A number existed:** split = test, metrics
  `loss` and `coord_restraint`, "better than baseline" only if the 95 % CI of the paired difference
  lies entirely below zero. Everything else in the report is descriptive.
- **Smoke test** (job 63969020): 6 sites × 3 checkpoint formats, **0 failures**, all values finite,
  each of the three file formats loaded correctly.

**One hint, which is not a result:** in the 6-site smoke test, Stage 2 step 750 showed clearly
worse smoothLDDT on Tier A than the untuned baseline (~0.70–0.82 vs ~0.49–0.71). That is
consistent with the B/C/D validation trend, but 6 sites with no statistics is not evidence. It is
flagged here only because it points at where to look first when the real numbers land.

**What this evaluation does not do:** it scores denoising, not generation. It cannot say whether
sampled complexes have correct ligand RMSD or coordination polyhedra. That requires a separate
sampling-based evaluation that has not been built.

---

## 5. What is actually established

Confirmed:

1. The Stage 1 freeze mechanism works exactly as designed, verified directly rather than inferred.
2. Stage 1 produces a small but statistically clear improvement in total validation loss on tmQM.
3. Stage 2 learns metal-coordination geometry (coord_restraint −42 %).
4. In **both** stages, smoothLDDT degrades beyond noise while other losses fall.
5. Three blocking bugs were found and fixed, each verified: NaN gradients that blocked all
   training (quaternion round-trip in smoothlddt), PDB chain-id truncation silently merging
   protein chains (101/6,414 sites, 12 silent merges), and two environment import failures.

Not established:

- Whether any of this helps on organometallic chemistry. **Tier A is unmeasured.**
- Whether the smoothLDDT degradation is a real loss of structural quality or an artefact of
  trading against the coordination terms. The two move in opposite directions in both stages,
  which is suggestive but not diagnostic.
- Whether Stage 2 would improve with more steps. It will stop at ~2.8 epochs, not from
  convergence but from the wall clock.
- Anything about generated structures, as opposed to denoising losses.

Known limits that bound every number above:

- Stage 1 validated on early transition metals only — none of Tier A's dominant metals.
- Stage 2's training pool contains zero organyl M–C bonds, so Tier A transfer is genuinely
  out-of-distribution, by construction.
- Tier A test has ~25 independent clusters. Even a clean result will have wide intervals.
- Tier A val (11 sites, 5 clusters) is too small for model selection, which is why selection
  uses B/C/D validation and Tier A stays untouched.
- About half of Tier A sites have zero metal–protein contacts, so they cannot test
  metal–protein coordination at all. The report stratifies on this.

---

## 6. Next steps

1. Stage 2 times out ~14:38; analysis job 63953949 then runs automatically, and the Tier A
   evaluation 63969021 follows.
2. Read the Tier A report against the pre-specified rule in §4 — primary metrics first, before
   the descriptive strata, to avoid picking a favourable slice after the fact.
3. Decide whether to resume Stage 2 from `last.ckpt` for more steps. Resume support in
   `train_stage2.py` is **not yet verified**.
4. Investigate the smoothLDDT degradation common to both stages — the clearest open question,
   and the one most likely to change how the fine-tune is configured.
5. If Tier A transfer is to be claimed either way, a sampling-based evaluation (ligand RMSD,
   coordination polyhedron deviation) is needed; the archive ships
   `atomflow/eval/organometallic_metrics.py` for exactly that, currently unused.
