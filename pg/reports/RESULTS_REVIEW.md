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

## 3. Stage 2 — complete, job 63953938

Full fine-tune (5.74 M trainable), 143 B/C/D validation sites, **11 evaluations at steps
244–2,694**. Ran 12 h 00 m on an A100 at ~64 min per 250 steps and stopped on **TIMEOUT**, not
convergence; `max_steps=10,000` was never reachable. Final checkpoint **step 2,750**. Step
checkpoints and metrics survived the timeout as designed, and the chained analysis ran on
`afterany`. No skipped records.

| metric | start~ | end~ | change | t |
|---|---|---|---|---|
| val/coord_restraint | 1.069 | 0.370 | **−65.4 %** | **−4.9** |
| val/loss | 5.725 | 4.511 | **−21.2 %** | **−4.2** |
| val/coord_fape | 0.617 | 0.574 | **−7.0 %** | **−3.6** |
| val/smoothlddt | 0.724 | 0.686 | −5.1 % | −1.8 |
| val/violation | 16.42 | 14.12 | −14.0 % | −1.3 |
| val/distogram | 1.665 | 1.640 | −1.5 % | −0.5 |
| val/fape | 2.131 | 2.129 | −0.1 % | −0.3 |

**Verdict: everything improves or holds flat; nothing degrades.** Three metrics improve beyond
noise, led by the coordination terms the stage exists to teach. smoothLDDT, violation and
distogram improve without clearing the noise threshold. FAPE is flat.

### A reversal that overturned the interim reading

Through step 1,714 this run looked like a clear trade: coordination improving, global structure
degrading. **That reading was wrong, and it was mine.** The table I published at 7 evaluations
reported smoothLDDT worsening at t = +3.1 and FAPE at t = +2.0. The last four points reversed
both:

| metric | at 7 evaluations | at 11 evaluations |
|---|---|---|
| val/loss | −5.9 %, t = −1.6 | **−21.2 %, t = −4.2** |
| val/coord_fape | −2.1 %, t = −1.1 | **−7.0 %, t = −3.6** |
| val/smoothlddt | **+3.9 % worse, t = +3.1** | **−5.1 % better**, t = −1.8 |
| val/fape | +11.3 % worse, t = +2.0 | −0.1 %, flat |

Raw smoothLDDT tells it plainly: 0.726 → 0.760 by step 1,224 → **0.648** by step 2,449, ending
better than it began. The run passed through a degradation and came out of it.

The lesson is about the method, not the model: a monotone-looking trend over 6–7 noisy
evaluations on 143 validation sites is not a trend. Both of my interim readings of this run
(the coord_fape "improvement" at 6 points, the smoothLDDT "degradation" at 7) were artefacts of
stopping early, and each was reversed by more data from the same run.

### Consequences

- **Checkpoint selection flipped.** The smoothLDDT-constrained rule now admits **11/11**
  evaluations and recommends **step 2,694**. At 7 points it admitted 4 and recommended step 734,
  because only the first three evaluations cleared the threshold. Best raw val/loss is step 2,449
  (4.037); 3-point smoothing picks 2,694.
- **The binder-design collapse is not checkpoint-specific** (job 63974602, resolved 15:30).
  Re-running the same designs with identical seeds on the final step-2,750 checkpoint made it
  **worse**, not better: mean clashes 131 against 73 at step 2,000, against 0 for the baseline.
  The checkpoint with the best validation metrics generates the worst structures. See §5.

### Exposure, corrected

Step 2,750 is **~2.8 epochs**, not the "about 0.4 epochs" an earlier version of the interim
report stated; that figure omitted the ×8 gradient accumulation. 2,750 × 8 ≈ 22,000 samples over
a 7,839-sample plan, and the log's validation spacing agrees (every 0.25 epoch ≈ 245 steps, so
one epoch ≈ 980 steps). Each training site has been seen ~3 times.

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
3. Stage 2 learns metal-coordination geometry (coord_restraint −65 %, t = −4.9) and improves
   total validation loss (−21 %, t = −4.2) over its full 11-point curve.
4. Stage 1 degrades smoothLDDT beyond noise (+2.1 %, t = +10.4) while its other losses fall.
   **Stage 2 does not**: it passes through a degradation and recovers, ending at −5.1 %.
   An interim version of this document claimed the degradation held in both stages; it did
   not, and §3 records how that error arose.
6. Binder generation works end to end, scored by the archive's own
   `evaluate_generated_complex`, with the pairing verified: the baseline reproduces bit-identically
   across separate SLURM jobs.
7. **Stage 2's validation loss and its generation quality move in opposite directions.** Across
   steps 2,000 → 2,750 every validation metric improves while generated structures degrade
   (mean clashes 73 → 131, against 0 for the untuned baseline; mean sampler violation 23.7 →
   31.0). Measured on 2 cofactors × 2 draws at each checkpoint, identical seeds throughout.
   **The practical consequence:** the checkpoint-selection rule recommends step 2,694, which on
   this evidence is close to the worst checkpoint for the design task. Selecting on validation
   loss selects against generation quality here.
5. Three blocking bugs were found and fixed, each verified: NaN gradients that blocked all
   training (quaternion round-trip in smoothlddt), PDB chain-id truncation silently merging
   protein chains (101/6,414 sites, 12 silent merges), and two environment import failures.

Not established:

- Whether any of this helps on organometallic chemistry. **Tier A is unmeasured.** Job 63969021
  is queued for a GPU and evaluates 4 checkpoints over all 111 test sites.
- Why validation loss and generation quality move in opposite directions (see the confirmed
  list above). That is now the central open question, and nothing here explains it.
- Why Stage 2 degraded between roughly steps 1,000 and 2,000 and then recovered. Unexplained.
- Whether Stage 2 would improve with more steps. It stopped at ~2.8 epochs on the wall clock,
  not at convergence, and its best metrics are at the very end of the curve — so it was still
  improving when it was cut off.

Known limits that bound every number above:

- Stage 1 validated on early transition metals only — none of Tier A's dominant metals.
- Stage 2's training pool contains zero organyl M–C bonds, so Tier A transfer is genuinely
  out-of-distribution, by construction.
- Tier A test has ~25 independent clusters. Even a clean result will have wide intervals.
- Tier A val (11 sites, 5 clusters) is too small for model selection, which is why selection
  uses B/C/D validation and Tier A stays untouched.
- About half of Tier A sites have zero metal–protein contacts, so they cannot test
  metal–protein coordination at all. The report stratifies on this.
- Every Stage 2 reading here rests on 11 evaluations of 143 sites. Two interim readings of this
  same curve were reversed by further points from the same run, so treat any trend under ~10
  evaluations as provisional.

---

## 6. Next steps

1. **Read the Tier A evaluation** (63969021, queued for a GPU) against the pre-specified rule in
   §4 — primary metrics first, before the descriptive strata, so the conclusion is not chosen
   after seeing which slice looks best.
2. **Explain the loss/generation divergence** — now the central question. Candidates worth
   separating: the coordination term (weight 1.5, no opposing exclusion term) dominating at
   sampling time in a way the teacher-forced loss never exposes; the sampler's
   `coord_guidance_scale` (0.20) compounding the same pull over 100 steps; or the validation
   losses simply not being sensitive to steric collapse. The third is testable immediately —
   score the *generated* structures with the validation losses and see whether they look fine.
3. **Resume Stage 2.** It stopped on the clock with its best metrics at the end of the curve, so
   more steps are the obvious move. Resume support in `train_stage2.py` is **not yet verified** —
   check it before relying on `last.ckpt`.
4. **Explain the step 1,000–2,000 degradation and recovery.** Unexplained, and it is what made
   two interim readings wrong. Worth understanding before trusting a future short run.
5. Stage 1's smoothLDDT degradation is still unexplained and, unlike Stage 2's, never reversed —
   it ran the full 10,000 steps.

---

## 7. Document history

This file is corrected in place rather than rewritten, because two of its conclusions were
reversed by more data and the reversals are themselves part of the record.

| when | change |
|---|---|
| 2026-11-13 11:30 | first version, written from 7 Stage 2 evaluations |
| 2026-11-13 14:45 | Stage 2 complete at 11 evaluations: the "global structure degrades" verdict is withdrawn (§3), checkpoint selection flipped from step 734 to 2,694, §5 and §6 revised |
| 2026-11-13 15:30 | step-2,750 generation rerun: the binder collapse is **not** checkpoint-specific and worsens at the best-validating checkpoint. Loss/generation divergence added to §5 as a confirmed finding and promoted to the top open question in §6 |

Superseded claims are named where they stood rather than deleted, so a reader who saw the
earlier version can tell what changed.
