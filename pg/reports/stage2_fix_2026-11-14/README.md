# Stage 2 corrected run (`stage2_fix`) — interim results, 2026-11-14

Status: **interim, training still running.** This folder records the state of the corrected
Stage 2 run at 2026-11-14 ~22:10 GMT, together with the Tier A evaluation of its step-2750
checkpoint. Nothing here is a final result.

## What the corrected run changes

Two changes against the original Stage 2 run (`runs/stage2/`), both in `pg/train_stage2.py`:

1. `--violation-weight 0.05 -> 0.5`, just under the measured flip weight `w* ~ 0.52` from
   `reports/diagnosis_2026-11-13/`.
2. `--hint-dropout 0.5` (train mode only; blanks both the `PROT_METAL_HINT` input channel and
   the `coord_restraint` mask).

Everything else is held fixed for comparability. **Two variables move at once**, so attribution
needs a follow-up run; the hint-dropout half rests on a hypothesis that the hint test in
`reports/hint_test_2026-11-13/` weakened. If this run still collapses at generation, keep the
reweighting and drop the dropout.

## Jobs

| job | what | outcome |
|---|---|---|
| 63988961 | CPU smoke of the corrected trainer | COMPLETED, overrides confirmed applied |
| 63990248 | `stage2_fix` training, ga100 12 h | TIMEOUT at step ~2939, last ckpt step 2750 |
| 63990924 | `tierA_eval2`, 5 models incl. the fixed ckpt | COMPLETED, report in `tierA_eval/` |
| 64023016 | resume from `stage2-step=002750.ckpt`, ga100 12 h | RUNNING at step ~5250 at time of writing |
| 64040241 | next resume, `afterany:64023016` | PENDING |

`max_steps` is 10000; each 12 h slot buys roughly 2700 steps, so one further resubmit after
64040241 is expected. Resume takes the highest `stage2-step=*.ckpt`, not `last.ckpt`, which may
be half-written when the time limit kills the job.

## Training metrics

`stage2_fix_metrics/metrics_version_0.csv` is job 63990248 (steps 244–2939);
`metrics_version_1.csv` is the resume 64023016 (steps 2939–5144 so far). Validation is 143 sites.

**The one clear signal: `val/violation` stays low.** It sits at 2.2–3.6 across both segments,
against 12–17 in the original run at comparable steps. That is what the reweighting was meant to
do, and it holds 2500 steps past the point where it was first measured.

Everything else is noise at this sample size: `val/loss` 5.9–12.3 with no trend, `val/smoothlddt`
0.63–0.71, `val/coord_restraint` 0.7–4.6. **Do not read a trend into 6–12 noisy evals** — two
earlier readings of the original run were reversed by more data from that same run
(see `reports/stage2_final_2026-11-13/`).

`val/loss` is **not comparable across runs**: the weights differ, so the summed loss is a
different quantity.

## Tier A zero-shot evaluation (`tierA_eval/`)

Job 63990924, 111 test sites / 25 clusters, cluster-level paired bootstrap against `base`.
Full report in `tierA_eval/report.md`; `per_site.csv` (1.2 MB) was left in `runs/tierA_eval/`.

Test split, `stage2_fix` = the step-2750 checkpoint:

| metric | base | stage2_orig | stage2_fix |
|---|---|---|---|
| violation | 10.222 | 9.608 | **2.817** (Δ −7.405, CI excludes 0) |
| coord_restraint | 1.763 | 0.257 | 0.649 (Δ −1.114, better than base) |
| loss | 6.187 | 3.893 | 4.289 (Δ −1.898) |
| fape | 1.857 | 1.847 | **1.991** (Δ +0.134, worse, CI excludes 0) |
| smoothlddt | 0.596 | 0.652 | 0.651 (Δ +0.055, worse) |

So the reweighting cuts denoising-time steric violation to about a quarter of base's while
keeping a coordination gain, and gives back a little FAPE.

## The caveat that governs all of the above

**These are denoising losses, and for this model val loss and generation quality move in
opposite directions** (`reports/binder_designs_2026-11-13/`, job 63974602: the best-val
checkpoint generated the *worst* structures). A clean Tier A result does **not** establish that
the fix works.

The decisive test is unrun: **generate structures from a fixed checkpoint** with
`pg/generate_structures.py` (~170 s/structure on CPU, no GPU needed) on the same seeds as the
earlier binder designs, and compare clashes / violation / pocket6A against base's 0 clashes.
Until that is done, the honest statement is that the metric the reweighting targeted has moved,
and nothing is known about the structures.
