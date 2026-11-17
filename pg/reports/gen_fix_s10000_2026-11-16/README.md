# Does training past step 5000 help? No.

**Date:** 2026-11-16
**Job:** 64079527 (`pg_gen_fix_s10000`, ncpu, COMPLETED in 44 m 20 s)
**Outputs:** `pg/runs/gen_fix_s10000/{tierA,indist}/`

## The question

The fix arm (violation weight 0.5 + hint dropout 0.5) reached `max_steps=10000` on 2026-11-15
(job 64041643, four 12-hour slots from 63990248). Everything known about the corrected recipe was
measured at step 5000. Validation cannot answer whether more training helped: on this model
validation and generation have moved in opposite directions before — job 63974602 found that the
checkpoint with the best validation metrics produced the worst structures. So the final checkpoint
was sampled on the same four sites with the same seeds.

## Result

`cl` = severe intermolecular clashes, `viol` = sampler violation, `pock` = pocket residues within
6 Å, `don` = protein donors within 2.65 Å of the metal.

| Site | draw | fix @5000 | **fix @10000** |
|---|---|---|---|
| 1t3p_RU7 | s0 | 3 cl, viol 1.24, pock 27, don 0 | 3 cl, viol 1.24, pock 25, don 0 |
| 1t3p_RU7 | s1 | 4 cl, viol 1.20, pock 21, don 1 | 5 cl, viol 1.31, pock 19, don 1 |
| 1czs_PHG | s0 | 1 cl, viol 1.45, pock 23, don 0 | **0** cl, viol 1.53, pock 24, don 1 |
| 1czs_PHG | s1 | 0 cl, viol 1.20, pock 24, don 0 | 0 cl, viol 1.20, pock 25, don 1 |
| 1rfs_FES | s0 | 1 cl, viol 1.16, pock 23, don 0 | 3 cl, viol 1.40, pock 30, don 1 |
| 4h8p_HEM | s0 | 12 cl, viol 1.61, pock 45, don 0 | **32** cl, viol 1.93, pock 46, don 1 |

### 1. More training does not help, and on heme it costs

Three sites are a wash — ruthenium is unchanged, phenylmercury improves by one clash, the
iron–sulfur cluster worsens by two. Heme nearly triples, 12 to 32. Since heme has been the hardest
site at every stage of this work, that is the reading: **step 5000 is the better checkpoint of the
two, and nothing suggests the extra 5000 steps bought anything.**

### 2. Validation gave no warning, again

Validation violation at step 9799 is 2.99, against roughly 2.8 around step 5000; summed validation
loss is 8.66 against 7.09. Both are inside the run's own scatter (violation 2.25–3.77 and loss
5.9–12.3 across 43 evaluations). Nothing in the curves marks the checkpoint that triples heme's
clashes. This is the third time on this model that validation has failed to track generation
quality, after jobs 63974602 and the stage-2 selection rule.

### 3. One real movement toward the objective

At step 10 000, five of six structures place a single protein donor within 2.65 Å of the metal,
against one of six at step 5000. That is a genuine shift in the direction the fine-tune was for, and
it arrives without the collapse — pockets stay at 19–46 residues. But one contact is not a
coordination shell: the collapsed original reached 3–10 donors by crushing the chain onto the metal,
and the base model reaches one unaided on the iron–sulfur site. Treat it as a hint, not a result.

## Caveats

- **n = 1–2 draws per site.** Heme, the site carrying the conclusion, is a single draw. A 12 → 32
  move is large against the step-5000 spread seen so far, but it is one sample.
- **Sampling was 2–5× slower than the step-5000 run** (219–1160 s against 102–223 s). This is *not*
  the sampler's retry loop, which fires at violation > 20: violation here is 1.2–1.9 throughout. It
  looks like a slower or busier node, which means sampling time cannot be used as corroborating
  evidence in this comparison the way it was for the earlier ones.
- **Only `stage2_fix` was trained out.** The attribution arm stopped at step 5500, so the
  reweighting-only recipe has no step-10 000 counterpart.

## Files

- `README.md` — this file
- `gen_fix_s10000.sbatch` — the generation job (fails loudly if step 10 000 is absent)
- `metrics_tierA.json`, `metrics_indist.json` — full per-structure metrics
- `pdb/` — the six generated structures
- `render_gifs5.py`, `render_gifs5.sbatch`, `gif/` — the 4 sites × 5 models turntables for the
  review page (job 64084272, 25 s). All five models of a site render in ONE pass: the camera box is
  shared per site, so re-rendering a subset silently rescales a column.

## The review page

<https://claude.ai/artifact/7SscuWdYAVixuEvmzH8Rf6> — updated to five columns (base, original
fine-tune, reweighting-only, corrected at 5000, corrected at 10 000), with the validation curves for
both corrected arms.
