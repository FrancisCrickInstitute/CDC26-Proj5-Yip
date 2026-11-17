# The reweighted Stage 2 checkpoint no longer collapses the chain — 2026-11-14

Job **64040490**, COMPLETED in 15 m 41 s. Checkpoint
`runs/stage2_fix/stage2-step=005000.ckpt`, mid-way through the corrected run.
Outputs: `runs/gen_fix_s5000/{tierA,indist}/`, copied here.

**This is the test the loss curves could not stand in for.** For this model val loss and
generation quality move in opposite directions (`reports/binder_designs_2026-11-13/`,
job 63974602: the best-val checkpoint produced the worst structures), so neither the
training curve nor the Tier A denoising eval could say whether the fix worked.

## Result

Same sites, same seeds, same sampler as the controls. `base` and `stage2_orig` are read
from `runs/generate_s2750/` and `runs/gen_indist/`; base was not re-run because seeding is
per (ligand, draw) and base reproduced bit-for-bit across two SLURM jobs.

Sample 0 of each site. Clashes = severe intermolecular contacts; violation = sampler violation.

| site | split | base | stage2_orig @2750 | **stage2_fix @5000** |
|---|---|---|---|---|
| 1t3p_RU7 (Ru) | Tier A | 0 / 2.94 | 278 / 54.04 | **3 / 1.24** |
| 1czs_PHG (Hg) | Tier A | 0 / 3.34 | 58 / 18.29 | **1 / 1.45** |
| 1rfs_FES (Fe–S) | stage2 val | 3 / 3.74 | 71 / 51.42 | **1 / 1.16** |
| 4h8p_HEM (heme) | stage2 val | 0 / 2.82 | 695 / 55.03 | **12 / 1.61** |

Second draws, Tier A: `1t3p_RU7` s1 = 4 clashes / 1.20, `1czs_PHG` s1 = 0 clashes / 1.20.

Two further observations, both from the same run:

1. **Violation is below base**, at 1.16–1.61 against 2.82–3.74. The reweighting did not
   merely restore base behaviour on this term.
2. **The sampler's retry loop stopped firing.** Sampling took 102–223 s against the
   collapsed model's 319–795 s and base's 114–246 s. `fm.sample` retries up to 3 times when
   violation exceeds 20 and then emits anyway, so the collapsed run's inflated times were
   exhausted retries. Short times are independent evidence that violation stayed low
   *throughout* sampling, not just in the emitted frame.

Heme is the case that matters most: it was the extreme failure at 695 clashes and the one
site where supplying coordination hints at generation changed nothing (`reports/hint_test_2026-11-13/`).
It is still the worst of the four at 12 clashes, but it is no longer a collapse.

## What this does not establish

**The fine-tune's actual objective is not demonstrated.** Stage 2 exists to put protein
donors within 2.65 Å of the metal. The corrected checkpoint places **zero** on all four
sites — the same as base, while the collapsed checkpoint reached 10 on phenylmercury and 9
on the Fe–S cluster. Pocket sizes are 21–45 residues against base's 5–11 and the collapsed
model's 65–100, so it is building more structure around the cofactor than base does; nothing
here shows that structure is a coordination shell.

So the honest reading is: the degenerate solution to `coord_weight=1.5` is gone, and what
remains has not been shown to be better than base at the task.

**Two variables still move together.** This run changed violation weight 0.05 → 0.5 *and*
added hint dropout 0.5. The hint test weakened the rationale for dropout, and this result
cannot separate them.

**Scope.** Four sites, six structures, one checkpoint, taken mid-run. Training continues to
step 10 000 (jobs 64023016, 64040241).

## Next

1. **Attribution run**: retrain Stage 2 with the violation reweighting only, no hint dropout.
   If generation holds up, dropout was not doing the work.
2. **Coordination**: decide whether zero donors at 2.65 Å is acceptable. If the aim is real
   inner-shell contact, the objective needs a term that rewards it without rewarding collapse —
   the current `coord_restraint` has no exclusion term, which is what produced the collapse.
3. Re-run Tier A denoising eval on a late corrected checkpoint; the table in
   `reports/stage2_fix_2026-11-14/` scores step 2750.
4. Generate from the final checkpoint when training ends, on these same seeds.

## Files

- `gen_fix_s5000.sbatch` — the job, as run (live copy at `runs/gen_fix_s5000/`)
- `metrics_tierA.json`, `metrics_indist.json` — full scoring output
- `pdb/` — the six structures

A viewer with base, collapsed and corrected side by side, plus the corrected run's validation
curves: https://claude.ai/artifact/7SscuWdYAVixuEvmzH8Rf6
