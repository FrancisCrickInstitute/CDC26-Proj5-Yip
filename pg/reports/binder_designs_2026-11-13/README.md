# Binder design on Tier A cofactors — baseline vs Stage 2 (2026-11-13)

First **sampling** result in this project. Everything before it scored denoising losses; this
generates structures and scores them with the archive's own `evaluate_generated_complex`
(shipped unused until now).

Produced by SLURM 63971728 (`pg/generate.sbatch` -> `pg/generate_structures.py`), CPU, ~50 min.
Smoke test first: 63971628, 1 structure, passed.
Interactive 3D viewer: https://claude.ai/artifact/3cXyhr3UUYAuep2GZdWYHJ

> **Read this before the numbers below.** These designs use Stage 2 checkpoint **step 2,000**,
> which — as the completed 11-point validation curve later showed — sits inside a stretch where
> the run had temporarily degraded. smoothLDDT peaked at 0.760 around step 1,224 and then
> recovered to 0.648 by step 2,449; selection on the full curve recommends step 2,694, not the
> step 734 believed at the time. So the collapse documented here may belong to this checkpoint
> rather than to the fine-tune as such. Job **63974602** re-runs these exact designs, same seeds,
> on the final step-2,750 checkpoint to settle it. Until that lands, treat what follows as a
> property of step 2,000, not a verdict on Stage 2.

## Task

Cofactor-templated binder design, which is what this pipeline is for: hold an organometallic
ligand fixed, generate a 100-residue protein around it from noise over the shipped 100-step
schedule (`FlowMatching.sample`). Two Tier A cofactors, two draws each, two checkpoints.

Paired: the RNG is reseeded per (ligand, draw) immediately before sampling and both checkpoints
are handed the identical batch, so the two models start from the same noise and differences are
attributable to weights rather than to the draw.

| | |
|---|---|
| baseline | `AtomFlow/checkpoint/atomflow.pt` — untuned, organometallic columns zero |
| stage2 | `runs/stage2/stage2-step=002000.ckpt` — ~2.8 epochs into Stage 2 |
| cofactors | `1t3p_RU7` (Ru, transition-metal organometallic), `1czs_PHG` (Hg, organo-main-group) |

## Result

| model | cofactor | draw | pocket 6Å | clashes | violation | donors 2.65Å | CB 4.5Å | sampler s |
|---|---|---|---|---|---|---|---|---|
| baseline | RU7 | s0 | 9 | 0 | 2.9 | 0 | 0 | 171 |
| baseline | RU7 | s1 | 12 | 0 | 3.1 | 0 | 1 | 170 |
| baseline | PHG | s0 | 6 | 0 | 3.3 | 0 | 0 | 149 |
| baseline | PHG | s1 | 10 | 0 | 3.0 | 0 | 0 | 152 |
| stage2 | RU7 | s0 | 56 | 53 | 12.8 | 2 | 29 | 172 |
| stage2 | RU7 | s1 | 92 | 135 | 29.1 | 4 | 65 | 513 |
| stage2 | PHG | s0 | 100 | 85 | 45.1 | 9 | 63 | 417 |
| stage2 | PHG | s1 | 50 | 20 | 7.9 | 7 | 18 | 419 |

`pocket 6Å` = residues within 6 Å of the ligand, out of 100 designed.
`clashes` = protein atoms within 2.05 Å of a ligand atom (1.75 Å of the metal).
`violation` = the sampler's own geometry check; above 20 triggers a retry.

**The separation is complete.** Every baseline design: 0 clashes, violation ~3. Every Stage 2
design: 20–135 clashes, violation 7.9–45.1. No overlap on either measure.

**The sampler tried to reject the Stage 2 structures and could not.** `fm.sample` retries up to
three times whenever violation exceeds 20, then emits whatever it has. The 513 s and 417 s
runtimes against a ~170 s baseline are that loop exhausting its attempts. Those structures were
emitted *despite* failing the model's own gate; the baseline passed first time, every time.

## Reading

The fine-tune **did** learn its training objective. It places protein donor atoms within 2.65 Å
of the metal where the baseline places none — the same thing the 42 % `coord_restraint`
improvement measures on B/C/D validation. But it reaches that by collapsing the chain onto the
metal instead of building a pocket around it: `pocket 6Å = 100` means the entire designed chain
sits within 6 Å of the ligand. Nine donors at 2.65 Å of one mercury is not a coordination shell;
Hg takes 2–4.

That is a degenerate solution to a weighted objective. `coord_weight = 1.5` in
`build_base_config`, with no exclusion term opposing it, so pulling protein toward the metal
lowers the loss past the point where sterics survive. Concrete thing to test, rather than
grounds for abandoning the fine-tune.

When these designs were made, the validation curve (7 points, to step 1,714) showed smoothLDDT
and FAPE degrading beyond noise, and the collapse looked like the generation-side view of that
same effect. **That interpretation did not survive the full curve.** Over 11 points neither
metric degrades — smoothLDDT ends 5.1 % better than it started. What remains true is that at
step 2,000 the sampler produced collapsed structures; what is no longer established is that this
reflects a trend in the run.

## Two numbers that look better than they are

- **`organometallic_core_rmsd_A` is near zero for every design, baseline included.** The sampler
  Kabsch-projects the rigid core onto the reference conformer at each of the 100 steps
  (`preserve_core=True`). It is imposed by construction, not learned.
- **For `1czs_PHG`, ligand RMSD equals core RMSD exactly.** Phenylmercury is small enough to be
  entirely one rigid core, so its ligand RMSD carries no information about the model at all.

## What this does not establish

Two cofactors, two draws, one checkpoint, no statistics — a strong qualitative signal, not a
measured effect size. It also does not separate "the fine-tune is harmful" from "this checkpoint
is unbalanced": step 2,000 is well past step 734, which the selection rule recommends, and that
checkpoint has not been sampled. The paired denoising evaluation over all 111 Tier A test sites
(job 63969021) addresses the second question.

Nothing here is a Tier A transfer result. These are 8 designs, not an evaluation.

## Files

- `metrics.json` — full `evaluate_generated_complex` output per design, including the metal reports
- `pdb/*.pdb` — the 8 generated complexes (chain A designed protein, chain B cofactor)

The 100-frame denoising trajectories (`--keep-traj`) stay in `pg/runs/generate/pdb/` and are not
committed.

## Reproduce

```bash
sbatch pg/generate_smoke.sbatch     # 1 structure, validates the path
sbatch pg/generate.sbatch           # the 8 designs above
```

## Viewer

`viewer/` holds the interactive 3D page published at the artifact link above:

| file | what |
|---|---|
| `page_template.html` | all markup, CSS and JS; edit the page here |
| `build_page.py` | embeds `../metrics.json` + `../pdb/*.pdb` into the template |
| `binders.html` | the generated page, 349 KB (template + the 8 structures inline) |

```bash
cd viewer && python3 build_page.py     # regenerates binders.html, byte-identical
```

It loads 3Dmol.js from cdnjs and recomputes the clash spheres in the browser with the
evaluator's own cutoffs (2.05 Å to a ligand atom, 1.75 Å to the metal), so what is drawn agrees
with the `severe_intermolecular_clashes` column rather than restating it.

Note for anyone editing it: 3Dmol normalises the PDB element field to `Ru`/`Hg` capitalisation,
so its selectors need that casing — an uppercase `RU` selector silently matches nothing and the
metal sphere just does not appear.
