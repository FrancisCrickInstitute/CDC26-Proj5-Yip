# Binder design on Tier A cofactors — baseline vs Stage 2 (2026-11-13)

First **sampling** result in this project. Everything before it scored denoising losses; this
generates structures and scores them with the archive's own `evaluate_generated_complex`
(shipped unused until now).

Produced by SLURM 63971728 (`pg/generate.sbatch` -> `pg/generate_structures.py`), CPU, ~50 min.
Smoke test first: 63971628, 1 structure, passed.
Interactive 3D viewer: https://claude.ai/artifact/3cXyhr3UUYAuep2GZdWYHJ

> **RESOLVED, 15:30 — the collapse is not checkpoint-specific.** These designs use Stage 2 step
> **2,000**, and when the completed validation curve showed that step sat inside a temporarily
> degraded stretch, the obvious hypothesis was that the collapse belonged to that checkpoint.
> **It does not.** Job 63974602 re-ran the same designs with identical seeds on the final
> step-2,750 checkpoint — the one with the *best* validation metrics — and the collapse is
> **worse**: mean clashes 131 against 73 at step 2,000, against 0 for the baseline. See
> `s2750/` and the comparison below.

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

### Denoising loss and generation quality have come apart

This is the main result, and it took two checkpoints to see.

| checkpoint | val/loss trend | mean clashes | mean violation | mean pocket 6Å |
|---|---|---|---|---|
| baseline (untuned) | — | **0** | 3.1 | 9 |
| stage 2, step 2,000 | mid-run, degraded stretch | 73 | 23.7 | 75 |
| stage 2, step 2,750 | **best on every val metric** | **131** | **31.0** | **84** |

Over its full 11-point curve Stage 2 improves on every validation metric: total loss −21.2 %
(t = −4.2), coord_restraint −65.4 % (t = −4.9), smoothLDDT recovering to 5.1 % better than it
started. Across that same training span the structures it generates get steadily worse. The two
measurements disagree about the same model.

**Consequence for model selection.** `select_stage1_ckpt.py`'s rule — minimise smoothed val/loss
subject to smoothLDDT not degrading — recommends **step 2,694** on the full curve. On this
evidence that is close to the worst available checkpoint for the design task. Selecting on
validation loss here selects against generation quality.

**Consequence for the Tier A evaluation** (job 63969021): it scores denoising losses over 111
test sites. This result says those losses may not predict what the model produces, so a clean
Tier A denoising number would not by itself establish that the fine-tune works.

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

## Step 2,750 rerun (job 63974602)

Same two cofactors, same two draws, identical seeds, final checkpoint. Structures in `s2750/`.

| model | cofactor | draw | pocket 6Å | clashes | violation | donors 2.65Å | sampler s |
|---|---|---|---|---|---|---|---|
| baseline | RU7 | s0 | 9 | 0 | 2.9 | 0 | 138 |
| baseline | RU7 | s1 | 12 | 0 | 3.1 | 0 | 141 |
| baseline | PHG | s0 | 6 | 0 | 3.3 | 0 | 127 |
| baseline | PHG | s1 | 10 | 0 | 3.0 | 0 | 125 |
| step 2,750 | RU7 | s0 | 100 | **278** | 54.0 | — | 383 |
| step 2,750 | RU7 | s1 | 77 | 118 | 18.9 | — | 259 |
| step 2,750 | PHG | s0 | 65 | 58 | 18.3 | — | 319 |
| step 2,750 | PHG | s1 | 93 | 70 | 32.7 | — | 321 |

**Determinism verified.** The baseline was re-run deliberately as a control and reproduced job
63971728 bit for bit — identical pocket counts, zero clashes, and RMSDs matching to every
decimal place. Same weights plus same seed gives the same structure across separate SLURM jobs,
so the baseline-vs-fine-tune comparison is genuinely paired rather than two independent draws.

Still 2 cofactors and 2 draws with no statistics — but now replicated across two checkpoints,
with a monotone trend between them and a reproducible baseline.
