# Why the Stage 2 fine-tune collapses when it generates (2026-11-13, 20:10 GMT)

Stage 2 improves every validation metric and generates unusable structures. Five experiments run
today locate the cause. They do not fully explain it, and §6 says what is still missing.

Jobs: 63976115 (t-sweep), 63985646 (in-distribution), 63985647 (guidance off), 63985648
(Stage 1), 63986951 (trajectory onset). All CPU.

---

## 1. The contradiction

| | over Stage 2's 11-point validation curve | generated binders |
|---|---|---|
| val/loss | **−21.2 %** (t = −4.2) | — |
| coord_restraint | **−65.4 %** (t = −4.9) | — |
| smoothlddt | −5.1 % | — |
| mean clashing atoms | — | 0 (base) → 73 (step 2,000) → **131** (step 2,750) |

Every validation signal says the fine-tune improved. Every generated structure says it got worse,
monotonically, as training continued.

---

## 2. The loss weighting cannot express the failure

`violation` is the only loss term computed from coordinates alone, so it is the only one that can
detect steric collapse. On B/C/D validation it **inverts with noise level** (24 sites, paired on
identical noise):

| t | base | step 2,750 | Δ |
|---|---|---|---|
| 0.1 | 2.70 | **1.84** | −0.85 |
| 0.3 | 8.81 | **4.77** | −4.04 |
| 0.5 | 12.35 | **10.88** | −1.46 |
| 0.7 | 15.38 | 24.03 | **+8.65** |
| 0.85 | 17.15 | 40.41 | **+23.26** |
| 0.95 | 23.37 | 46.98 | **+23.61** |
| 0.99 | 16.51 | **50.34** | **+33.83** |

Better than baseline up to t = 0.5, three times worse by t = 0.99. **Sampling starts at t = 1**,
so generation begins inside the region where the fine-tune is worst.

Validation cannot see it, for an arithmetic reason. The summed loss is
(`flow.py:567-574`):

```
total = 1.0·(fape + 0.5·coord_fape) + 0.3·distogram + 0.5·smoothlddt
        + 0.05·violation + 1.5·coord_restraint
```

Decomposing the measured loss delta per weighted term reproduces it exactly (to 3 dp at every t):

| t | coord_restraint | violation | all other terms | = Δloss |
|---|---|---|---|---|
| 0.5 | **−15.73** | −0.07 | < 0.07 | −15.88 |
| 0.99 | **−18.13** | **+1.76** | < 0.15 | −16.60 |

`coord_restraint` carries weight **1.5**; `violation` carries **0.05** — thirty times less. A
twentyfold coordination gain outweighs a threefold steric degradation by about 10:1. The 21 %
loss improvement *is* the same optimisation that destroyed the sterics, and the objective has no
way to report that.

**Flip weight.** Δloss is linear in the violation weight, so the weight at which the verdict
reverses can be solved exactly: w\* = −Δ(other terms) / Δviolation ≈ **0.52 at t = 0.99**, about
**10× the shipped 0.05**. Below that, the summed loss prefers the collapsed model.

---

## 3. It is not an extrapolation failure (job 63985646)

Tier A is out-of-distribution by construction — tiers B/C/D contain zero organyl M–C bonds. So
the obvious hypothesis was that the collapse is extrapolation. It is not. Generating around
ligands from **Stage 2's own validation split**:

| cofactor | base | step 2,750 |
|---|---|---|
| `1rfs_FES` — Fe–S cluster, tier D | 3 clashes, pocket 5 | 71 clashes, pocket **100** |
| `4h8p_HEM` — heme, tier C | 0 clashes, pocket 11 | **695 clashes**, pocket **100** |

On the chemistry it trained on, the collapse is **worse** than on Tier A. Heme is 57 % of tier C,
about as in-distribution as this dataset gets. Sampling is broken generally, not off-distribution.

*This retires Tier A as the decisive test.* The queued evaluation is still worth having, but the
failure it would have been asked to detect is not specific to Tier A.

---

## 4. The damage is Stage 2's, not the new inputs' (job 63985648)

| model | trained params | 1t3p_RU7 | 1czs_PHG |
|---|---|---|---|
| base | — | 0 clashes, viol 2.9 | 0 clashes, viol 3.3 |
| **stage1_sel** | **10,752** (input columns only) | **0 clashes, viol 3.1** | **0 clashes, viol 3.2** |
| stage2_s2750 | 5,735,992 (all) | 278 clashes, viol 54.0 | 58 clashes, viol 18.3 |

Stage 1 is **indistinguishable from the untuned model**. The organometallic input channels, the
weight surgery and the frozen-warm-up design are all exonerated. Everything that went wrong went
wrong in the full fine-tune.

---

## 5. Two compounding causes, not one (jobs 63985647, 63986951)

Turning off the sampler's coordination guidance — a pull toward open metal coordination vectors
applied at scale 0.20 on **every one of the 100 steps**, independently of the trained weights:

| site | guidance 0.20 | guidance 0.0 |
|---|---|---|
| 1t3p_RU7 | 278 clashes, viol 54.0 | **58 clashes, viol 15.6** |
| 1czs_PHG | 58 clashes, viol 18.3 | **26 clashes, viol 10.9** |

3–5× better, but still far from the baseline's zero. So the guidance is **part** of the cause, not
all of it.

The frame-by-frame trajectories show the two causes acting at different times. MODEL 0 is the
final structure; `t` runs 1 → 0 in sampling order:

| trajectory | clashes at t ≈ 1 | peak (at t) | final |
|---|---|---|---|
| base · 1rfs_FES | 7 | 18 (t ≈ 0.58) | 3 |
| base · 4h8p_HEM | 3 | 4 (t ≈ 0.94) | **0** |
| stage1_sel · 1t3p_RU7 | 2 | 5 (t ≈ 0.99) | **0** |
| stage1_sel · 1czs_PHG | 7 | 19 (t ≈ 0.73) | **0** |
| stage2 · 1czs_PHG, guidance 0.0 | 47 | 156 (t ≈ **0.86**) | 26 |
| stage2 · 1t3p_RU7, guidance 0.0 | 93 | 174 (t ≈ **0.82**) | 58 |
| stage2 · 1czs_PHG, guidance 0.20 | 47 | 150 (t ≈ **0.02**) | 58 |
| stage2 · 1t3p_RU7, guidance 0.20 | 109 | **798** (t ≈ **0.05**) | 278 |

Two distinct effects:

1. **The weights start it.** At t ≈ 1 the fine-tune already has 47–245 clashing atoms where base
   and Stage 1 have 2–7 — a 15–80× difference before guidance has had any time to act. This is
   the t ≈ 0.99 violation inversion of §2, visible directly in the first frame.
2. **The guidance prevents recovery.** With guidance off, clashes peak **early** (t ≈ 0.82–0.86)
   and then partially resolve. With guidance on, the peak moves to the **very end** (t ≈ 0.02–0.05)
   and grows 4.6× (174 → 798) — the trajectory gets monotonically worse instead of recovering.

Base and Stage 1 both start with a handful of clashes and resolve to zero, so early clashes are
normal; failing to resolve them is not.

---

## 6. What is still unexplained

- **Why Stage 2's weights are worse at high t specifically.** §2 measures the inversion, §5 shows
  its consequence, but nothing here explains the mechanism. Training samples t ~ U(0.02, 1)
  uniformly, so high t is not under-sampled.
- **Whether raising the violation weight actually fixes it.** w\* ≈ 0.52 is where the *metric*
  flips, which is not evidence that training at that weight produces good structures. Untested.
- **Sample size.** 2 cofactors in-distribution, 2 out, 1–2 draws each. The effects are large
  (0 vs 695 clashes) and consistent across 6 ligands and 3 checkpoints, but there are no
  confidence intervals on any generation result.
- **Whether the collapse predates step 2,000.** Only steps 2,000 and 2,750 have been sampled;
  step 750 and the earlier checkpoints have not.

## 7. What follows

1. **Re-run Stage 2 with the violation weight raised** (w\* ≈ 0.52 as a floor, or an explicit
   exclusion term), from the Stage 1 checkpoint, a few hundred steps. The direct test of §2.
2. **Sample the earlier checkpoints** (250, 750, 1,250) to find where the collapse begins. Cheap,
   and it tells us whether a short fine-tune would have been safe.
3. Treat `violation` at high t as a selection criterion alongside val/loss. The current rule
   (`select_stage1_ckpt.py`) recommends step 2,694, which §1 shows is close to the worst
   checkpoint for generation.
4. The Tier A evaluation (63969021, queued) now characterises denoising only. Read its secondary
   analyses S1–S3 rather than its registered primary metrics.
