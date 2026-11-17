# Attribution: which of the two changes fixed the collapse?

**Date:** 2026-11-15 (generation), written up 2026-11-16
**Jobs:** 64041501 (train, TIMEOUT 12 h) -> 64041538 (resume, TIMEOUT 12 h, reached step 5500)
-> 64041621 (generation, COMPLETED, 16 min 59 s)
**Outputs:** `pg/runs/stage2_attrib/` (checkpoints, metrics), `pg/runs/gen_attrib_s5000/` (structures)

## The question

`stage2_fix` changed **two** things at once against the original Stage 2 fine-tune:

1. violation loss weight `0.05 -> 0.5` (just under the measured flip weight w* ~ 0.52), and
2. hint dropout `0.5` (blanks the `PROT_METAL_HINT` input channel and the `coord_restraint` mask
   on half of training steps).

That run fixed the steric collapse — 278/58/71/695 clashes became 3/1/1/12 — but with two variables
moving, the result could not say which change mattered. This arm is byte-identical to
`stage2_fix.sbatch` **except `--hint-dropout 0.0`**, so it isolates the reweighting.

**Prediction on record** (`stage2_attrib.sbatch` header, written before the run): reweighting is
doing the work, the hint test having shown that hints at generation recovered only 2.5–5x on three
cofactors and nothing on heme. If this arm lands in the same place as `stage2_fix`, hint dropout
leaves the recipe.

**The prediction was not met.** See below.

## Result

Both checkpoints at **step 5000**, same four sites, same seeds, same sampler settings.
`cl` = severe intermolecular clashes, `viol` = sampler violation, `pock` = pocket residues within
6 Å, `don` = protein donors within 2.65 Å of the metal, `t` = sampling seconds.

| Site | draw | original @2750 | **attrib** (reweight only) | **fix** (reweight + dropout) |
|---|---|---|---|---|
| 1t3p_RU7 | s0 | 278 cl, viol 54.0 | 7 cl, viol 1.43, pock 26, don 0, t 121 | **3** cl, viol 1.24, pock 27, don 0, t 122 |
| 1t3p_RU7 | s1 | — | 6 cl, viol 1.48, pock 37, don 0, t 125 | **4** cl, viol 1.20, pock 21, don 1, t 127 |
| 1czs_PHG | s0 | 58 cl, viol 18.3 | 2 cl, viol 3.67, pock 29, don 1, t 114 | **1** cl, viol 1.45, pock 23, don 0, t 107 |
| 1czs_PHG | s1 | — | 1 cl, viol 1.28, pock 30, don 2, t 105 | **0** cl, viol 1.20, pock 24, don 0, t 108 |
| 1rfs_FES | s0 | 71 cl, viol 51.4 | 3 cl, viol 2.42, pock 36, don 0, t 97 | **1** cl, viol 1.16, pock 23, don 0, t 102 |
| 4h8p_HEM | s0 | 695 cl, viol 55.0 | 39 cl, viol 3.23, pock 52, don 0, t 351 | **12** cl, viol 1.61, pock 45, don 0, t 223 |

### 1. The reweighting does most of the work

Reweighting alone takes clashes from 278/58/71/695 down to 7/2/3/39 — an 18x to 90x reduction —
and violation from 18–55 down to 1.3–3.7, below the base model's 2.82–3.74. The collapse is
primarily a loss-weighting problem, as the diagnosis of 2026-11-13 argued (coord_weight 1.5 against
violation weight 0.05 = 30x, so a 20x coord gain outweighs a 3x steric failure 10:1).

### 2. But hint dropout is not inert — it is worth another 2–3x

`stage2_fix` is better than `stage2_attrib` at **every one of the six structures**, by roughly 2–3x
in clashes (7->3, 6->4, 2->1, 1->0, 3->1, 39->12), and its violation is lower and far tighter
(1.16–1.61 against 1.28–3.67). Heme is the clearest case: 39 against 12.

The 351 s sampling time on heme in the attribution arm, against 223 s for the fix arm and ~100–125 s
for the other sites, is independent evidence — that is `fm.sample`'s retry loop firing (violation
> 20, three attempts), the same signature that marked the original collapse at 319–795 s.

**So the recipe keeps both changes.** The pre-registered prediction is withdrawn.

### 3. Neither arm demonstrates metal coordination

Protein donors within 2.65 Å of the metal are 0 in 9 of 12 structures across both arms (attrib PHG
s0 has 1, PHG s1 has 2; fix RU7 s1 has 1). The base model also has 0. Pockets are 21–52 residues
against base 5–11 and the collapsed model's 65–100, so both arms build *something* around the
cofactor, but the fine-tune's actual objective — a coordination shell — is still not shown at
generation. This is unchanged from the fix-arm report of 2026-11-14 and remains the open question.

## Caveats

- **n = 1–2 draws per site.** Six structures per arm. Direction is consistent at all six, which is
  what carries the reading, but no effect size here is measured.
- **The arms differ in training history, not only in the dropout flag.** Both reached step 5000, but
  through different timeout/resume boundaries (fix: 2750 -> 5650 -> ...; attrib: ~2750 -> 5000).
  Resumption restores optimizer state, so this is a weak confound, not a clean one.
- **Step 5000 is not the end of training.** The fix arm has since reached max_steps 10000
  (job 64041643). Whether more training helps or hurts is a separate question — job
  `pg/runs/gen_fix_s10000/` tests it. On this model val loss has moved *opposite* to generation
  quality before, so only sampling can answer it.

## Files

- `README.md` — this file
- `stage2_attrib.sbatch`, `stage2_attrib_resume.sbatch` — the training arm
- `gen_attrib_s5000.sbatch` — the generation job (fails loudly if step 5000 is absent)
- `metrics_tierA.json`, `metrics_indist.json` — full per-structure metrics
- `pdb/` — the six generated structures
