# Does supplying coordination hints rescue the fine-tune? (2026-11-13, 21:10 GMT)

Jobs 63987764 (Tier A) and 63987765 (in-distribution). CPU, ~45 min.

## Why this was worth testing

`pair_feat`'s `BOND_CH_PROT_METAL_HINT` channel (index 8) is a model **input**, and it is also
the mask `coord_restraint` is computed over. The two regimes differ completely:

| | how the channel is filled |
|---|---|
| training / validation | `_perceive_inter_entity_metal_coordination` reads **ground-truth coordinates** and marks every protein residue within 2.65 Å of a metal |
| generation | only from user-supplied `coord_constraints` — nothing otherwise |

**92.3 %** of Stage 2's 6,271 training sites have metal–protein contacts (7.7 % do not; modal
count is 1, then 2, then 4). So the model almost always saw hints in training and gets none at
generation — and `coord_restraint`, the term it improved most (−65 %, weight 1.5), is therefore
**identically zero while sampling**. Stage 2 spent its capacity on an objective inactive at
inference and paid for it in sterics, which are active everywhere.

If that mismatch were the cause, supplying hints should restore clean generation.

## Result: partial relief, never a fix, and heme is immune

Stage 2 step 2,750, 100-residue designs, identical seeds:

| cofactor | hints | clashes, none → hints | violation | pocket 6Å |
|---|---|---|---|---|
| `1t3p_RU7` (Ru, Tier A) | 2 | 278 → **55** (5.1×) | 54.0 → 8.2 | 100 → 49 |
| `1czs_PHG` (Hg, Tier A) | 2 | 58 → **14** (4.1×) | 18.3 → 8.9 | 65 → 49 |
| `1rfs_FES` (Fe–S, in-dist.) | 4 | 71 → **28** (2.5×) | 51.4 → 40.1 | 100 → **100** |
| `4h8p_HEM` (heme, in-dist.) | 2 | 695 → **689** (1.0×) | 55.0 → 56.5 | 100 → **100** |

Baseline control, same hints: **0 clashes on every cofactor**, violation 2.8–3.3, unchanged from
its no-hint runs. So hints are being supplied correctly and do not themselves harm a healthy model.

**The hypothesis is rejected as the primary cause.** Hints recover 2.5–5× on three cofactors and
nothing at all on heme, the worst case. No arm reaches the baseline's zero, and on both
in-distribution cofactors the whole 100-residue chain still sits inside 6 Å of the cofactor.
More hints is not better: 4 hints on Fe–S gave *less* relief (2.5×) than 2 hints on Ru (5.1×).

## Where that leaves the diagnosis

Two inference-side interventions now measured, on the same cofactors:

| | 1t3p_RU7 | 1czs_PHG |
|---|---|---|
| no intervention | 278 | 58 |
| `coord_guidance_scale=0` | 58 | 26 |
| 2 coordination hints | 55 | 14 |
| untuned baseline | **0** | **0** |

They land in nearly the same place, which suggests they relieve the same pressure rather than
two independent causes. Neither closes the gap to the baseline. **The fine-tuned weights are
genuinely damaged; inference-side fixes cannot repair them.** Retraining is required, which is
what job `pg_stage2_fix` addresses.

Untested: whether hints and guidance-off stack, and whether *correct* hints (ones matching a real
binding geometry) would do better than the arbitrary positions used here. A de novo chain has no
correspondence to the crystal's residue numbering, so these hints specify *that* two residues
coordinate, not which — the intended design-specification usage, but it means this measures
"does any hint signal help", not "do correct hints help".

n = 1 design per condition.
