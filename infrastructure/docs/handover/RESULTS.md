# Results

Every number here was measured by code in this repo and read back from a saved file.
Where a claim was later retracted, the retraction is kept in place rather than deleted.

---

## 1. The core defect we started from

With `enable_sequence: False` the 140-dimension token-type one-hot is dropped, leaving
`seq_feat = [t_emb(64) | extra_feat(80) | entity_type(2) | fixed_mask(1)] = 147`.

**Zn²⁺, Mg²⁺ and Ca²⁺ were bit-identical to the model.** It could not tell one metal from
another. Fixing that is the 18-dimension metal descriptor block appended to `seq_feat`
(147 → 165), grafted zero-initialised so output is byte-identical until trained.

---

## 2. The collapse, and its cause

Training with coordination weighted 50 against violation weighted 1 produced a checkpoint
whose training curves all improved — and which generates an impossible structure.

| Measured on the generated structure | Stock | Collapsed run | Physically correct |
|---|---|---|---|
| Cα–Cα spacing | 3.85 Å | **1.65 Å** | 3.80 Å |
| Radius of gyration | 16.0 Å | **5.3 Å** | ~13–14 Å |
| Non-adjacent Cα pairs < 3 Å | 0 | **534** | 0 |
| Protein–ligand pairs < 2 Å | 0 | **423** | 0 |
| Nearest donor to Fe | 6.18 Å | 2.52 Å | ~2.1 Å |

The apparent coordination gain is **an artefact of the collapse**, not binding — everything
was close to everything.

**Cause:** the violation term carries the backbone connectivity constraints and was outvoted
50:1. Only caught by generating a structure; every training curve pointed the right way.

**Lesson, and it is the main one:** always generate a structure before believing a training
curve.

---

## 3. Rebalancing (coordination 5, violation 50)

**At 120 residues**, which is where this comparison was run:

| | Stock | Collapsed | Rebalanced |
|---|---|---|---|
| Cα–Cα spacing | 3.85 Å | 1.65 Å | **4.00 Å** |
| Radius of gyration | 16.0 Å | 5.3 Å | **12.1 Å** |
| Non-adjacent Cα < 3 Å | 0 | 534 | **0** |

The backbone is intact and the collapse is gone. The clash penalty now **falls** during
training (6.47 → 5.28) where it had risen in every previous run.

**The overlap count does not stay at zero.** At myoglobin's own length of 151 residues, both
of our checkpoints produce **2** non-adjacent Cα pairs under 3 Å, where stock AtomFlow and the
real protein both have 0 (§6). So "zero overlaps" is a result at one chain length, not a
property of the fix. Quote it with the length attached.

---

## 4. RETRACTED: "better than AtomFlow at coordination"

We initially read the rebalanced model's shorter metal distances as an improvement. Measuring
a **real haem protein** — sperm-whale myoglobin, PDB 1A6M, 151 residues — overturned it.

| Nearest protein atom to the iron | Real myoglobin | Stock AtomFlow | Rebalanced |
|---|---|---|---|
| Backbone N or O | **6.86 Å** | 6.18 Å | 3.41 Å |
| Cβ | **5.68 Å** | 4.95 Å | 3.58 Å |
| Any atom incl. side chains | **2.06 Å** (His93 NE2) | 6.18 Å | 3.41 Å |

In a real haem protein the backbone stays **6–7 Å away**; the iron is reached by a histidine
*side chain*. Our model pulls the backbone itself to 3.41 Å — **closer than any real
protein**. On this measurement stock AtomFlow is the more realistic of the two.

**Why we got it wrong:** we compared against a 4.75 Å target, which is the median Cβ–metal
distance across a *mixed* metal set dominated by bare ions that sit inside the protein. For
haem specifically the measured value is 5.54 Å (n=128).

---

## 5. Held-out evaluation — the result that does survive

22 metal sites in 7 sequence clusters that neither model was trained on. Both checkpoints run
on identical inputs with learning rate 0. **Paired**: same seed (2026), identical timesteps,
same item order — verified.

| Held-out, 19 graded sites | Stock | Rebalanced (hinge) | Banded + per-ligand |
|---|---|---|---|
| Ligand shape error (distance matrix) | 0.2425 | **0.1021** | 0.1084 |
| Ligand bond-length error | 0.2902 Å | 0.1608 Å | **0.1570 Å** |
| Atom-overlap penalty (violation) | 12.74 | **4.44** | 4.86 |
| Nearest protein atom to metal | 8.07 Å | 4.61 Å | 4.32 Å |
| Overall position error, all tokens (MSE) | 721.6 Å² | 778.5 Å² | **711.9 Å²** |

On data it has never seen, the model reproduces the metal-containing ligand **substantially
better** and clashes **far less**. The banded version is also better than stock on overall
position error, which the hinge version was not.

**This is the claim that stands.**

---

## 6. Myoglobin at its own length (151 residues, same haem, seed 2026)

| | Real myoglobin | Stock AtomFlow | Rebalanced | Banded |
|---|---|---|---|---|
| Haem shape error, mean | — | 0.843 Å | 0.747 Å | **0.649 Å** |
| Worst single ring distortion | — | 6.90 Å | 5.65 Å | **5.16 Å** |
| Fe to ring nitrogens | **2.00–2.02 Å** | 2.43–3.06 Å | 2.19–2.74 Å | 1.89–2.58 Å |
| Cα–Cα spacing | 3.80 Å | **3.84 Å** | 4.04 Å | 4.06 Å |
| Radius of gyration | **15.0 Å** | 17.3 Å | 12.8 Å | 12.6 Å |
| Non-adjacent Cα < 3 Å | 0 | **0** | 2 | 2 |
| Nearest Cβ to Fe | **5.68 Å** | 6.02 Å | 3.71 Å | 2.81 Å |
| Nearest backbone N/O to Fe | **6.86 Å** | 7.36 Å | 3.63 Å | 2.14 Å |

**Read this honestly.** Our models reproduce the haem better on every ligand measure. They
are worse on backbone placement: both crowd the iron, and the banded version crowds it most.
Neither is close to a real haem — a haem is flat, rigid and symmetric, and both return a
buckled one.

---

## 7. The two-sided band — a partial fix

The band works exactly as designed during training: graded coverage 455/500 steps (91%),
coordination loss 0.609 → 0.115, violation **falling** 5.392 → 4.049, signed deviation
staying **positive** (1.547 → 0.992), meaning the model approaches the target from outside
rather than diving through it. 45 of 455 graded steps were caught as too-close and pushed
back out.

**But it does not transfer to free generation.** Generating without ground truth, the banded
checkpoint puts Cβ at 2.81 Å — worse crowding than the hinge version's 3.71 Å.

**Interpretation:** the band holds where the structure is anchored to real data; at
generation the model drifts. The remaining cause is global over-compaction — radius of
gyration 12.6 Å against a real 15.0 Å — which is the clash term's responsibility, not the
coordination term's.

---

## 8. Known unfixed problems

1. **Bonded atom pairs are not exempt from the clash term**, so it penalises atoms for being
   chemically bonded. Intra-ligand bonded pairs got *worse* for organics (HEM 98.26 → 110.51).
2. **The pair channel is wired, verified inert and has never received a gradient** —
   `metal_pair` is populated in the generation driver but not in the trainer.
3. **Over-compaction at generation** (§7) is the live blocker.
4. **No side chains** — see `METHODS.md` §6. LigandMPNN is not installed.
5. An unexplained artefact: two protein atoms **0.571 Å apart within the stock baseline
   structure**. "Backbone checks pass" is therefore not fully verified.
6. Haem internal RMSD measures 7.747 Å fresh vs 2.003 Å in an older stored payload —
   unresolved discrepancy.

---

## 9. Two claims that remain off-limits

- That metal binding is solved. It is not.
- That backbone geometry is clean. See §8.5.

