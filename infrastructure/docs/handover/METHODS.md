# Methods and definitions

Plain definitions for every term used in the slides and results. Written for someone who
has not worked on this model.

---

## 1. What the model is

**AtomFlow** is a generative model that designs a protein to bind a given small molecule
(the *ligand*). You give it a ligand and a chain length; it returns 3D coordinates for a
protein backbone wrapped around that ligand. Published as arXiv:2409.12080.

It is small — 5.7 M parameters — and the released code is **inference only**: it ships no
training loop, every loss weight is zero and the data paths are the literal string `'xxx'`.
The training loop used here was written by us.

**What it places per residue:** five atoms — `N`, `CA`, `C`, `O`, `CB`. No side chains.
This matters enormously and is covered in §6.

---

## 2. "Rebalanced" — what it means

It means **only two numbers changed**: the relative weights of two competing terms in the
training objective. Same network, same starting weights, same data, same number of steps,
same learning rate.

| Loss term | What it asks for | Before | After |
|---|---|---|---|
| Coordination | get the protein near the metal | 50 | 5 |
| Violation | atoms must not overlap; the backbone must stay connected | 1 | 50 |

The ratio swung **500-fold**.

**Why that was the whole problem.** AtomFlow's violation term is not only a clash rule. It
also contains the backbone connectivity constraints — `c_n_loss_mean`, `ca_c_n_loss_mean`
and `c_n_ca_loss_mean`, combined in `gm/flow/flow.py` around lines 277–280. It is therefore
**the only thing holding consecutive residues at their correct 3.80 Å spacing**. Weighting
coordination at 50 against it meant the pull toward the metal outvoted the chain's own
integrity 50:1, and the protein crushed into a ball (see `RESULTS.md` §2).

No new machinery was needed. The backbone constraint already existed and was simply being
outvoted.

---

## 3. "MSE" — what is actually computed

From `pipeline/training.py`:

```python
se  = ((pred - gt) ** 2).sum(-1) * mask
mse = se.sum() / mask.sum().clamp(min=1.0)
```

- `pred` — the model's predicted position for each token.
- `gt` — the true position (`batch["pseudo_beta"]`).
- `.sum(-1)` sums over x, y, z, so each token contributes its **squared distance** from
  where it should be, in **Å²**.
- `mask` is `seq_mask`, so padding tokens are excluded from both numerator and denominator.

### Three things to be careful about

1. **It is not protein-only.** `pseudo_beta` and `seq_mask` cover *every* token — protein
   residues *and* ligand atoms. Calling it "protein backbone error" is wrong; it is overall
   position error across all tokens. (We had this mislabelled in an earlier version of the
   slides.)
2. **It is in Å², not Å.** MSE 721.6 is about 27 Å typical deviation.
3. **It is measured mid-generation**, at a randomly sampled noise level `t`, not on a
   finished structure. A large absolute value is expected. It is only meaningful as a
   *relative* comparison between two runs.

**That relative comparison is valid here.** Both held-out evaluations used seed 2026, drew
identical timesteps (0.7968, 0.3777, 0.0954, 0.5395, 0.8313, …) and visited the items in the
same order. The runs are paired, not two independent noisy samples.

---

## 4. The coordination term

The only term in the objective that asks the protein to grip the metal. Every other term we
added constrains the ligand's *internal* shape and is rigid-motion invariant by construction
— rotating the ligand and translating it 44 Å changes those terms by 5.1e-08, so they are
structurally incapable of saying anything about where the protein sits.

For each metal it takes the distance to the nearest candidate protein donor (soft-minimum
over donors, so gradient is not sent to exactly one atom per step) and penalises departure
from a target distance.

### It is graded only where coordination is actually expected

`expect_contact` is **measured from the reference structure**, never assumed. Of five sampled
Tier A organometallic sites, four have no metal–protein contact at all — their metal is held
by its own organic ligand, 4.45–5.67 Å from any protein atom. Grading those against a
coordination target would train the model to break a correct answer.

### It was one-sided, and that was a bug

Original form: `excess = clamp(distance - target, min=0)`. Being **too far** was penalised;
being **too close** was free. The stated justification was that pushing a donor outwards is
the clash term's job.

**That justification was wrong.** The clash term acts on atoms overlapping at ~2 Å, but a
haem ring needs the backbone held off at ~5.5 Å. Nothing in the objective occupied that
range. At 3.58 Å against a 4.75 Å target the old term returns loss **0.00** and gradient
**0.00**.

### Current form: a two-sided band

`excess = clamp(|distance - target| - band, min=0)`, band = 0.75 Å. Flat inside the band, so
a site that is already correct is not pushed anywhere. Verified:

| Distance | Loss | Gradient |
|---|---|---|
| 3.58 Å (too close) | 0.71 | **−1.00** (pushed out) |
| 5.54 Å (on target) | 0.00 | 0.00 |
| 6.00 Å (inside band) | 0.00 | 0.00 |
| 8.07 Å (too far) | 1.28 | **+1.00** (pulled in) |

### Targets are per-ligand and measured

A single global number is wrong because the populations differ by more than the band — an
iron at the centre of a large flat ring is approached from further out than a bare ion.
Measured over this training index (nearest Cβ to the metal, median):

| Ligand | Target | n sites |
|---|---|---|
| HEM (haem b) | 5.54 Å | 128 |
| HEC (haem c) | 4.40 Å | 231 |
| HEB | 5.03 Å | 2 |
| FEC | 4.16 Å | 3 |
| default | 4.67 Å | 380 |

Real sperm-whale myoglobin measures 5.68 Å, consistent with the HEM figure.

---

## 5. Structural checks — what each one means

These are measured on the **finished generated structure**, which is the only trustworthy
test. Training curves pointed the right way through a run that was actually learning to
collapse.

| Check | What it is | Correct value |
|---|---|---|
| **Cα–Cα spacing** | distance between consecutive backbone atoms; fixed by the peptide bond | 3.80 Å |
| **Radius of gyration** | one number for how spread out the chain is | ~15 Å for 151 residues |
| **Non-adjacent Cα pairs < 3 Å** | residues far apart in sequence sitting on top of each other | 0 |
| **Nearest Cβ to metal** | how close the last atom the model places gets | residue-dependent, §6 |
| **Nearest backbone N/O to metal** | like-for-like, restricted to atoms the model actually places | 6.86 Å in myoglobin |
| **Fe–N(ring)** | iron to the four porphyrin nitrogens, internal to the haem | 2.00–2.02 Å |
| **Ligand distance-matrix error** | all pairwise distances within the ligand vs the real one; rotation- and translation-free | 0 |

A coordination distance **below** the physical range (e.g. 1.4 Å, shorter than any real
metal–donor bond) is a **collapse signature, not an improvement**. Always read it together
with Cα–Cα spacing and radius of gyration.

---

## 6. The side-chain limitation

The model places `N, CA, C, O, CB` — no side chains. Real metal coordination happens at
side-chain donor atoms: His NE2/ND1, Cys SG, Met SD, Glu OE. With sequence design off, the
model does not even know which residue will eventually occupy each position.

### The obvious fix is wrong

A term making the Cα→Cβ vector point at the metal does not work. In myoglobin:

- **His93** — the real binder, NE2 at 2.06 Å — approaches at **65°**.
- **His97** — does not bind, NE2 at 5.57 Å — points almost straight at the iron, **2.6°**.

Direction does not discriminate.

### What discriminates is *reach*

Measured over 380 real sites:

| Residue | Cβ → its own donor | Cβ–metal when it coordinates | max observed | n |
|---|---|---|---|---|
| CYS | 1.81 Å | 3.33 Å | 3.57 Å | 6 |
| MET | 2.76 Å | 4.26 Å | 5.01 Å | 196 |
| HIS | 3.09 Å | 5.59 Å | 6.38 Å | 524 |
| GLU | 3.24 Å | 5.06 Å | 5.48 Å | 8 |
| TYR | 5.66 Å | 6.95 Å | 7.84 Å | 5 |

His93's Cβ is 5.68 Å from the iron and its NE2 spans 3.72 Å — it *just* reaches. His97's Cβ
is 6.20 Å — past the span, so it cannot, and does not.

**The side-chain problem therefore reduces to a Cβ placement problem**, which the model can
solve. The constraint is "put Cβ inside the window a side chain could span", and that window
is 3.3–6.4 Å depending on residue type.

### Three levels of fix

1. **Done** — the two-sided band trains Cβ into the histidine window instead of letting it
   crowd.
2. **Not done, and the one that matters** — hand the backbone to **LigandMPNN**, which is
   metal-aware, chooses residues that can reach, and places the actual side chains. Then
   measure a true Fe–NE2 distance instead of a Cβ proxy. *Not installed* — checked the
   project tree, `pg/` and the venv: no LigandMPNN, no packer (no PyRosetta, SCWRL, OpenMM).
   A download, not a research problem.
3. **Out of scope** — giving AtomFlow side-chain outputs needs torsion-angle or all-atom
   heads the released model does not have.

