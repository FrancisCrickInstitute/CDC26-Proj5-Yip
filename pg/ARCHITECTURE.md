# AtomFlow reimplementation — architecture

Reference for the model in `pg/atomflow/`. There is no official AtomFlow code, so this is
built from the paper (`DESIGN OF LIGAND-BINDING PROTEINS WITH ATOMIC FLOW MATCHING.md` in
the project root). Section numbers below refer to that paper.

Everything stated here is what the code does, not what it is supposed to do. Where the two
would differ, the deviation is written down in [Deviations](#deviations-from-the-paper) and
[Status](#status-what-is-verified).

---

## 1. The task

Given a ligand chemical graph *G* and a desired protein length *N*ₚ, generate the joint 3D
structure of the protein backbone and the ligand. The protein **sequence is not given** —
it is being designed — so residue tokens carry no identity features.

## 2. Biotokens

Protein residues and ligand atoms become one undifferentiated sequence of *N* tokens, so
the network never branches on token type (sec. 4.2).

| | ligand atom token | protein residue token |
|---|---|---|
| count | *N*ₘ (first in the sequence) | *N*ₚ (after the ligand) |
| position | the atom's coordinate | the residue's **Cα** |
| frame | from a canonical atom triplet | from **(N, CA, C)** |
| token features | chemistry (below) | none — only a type flag |

`n_tokens = residues + ligand heavy atoms`. Complexes over 512 tokens are dropped, not
cropped (paper App. A.4); the manifests precompute `n_tokens` and `fits_512`.

### Token features — `features.py`

Ligand atoms (one-hot, concatenated), per App. A.2: element (75 elements + other),
chirality (4), aromaticity (1), degree (0–8), formal charge (−3…+4), explicit valence
(0–8), number of H (0–4), radical electrons (0–2), hybridisation (7), in-ring (1), ring
size (none/3–8). Plus a 2-wide token-type flag on every token.

```
LIG_FEAT_DIM   = 130
TOKEN_FEAT_DIM = 132          # 130 + 2 type flags; residues set only the flag
```

The element vocabulary deliberately spans the metals of tiers A–D (transition metals,
lanthanides, organo-Hg/Sn/Pb), and `degree` reaches 8 because metals reach high
coordination numbers.

### Pair features

```
PAIR_FEAT_DIM = N_BOND (6) + N_REL_POS (66) + 1 = 73
```

* **ligand–ligand**: one-hot bond type — single, double, triple, aromatic, dative, *no bond*.
* **residue–residue**: binned relative residue index, clipped to ±32, plus a
  different-chain bin (Shaw et al. relative position) → 66 channels.
* **ligand–residue**: a single "different entity" flag and nothing else.

That last row is a real limitation for metal sites; see
[Extending to metal ions](#extending-to-metal-ions).

### Frames — `geometry.py`

A frame is a rigid transform *T* = (*R*, *t*), local → global, built by Gram–Schmidt.

* **Residue** (App. A.1): origin Cα, x axis Cα→N, C fixing the xy plane. Residues with an
  incomplete N/CA/C backbone are dropped, since their frame is undefined.
* **Ligand atom** (App. A.2): atoms are ranked canonically (order-independent, via
  `Chem.CanonicalRankAtoms`), then for degree ≥ 2 the lexicographically smallest neighbour
  pair (u, v) gives the triplet (u, x, v); for degree 1, the single neighbour and one of
  *its* neighbours; isolated atoms get a degenerate triplet → identity rotation.

---

## 3. The generative process — `flow.py`

A rectified flow on token **positions** in the quotient space ℝ^(N×3)/SE(3), where two
structures are identical if some rigid transform aligns them (sec. 4.1).

**Prior** `q(x) = N(0, σ)` with σ = 10 Å, centred.
**Timesteps** `t ~ LogitNormal(0, 1)`, clamped to ≤ 0.99 — more weight on the hard
intermediate steps, and the clamp keeps the 1/(1−t) weight finite.

**Interpolation** (Alg. 1), both structures centred first:

```
x_t = t · x1 + (1 − t) · align_{x1}(x0)
```

`align` is a masked Kabsch superposition (`geometry.kabsch_align`) with an explicit
reflection correction so det(R) = +1. It always runs in **float32 with autocast disabled**:
the SVD/det path has no bfloat16 kernel, and an Ångström-scale alignment in bf16 (~3
significant digits on coordinates reaching 100 Å) would be meaningless.

**Sampling** (Alg. 2, eq. 11) — Euler on the learned field:

```
x_{t+1} = x_t + (dt / (1 − t)) · (align_{x_t}(x̂1) − x_t)
```

---

## 4. The network — `model.py`

`x̂1(x, t) → token frames`. Positions are the frames' translations.

```
noisy positions x_t ──► distance map ──┐
ligand graph G ──► token/pair feats ───┼──► Embedder ──► s, z
timestep t ──► Fourier embedding ──────┘                 │
                                                          ▼
                                       Evoformer stack × n_blocks  (s, z)
                                                          │
                                        ┌─────────────────┴──────────┐
                                        ▼                            ▼
                               IPA stack × n_ipa (shared)      aux distogram head
                                        │
                                        ▼
                               token frames (R, t) per block
```

### 4.1 Distance map — the only path from coordinates

```python
t_ij = Linear(OneHot(Bin(‖x_i − x_j‖)))
```

Bins are **dense from 1 to 3.25 Å (24 edges) and sparse out to 24 Å (40 edges)**, because
ligand bond lengths (~1.5 Å) and residue spacing (~3.8 Å) need different resolution
(footnote 3). 65 bins total at the default `n_dist_bins: 64`.

This is what makes the network SE(3)-**invariant** in its inputs, and therefore its output
positions SE(3)-**equivariant** by construction — verified to machine precision in the
test suite. Note the consequence: **the distance map is the model's only view of its
input**, so if these bins saturate, the model is blind.

### 4.2 Embedder

```python
s_i   = Linear([token_feat_i, FourierEmbed(t)])
z_ij  = Linear(tok_i) + Linear(tok_j) + Linear(pair_feat_ij)
        + dist_encoding_ij + Linear(FourierEmbed(t))
```

The noise level is a Gaussian Fourier embedding (Song et al. 2021) and enters **both** s
and z.

### 4.3 Evoformer stack — `EvoformerBlock` × `n_blocks`

A simplified Evoformer: the MSA axis is replaced by the single representation *s*
(App. A.4). Per block, in order:

1. **`PairBiasedAttention`** — multi-head self-attention on *s*, biased by a projection of
   *z*, sigmoid-gated, masked.
2. **Transition** on *s* (4× expansion, ReLU).
3. **`OuterProductUpdate`** — *s* → *z*: 32×32 outer product, flattened and projected.
4. **`TriangleMultiplication`** outgoing, then incoming (AF2 alg. 11/12).
5. **Transition** on *z*.

### 4.4 Structure module — `InvariantPointAttention` × `n_ipa`, weights shared

Standard IPA (AF2 alg. 22), with three attention contributions summed with weight √⅓ each:
scalar q·k, a pair bias from *z*, and a **point** term — query/key points pushed into
global coordinates by each token's frame, with a learned per-head softplus weight γ and
the usual w_c = √(2/9·n_qk_point) scaling. 4 query/key points, 8 value points. The output
concatenates scalar values, pair values, value points in local frames, and their norms.

The stack starts from **identity rotations at the noisy positions**. Each iteration:

```python
s = s + IPA(s, z, R, t);  s = LayerNorm(s);  s = s + Transition(s)
R, t = BackboneUpdate(s, R.detach(), t)
```

`BackboneUpdate` emits a quaternion-style rotation (1, b, c, d), normalised, plus a
translation applied in the local frame. It is **zero-initialised**, so the first forward
pass is exactly the identity — the model starts by returning its input unchanged, which is
also the null baseline used in `overfit.py`. Rotations are detached between iterations
(AF2). Every block's output is kept; the structural loss is applied to each and averaged.

### 4.5 Ligand rotations are substituted, not predicted

The IPA predicts a rotation for every token, but a ligand atom's rotation is **discarded**
and replaced by the frame of its canonical atom triplet, evaluated on the *predicted*
positions (sec. 4.3). This happens in `flow.resolve_frames`, in float32, not inside the
model — normalising a frame in bf16 costs more precision than an Ångström-scale loss can
afford.

### 4.6 Auxiliary head

`softmax(Linear(z))` over the same distance bins, symmetrised, supervising the structure
module's input directly (AF2's distogram trick).

---

## 5. Losses — `flow.py`

```
L = E_t [ 1/(1−t) · ( α_pos·L_CFM + α_pp·FAPE_pp + α_pl·FAPE_pl + α_ll·FAPE_ll ) ]
    + α_aux · CE(distogram)
```

The 1/(1−t) weight is **capped at 20** so that samples near t = 1 cannot dominate.

### L_CFM — the position loss (eq. 5) — *the active objective*

Both prediction and ground truth are rigidly aligned onto the current noisy structure,
then compared point-wise; the mean per-token distance is divided by Z = 10 Å.

It is minimised exactly when the coordinates are right, **whatever the rotations are
doing**. That property is why it works here and FAPE does not (below).

### FAPE (eq. 9) — *implemented, disabled by default*

Frame-aligned point error, split into protein–protein, protein–ligand and ligand–ligand
terms with separate normalisers (Z = 10, 10, **2** — ligand-internal geometry is held to a
tighter standard because bond lengths are ~1.5 Å). Clamped at 10 Å.

Two things about the clamp matter:

* `torch.clamp` has **zero gradient** above its threshold. At initialisation ~95 % of
  frame-point pairs exceed 10 Å, so a fully clamped FAPE leaves the structure module with
  no gradient at all and only the distogram trains. `clamp_prob: 0.9` leaves a tenth of
  batches unclamped (AF2's recipe).
* FAPE is evaluated in the **predicted** frames, whose rotations start at identity. With
  identity rotations even *perfect* Cα positions score ~29 Å, because the error is
  R_trueᵀ(x_j − x_i) versus (x_j − x_i) — a rotation of a 20–30 Å inter-residue vector. The
  optimiser finds it cheaper to distort positions than to fix rotations.

### Diagnostics

`err_pos`, `err_pp`, `err_pl`, `err_ll` are logged as **unclamped, unnormalised means in
Ångström**. The clamped FAPE terms saturate near 1.0 early and say nothing about progress —
that is precisely how the gradient-starvation bug stayed hidden.

---

## 6. Training — `train.py`

| stage | config | data | tokens | steps | objective |
|---|---|---|---|---|---|
| 1 | `stage1_protein.yaml` | SCOPe + PDBbind, equal, protein only | 512 | 40 000 | L_CFM + aux |
| 2 | `stage2_complex.yaml` | PDBbind complexes, from stage 1 | 512 | 30 000 | + ligand terms |
| 3 | `stage3_metal.yaml` | metal sites, tiers B/C/D, from stage 2 | 512 | 10 000 | lr 3e-4 |
| — | `smoke*.yaml` | tiny / everything-on | 256–512 | 200–300 | shape checks |

Adam, lr 1e-3 decaying ×0.95 every 50 k steps (App. A.4), grad clip 1.0, bf16 autocast for
the network with all geometry in float32, `batch_size: 1 × grad_accum: 10` to stand in for
the paper's 10 GPUs.

**Split columns.** `split_no_exclusion` for stages 1–2 (reproduces the paper);
`split` for stage 3 and anything evaluated on Tier A, because it holds out every protein
homologous to a Tier A site. Tier A is never in training under either column. Sampling is
weighted by `sample_weight` = 1/cluster size; `cluster_size` is counted *within* each
manifest, so `MixtureDataset` renormalises per source before applying proportions.

**Validation** uses a deterministic stratified subset across the mixture. Reading the
concatenated mixture sequentially would evaluate only the first source — with SCOPe at
index 0 that silently reports protein-only metrics for ever, and would have validated the
metal fine-tune on zero metal sites.

---

## 7. Deviations from the paper

| | paper | here | cost |
|---|---|---|---|
| trunk | 14 Evoformer layers | 8 (`n_blocks`) | capacity |
| triangular **attention** | present | **omitted** | pair expressivity; it is the memory hog |
| triangular multiplication | present | present | — |
| IPA | 4 shared blocks | same | — |
| width | unstated | c_s 256, c_z 128 | — |
| compute | 10× RTX 4090, batch 10 | 1× A100, batch 1 × accum 10 | ~10× wall-clock |
| objective | FAPE (eq. 9) with α = 0.5 | **L_CFM (eq. 5)**; FAPE off | see below |
| ligand H | — | dropped (data is heavy-atom) | — |

The objective is the one deviation that is a judgement call rather than a budget
constraint. It is also *toward* the paper, not away from it: eq. 5 is the paper's primary
objective and eq. 9 is introduced as an approximation of it. The measurement is in
[Status](#status-what-is-verified). FAPE stays implemented and weight-configurable; the
hypothesis worth testing is that it is a refinement objective needing roughly-correct
positions first.

---

## 8. Status — what is verified

`pg/test_pipeline.py` — 41 checks, all passing: exact SE(3) equivariance, distogram
invariance and symmetry, padding invariance, Kabsch correctness/dtype, finite gradients,
bf16-autocast safety, FAPE zero for a perfect prediction, clamp gradient behaviour, real
items from all three manifests with physical Cα–Cα spacing (3.79–3.81 Å).

`pg/overfit.py` — 10 fixed real complexes, aligned RMSD (Å) against a null baseline that
predicts the noisy input unchanged. Same seed, same fixed evaluation draws.

| objective | t=0.1 | t=0.3 | t=0.5 | t=0.7 | t=0.9 |
|---|---|---|---|---|---|
| null baseline | 17.95 | 14.01 | 10.12 | 5.90 | 2.00 |
| FAPE only (paper weights) | 12.00 | 11.93 | 11.78 | 11.70 | 11.58 |
| **L_CFM only** | 10.74 | 7.65 | 5.10 | 3.01 | **1.43** |
| L_CFM + FAPE 0.5 | 11.63 | 11.24 | 10.52 | 10.23 | 9.81 |

A **flat row across t is the collapse signature**: the model ignores its input and emits a
constant structure. Only L_CFM produces the ordered, monotonically falling row a working
denoiser should give.

**Not verified:** that the model generates from noise. Low t is still ~10 Å — it denoises
well and has not been shown to generate. No stage has been trained to convergence.

Timing: 0.19–0.22 s/step at stage-1 size on one A100 ⇒ ~21 h for 40 k steps at accum 10.

---

## 9. Extending to metal ions

Measured on `101m_HEM` (myoglobin haem) — the representation problems are concrete:

```
Fe: degree 4, formal charge 0, hybridisation UNSPECIFIED
    Fe-NA/NB/NC/ND  all SINGLE,  1.93–2.06 A     <- dative bonds written as covalent
Fe sits 0.06 A out of the porphyrin plane
HIS93 NE2 at 2.20 A   <- the 5th coordination, crossing the ligand/protein boundary
nearest Ca: VAL68 6.18 A, HIS93 6.49 A
```

1. **The covalent channel is lying.** The CCD gives Fe–N as SINGLE with formal charge 0.
   Coordination needs its own pair channel with donor-atom typing (N/O/S/P/halide/**C** —
   metal–C must stay expressible, since that is exactly what Tier A tests).
2. **The fifth bond is not in the graph.** Ligand–residue pairs carry only an entity flag,
   so the most important contact in the site is unrepresentable.
3. **Cα tokens cannot reach it.** His93's Cα is 6.49 Å from Fe while its NE2 is 2.20 Å.
   Either give donors their own tokens, or regress the donor position in the residue's
   predicted local frame.
4. **Coordination is state, not a fixed graph.** Haem is 5-coordinate and ~0.4 Å domed when
   deoxy, 6-coordinate and near-planar when ligated. Since the protein is being *designed*,
   coordination cannot be an input — it should be an **output**: a head predicting
   metal→residue donor distances, supervised by `metal_protein_contacts` and
   `min_metal_protein_dist` from the manifest.
5. **Unused assets.** `ligands/tmqm.parquet` has 108 541 transition-metal complexes with
   xTB geometries — a far better source for metal coordination geometry than 10 k protein
   sites. `ligands/ccd_metal/HEM.sdf` gives the ideal conformer, so the model could predict
   a *deformation* rather than 43 coordinates from scratch.

**Data gotcha:** `Chem.MolFromMolFile` does not read SD data fields, only the connection
table, so the README's recommended loader silently discards `atom_names`
(`NA,NB,NC,ND,FE` for haem) — which is how donors are identified. Use
`Chem.SDMolSupplier(path, sanitize=False, removeHs=False)`. `data.load_ligand` has the same
issue and additionally rebuilds the mol through `RWMol`, which drops properties.

---

## 10. File map

| file | contents |
|---|---|
| `atomflow/geometry.py` | frames, Gram–Schmidt, Kabsch, centring |
| `atomflow/features.py` | token/pair featurisation, atom-frame triplets |
| `atomflow/data.py` | manifest datasets, parsing, npz cache, collate |
| `atomflow/model.py` | distance map, embedder, Evoformer, IPA, aux head |
| `atomflow/flow.py` | interpolation, L_CFM, FAPE, distogram, sampler |
| `atomflow/train.py` | training loop, stages, logging |
| `test_pipeline.py` | 41 correctness checks |
| `overfit.py` | the learning test, with a null baseline |
| `check_processed.py` | independent audit of `data/processed` |
| `inspect_heme.py` | what the data encodes for one metal site |
