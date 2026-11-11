# Plan: extending AtomFlow to ligands containing metal ions

**Status:** draft for hackathon kick-off.
**Scope:** `AtomFlow/` as shipped (inference-only release + `checkpoint/atomflow.pt`, 1099 tensors, 23 MB).
**Basis:** every claim in §2 and §3 was checked against the source or reproduced by running AtomFlow's own
molecule pipeline on real PDB chemical-component SMILES. See Appendix B for the evidence log and
Appendix A to reproduce.

---

## 0. TL;DR

Metal ions break AtomFlow in three places *before* any modelling question arises, and all three are
small, well-localised code fixes (§4, WS-0). The real problem is deeper and is not a crash:

> **AtomFlow's network never sees which chemical element a ligand atom is.**
> `enable_sequence: False` in the shipped config means the token-type one-hot is dropped from the
> feature embedder; the only per-atom chemistry reaching the model is an 80-dim RDKit descriptor block
> in which **Zn²⁺, Mg²⁺ and Ca²⁺ are bit-identical**. A metal ion is, to the current model, an
> uncharacterised point with no bonds.

So "supporting metals" is really two jobs: (a) stop the data pipeline crashing, and (b) create a
representation in which a metal is distinguishable from a lone carbon and in which a *non-covalent
coordination bond* can be expressed at all — including, critically, between a **protein residue and the
metal**, which the current feature assembly cannot represent in any form (it writes only
block-diagonal pair features).

Recommended hackathon shape: finish WS-0 on day 1 morning, get a **baseline measurement** (WS-3) before
touching the model, then do WS-1/WS-2 as feature-space changes with zero-initialised weight surgery so
the released checkpoint keeps working unchanged. Treat fine-tuning (WS-4) as a stretch goal — the repo
ships **no training loop at all**.

---

## 1. Goal and success criteria

State the target tier explicitly before coding; they have very different costs.

| Tier | Definition | Cost | Verdict |
|---|---|---|---|
| **T0 — Doesn't crash** | Any metal-containing SMILES/SDF produces a structure without an exception, with honest errors when it cannot | hours | **Must do.** Required by every later tier |
| **T1 — Metal is represented** | The metal's element identity, charge and coordination preferences are inputs the network can see; a coordination bond has a distinct feature channel | 1 day | **Target.** Verifiable without retraining via parity tests + geometry metrics |
| **T2 — Metal site is plausible** | Generated binders place the expected number and type of donor atoms at 1.9–2.3 Å with sane coordination geometry | 2+ days, needs fine-tuning | **Stretch.** Depends on WS-4 |
| **T3 — Metal site is correct** | Recovers known sites (carbonic anhydrase Zn, zinc fingers, Mg–ATP) at competitive rates | beyond a hackathon | Out of scope; do not claim it |

**Definition of done for the hackathon:** T0 + T1 shipped and measured, with a documented T2 attempt and
an honest statement of what the frozen checkpoint can and cannot do.

---

## 2. How AtomFlow represents a ligand today

Read this before proposing changes — several "obvious" fixes are already done, and several
"obviously fine" things are not.

### 2.1 What already works in our favour

- **The token vocabulary already covers every element.** `molecule_constants.py:7` defines
  `*1 … *118` plus `*UNKMolAtom`; `entity_constants.py` concatenates these onto the 21 protein
  residue names for 140 token types. Zn is `*30` → index 50, Fe is `*26` → index 46. 79 of the 119
  molecule token slots are metals. **No vocabulary work is needed.**
- **Single-atom tokens are already a handled case** in the ground-truth frame builder:
  `data_transforms.py:852` assigns an identity rotation wherever `single_atom_mask` is set, and every
  molecule token is in that mask (`entity_default_rigid_groups["molecule"]` has one atom). This is the
  precedent to copy for isolated ions, not a problem to solve from scratch.
- **The model is small** — ~5.8 M parameters, 23 MB. Fine-tuning is computationally cheap *if* a
  training loop exists.
- **Not every metal ligand breaks.** `SF4` (Fe₄S₄), `FES` (Fe₂S₂), `MOS` and cisplatin pass the whole
  molecule pipeline today, because their metal–ligand links are encoded as ordinary single bonds. This
  gives us a working wedge to test against.

### 2.2 The representation gaps

1. **Element identity is not an input.** `app.py` sets `enable_sequence: False`, so
   `FeatureEmbedder.forward` (`model/denoise.py:111-139`) builds
   `seq_feat = [t_emb(64) ‖ extra_feat(80) ‖ entity_type(2) ‖ fixed_mask(1)]` = **147** and omits the
   140-dim token-type one-hot. Confirmed in the checkpoint: `linear_seq_z_i.weight` is `[128, 147]` and
   `linear_seq_s.weight` is `[256, 147]`. The element index is used only for PDB output and for
   atom14/rigid-group bookkeeping — it never reaches a weight matrix.
2. **The surviving per-atom chemistry cannot separate metals.** `mol_extra_featurizer` emits RDKit
   descriptors (chirality, degree, formal charge, implicit valence, nH, radical e⁻, hybridisation,
   aromaticity, ring membership). For a bare ion only 15 of 80 bits fire; the seven common divalent
   ions collapse to **5 distinct vectors**, with Zn²⁺/Mg²⁺/Ca²⁺ **identical**. The separation that does
   exist comes from RDKit's *guesses* (radical-electron count, hybridisation = `misc`), not chemistry.
3. **There is no coordination bond type.** `bond_types` (`molecule_constants.py:49`) has exactly five
   entries and `linear_pair_z.weight` is `[128, 5]`. RDKit's `DATIVE` — how the PDB encodes
   metal–organic links for HEM, HEC, CLA, B12 — has no slot, and the lookup at
   `molecule_processing.py:102` is a bare `dict[...]`, so it raises `KeyError`.
4. **No protein↔ligand pair features exist at all.** `make_complex_feature`
   (`data_pipeline.py:152-162`) writes `pair_feat` and `edges` only into the diagonal block of each
   entity. A metal site is by definition a protein-residue↔metal relationship, and there is currently
   no tensor slot in which to state one. The arrays are already full-complex sized
   `[N_tok, N_tok, ·]`, so this is an assembly gap, not a shape gap.
5. **Every ligand atom has the same 1.5 Å van der Waals radius** (`molecule_constants.py:54`), looked up
   from the *first character of the atom-type name*, which is `*MolAtom` for all of them. With
   `clash_overlap_tolerance: 0.5` the clash term pushes protein donors out to **2.52–2.55 Å** from any
   ligand atom, whereas real M–N/O coordination is **1.9–2.3 Å**. Correct metal coordination is
   penalised as a steric clash by 0.3–0.6 Å.
6. **The ligand conformer is co-generated, not conditioned.** `sample()` (`gm/flow/flow.py:117-122`)
   resets `diffused_mask` to all ones, so `fixed_mask` is zero everywhere and the input ligand
   coordinates are overwritten by the flow. The RDKit conformer is needed only to *populate*
   `all_atom_positions` so features can be built. **Consequence:** a merely valid conformer unblocks
   inference (cheap), but handing the model a perfect metal geometry is not a usable strategy —
   geometry has to come from features and losses. *(Read from the sampling loop; not yet confirmed on
   GPU — see R11.)*
7. **The repo is inference-only.** No `training_step`, `configure_optimizers` or `Trainer` outside
   vendored OpenFold; `learning_rate: 0.0` and every loss weight `0.0` in the shipped config; the data
   module paths are `'xxx'`. The loss *functions* exist (`gm/flow/utils.py`: FAPE, distogram, MSE,
   smooth-lDDT, violation) but the loop, dataset and data index do not.
8. **The `enable_ligand_hint` conditioning path is untrained** — the checkpoint contains no
   `ligand_hint_embedder` tensors. It is a hook, not a free feature.

---

## 3. Verified failure taxonomy

AtomFlow's own molecule pipeline, run on PDB chemical-component SMILES (Appendix A reproduces this):

| Ligand | Parse | 3D embed | `mol_pair_featurizer` | `mol_make_fape_frame_idx` |
|---|---|---|---|---|
| ZN, MG, CA, FE, FE2, MN, CU, NI (bare ions) | ok | ok | ok | **IndexError** |
| ATP + `.[Mg+2]`, `[Zn+2].[OH2].[OH2]` (multi-fragment) | ok | ok | ok | **IndexError** |
| HEM, HEC (haem b / haem c) | ok | **EmbedMolecule → −1** | **KeyError: DATIVE** | ok |
| CLA (chlorophyll a), B12 (cobalamin) | ok | ok (UFF rc=1) | **KeyError: DATIVE** | ok |
| SF4, FES, MOS, cisplatin | ok | ok | ok | ok |

**F1 — `IndexError` on monoatomic / disconnected species.** `mol_make_fape_frame_idx`
(`molecule_processing.py:142`) indexes `paths[0]` where `paths` is empty for any atom with fewer than
two graph-reachable neighbours. Every bare metal ion hits this, as does every multi-fragment SMILES —
which is exactly how Mg–ATP, Zn–aqua and most physiological metal ligands are written.

**F2 — `KeyError: BondType.DATIVE`.** The PDB encodes metal–organic links as dative bonds for precisely
the biologically interesting cofactors. Note the inconsistency: HEM/CLA/B12 use `DATIVE`, SF4/FES/cisplatin
use plain `SINGLE`, bare ions have no bonds at all. **Input bond blocks cannot be trusted to mark
coordination** (see R7).

**F3 — conformer generation fails.** ETKDG returns −1 for HEM and HEC even with `useRandomCoords=True`
(macrocycle + four dative N→Fe). `UFFHasAllMoleculeParams` is `False` for Zn, Ca, Fe, Cu and Ni
complexes, so when UFF *does* run it is optimising with missing parameters.

**F4 — failures surface unreadably.** `data_pipeline.py:291` catches the molecule exception, does
`print(e); pass`, returns `None`, and the Gradio user sees a downstream `NoneType` error from
`make_complex_feature`. Every bug above currently looks like the same opaque failure.

---

## 4. Workstreams

### WS-0 — Unblock the pipeline (half a day, do first, no modelling decisions)

Each item is a small localised change; none alters any tensor dimension, so **the released checkpoint
stays valid**.

1. **Bond-type map** — `molecule_constants.py:49`. Add `DATIVE`, `DATIVEONE`, `DATIVER`, `ZERO`,
   `HYDROGEN` etc. and change `molecule_processing.py:102` to `bond_types.get(bt, 0)` so no future RDKit
   bond type can raise. *Short term map them onto slot 0 (`UNSPECIFIED`) to keep `pair_dim = 5`*; WS-2
   promotes coordination to its own channel. Verified: this alone fixes HEM, HEC, CLA, B12.
2. **Frame fallback for frameless atoms** — `molecule_processing.py:142`. Emit a sentinel (e.g. `-1`) for
   atoms with no valid neighbour triple and extend the mask at `gm/flow/utils.py:776` so
   `make_mol_rigid` leaves those tokens alone, letting them keep the identity rotation that
   `data_transforms.py:852` already assigns to single-atom tokens.
   **Do not emit `[i,i,i]`.** `Rigid.from_3_points` puts its epsilon *inside* the square root
   (`openfold/utils/rigid_utils.py`), so coincident points yield a **zero rotation matrix**, not a NaN
   and not an error — a silently rank-deficient frame that propagates into every FAPE/violation term.
3. **Conformer source** — `molecule_processing.py:31-37`, in priority order, with no silent fall-through:
   (a) if the ligand is a PDB CCD code, use the **ideal SDF** from the CCD —
   verified clean coordination geometry: HEM Fe–N 2.06 Å, CLA Mg–N 2.07–2.17 Å, B12 Co–N 1.93 Å;
   (b) else ETKDG with `useRandomCoords=True, maxAttempts≥50` (fixes CLA, B12);
   (c) else cut metal–donor bonds, embed the organic scaffold, re-place the metal at the donor
   centroid — makes HEM/HEC embeddable but **distorts the macrocycle** (donor–centroid spread
   1.66–3.59 Å vs ~2.0 expected), so flag any structure built this way;
   (d) **skip UFF whenever a metal is present** rather than optimising with absent parameters.
4. **Honest errors** — `data_pipeline.py:291`: re-raise with ligand id and failing stage.
5. **Device flag** — `app.py` hardcodes `cuda:0`; add `--device` so the data path can be debugged on
   CPU/MPS while the GPU box is busy. (Only the data path; sampling still needs CUDA.)

**Exit test:** all 22 ligands in Appendix A reach a built feature dict, and the failures that remain
(HEM/HEC via route (c)) are explicitly flagged rather than silent.

### WS-1 — Make the metal chemically identifiable

The central modelling change. Two routes:

- **Route A — enable `enable_sequence`.** Adds the 140-dim token one-hot; `seq_dim` 147 → 287. Maximal
  information, but 79 metal slots will be ~0-shot each, and it triples the input width of three
  matrices.
- **Route B (recommended) — append a compact metal descriptor block to `extra_feat`.** ~12–20 dims of
  real chemistry: `is_metal`, group, period, oxidation state, d-electron count, ionic radius, preferred
  coordination number, HSAB hardness, `is_coordinating`. This *generalises across metals* instead of
  memorising each one — important when training data realistically covers ~10 of them. Pairs naturally
  with adding **`"metal"` as a third `entity_type`** (`entity_constants.py:7`), a one-dimension change
  that lets every downstream mask treat metals separately.

**Both routes are checkpoint-safe via zero-initialised weight surgery** — see R1. Expand the affected
weight matrices along the *input* dimension with zero columns, so day-0 outputs are bit-identical to
the released model and the new inputs only matter after fine-tuning. Ship a parity test that asserts
this.

### WS-2 — Let coordination geometry be expressed

1. **Sixth pair-feature channel, `coordination`** (`pair_feat_num` 5 → 6, `linear_pair_z` `[128,5]` →
   `[128,6]` with the new column zeroed).
2. **Metal-aware bond perception.** Because input bond blocks are inconsistent (R7/F2), derive
   coordination edges from element + distance (metal within ~2.6 Å of N/O/S/Cl/P) rather than trusting
   the file. One function, reused by the loader and the evaluator.
3. **Fill the off-diagonal protein↔ligand blocks** in `make_complex_feature`. This is simultaneously
   the fix for §2.2(4) and the natural **user-facing feature**: "design a binder that coordinates this
   Zn with 3 His + 1 Cys" becomes a pair-feature constraint. Highest-value demo item if time allows.
4. **Per-element radii.** Extend `van_der_waals_radius` to real ionic/covalent radii and change the
   lookup at `gm/flow/flow.py:232` from `atom_types` first-character to a `token_type`-based lookup,
   since every ligand atom is currently named `*MolAtom`.
5. **Coordination restraint replaces clash** for metal–donor pairs: flat-bottom 1.9–2.3 Å instead of the
   2.52–2.55 Å exclusion. Without this, the violation term actively fights every correct metal site.

### WS-3 — Evaluation (start before WS-1, not after)

Run the *unmodified* checkpoint on bare ions and on SF4/cisplatin (which already pass) to get a baseline
before changing anything — otherwise there is nothing to attribute improvements to.

Metrics, all computed from the output PDB:
- number and element of protein donor atoms within 2.6 Å of each metal;
- realised coordination number vs. the element's preferred value;
- coordination-geometry angle RMSD against the ideal tetrahedron/octahedron;
- donor residue identity distribution (His/Cys/Asp/Glu enrichment vs. background);
- clash/violation score with and without the WS-2 radius fix;
- recovery on a small held-out set of real sites (carbonic anhydrase Zn, a zinc finger, Mg–ATP kinase).

### WS-4 — Data and fine-tuning (stretch; time-box hard)

Only start if WS-0 to WS-3 are done. Expect the cost to sit in the harness and the data, not the model.
Build: a metalloprotein subset from the PDB (filter on metal-containing CCD codes, cluster at 30 %
sequence identity, hold out by cluster), then a training loop reusing `gm/flow/utils.py` losses and the
loss weights already scaffolded in the config. **Keep a frozen-checkpoint demo path alive at all
times** so a failed fine-tune cannot sink the deliverable.

---

## 5. Risk register

| # | Risk | Impact | Mitigation |
|---|---|---|---|
| **R1** | **Any feature-dimension change invalidates the released checkpoint.** `app.py` loads with `strict=True`; `linear_pair_z` is `[128,5]` and `linear_seq_*` are `[·,147]` | Fatal to the demo | **Zero-initialised weight surgery**: expand the state-dict tensors along the input dim with zero columns, keep `strict=True`, and ship a parity test asserting bit-identical day-0 output on a fixed seed. New inputs are then inert until fine-tuned. Never use `strict=False` without printing and reviewing the missing/unexpected key list |
| **R2** | **No training loop ships with the repo.** Any learned improvement requires writing one from scratch | Kills T2/T3 if discovered late | Prefer feature-side and loss-side fixes that work with frozen weights. If fine-tuning, assume ~60 % of effort goes to loop + data. Decide on day 1, not day 2 |
| **R3** | **The checkpoint has likely never seen a metal.** Perfect features may still yield nonsense | Expectation mismatch | Measure the baseline first (WS-3). Consider post-hoc geometry refinement of the metal shell as the demo deliverable if generation stays poor |
| **R4** | ETKDG cannot embed metallo-macrocycles (HEM, HEC) | Blocks the most interesting ligands | CCD ideal coordinates (verified correct); bond-cut fallback with a distortion flag |
| **R5** | **Degenerate frames fail silently.** Coincident-point frames give a zero rotation, not an error; and a NaN violation score makes `while violation > 20` (`flow.py:103`) evaluate False, so the quality gate silently passes | Wrong results that look fine | Mask frameless tokens out of `make_mol_rigid`; add explicit `assert torch.isfinite(...)` on the violation score and on frame determinants |
| **R6** | The clash term penalises correct coordination by 0.3–0.6 Å | Model pushes donors away from the metal | Per-element radii + flat-bottom coordination restraint (WS-2.4/2.5) |
| **R7** | **"Bond" is not a reliable signal for coordination.** PDB encodes it as DATIVE (HEM), SINGLE (SF4, cisplatin) or nothing (bare ions) | Inconsistent training/inference signal | Canonicalise with a single element+distance perception function; never trust the input bond block for metal links |
| **R8** | RDKit chemistry on metals is unreliable: sanitisation is fragile, Gasteiger charges are meaningless, UFF parameters are missing, hybridisation/radical counts are guesses | Silent feature corruption | Branch the loader on `is_metal`; skip charge and UFF steps; never let an RDKit guess become a model feature (this is exactly what currently distinguishes Cu²⁺ from Zn²⁺) |
| **R9** | Scope creep across four workstreams in a hackathon | Nothing finishes | Tier gates (§1). WS-0 must be merged before anyone starts WS-1 |
| **R10** | Ground truth is biased: PDB metal sites are overwhelmingly Zn/Mg/Fe/Ca | Over-claiming generality | Scope to Zn, Mg, Fe, Ca, Mn; report per-metal counts next to every metric; make no claims for unseen metals |
| **R11** | §2.2(6) (ligand coordinates unused at inference) is read from code, not confirmed on GPU | Could invalidate the WS-0 conformer shortcut | Confirm empirically in the first GPU run: feed two different conformers of the same ligand with a fixed seed and compare outputs |
| **R12** | One GPU box, `cuda:0` hardcoded, serialised debugging | Idle team | WS-0 and WS-3 metric code need no GPU; add the `--device` flag early and split data-path work from sampling work |

---

## 6. Decisions needed before coding

1. **Target tier** (§1) — T1 or T2? Determines whether WS-4 starts at all.
2. **Route A or Route B** for WS-1 (full one-hot vs. compact chemical descriptors).
3. **Is a metal its own `entity_type`**, or just a molecule atom with better features? Affects every
   mask in the pipeline; cheap now, expensive later.
4. **Which metals are in scope** — recommend Zn, Mg, Fe, Ca, Mn.
5. **Do we accept CCD-code input** (not just SMILES) in the UI? It is the cleanest path to correct
   cofactor geometry and a small Gradio change.

---

## 7. Suggested division of labour

Four parallel tracks after WS-0 is merged:

1. **Pipeline** (WS-0, then WS-2.2 bond perception) — no GPU needed.
2. **Features/model** (WS-1, WS-2.1/2.3, weight surgery + parity test) — needs GPU for validation only.
3. **Metrics** (WS-3, plus the held-out reference set) — no GPU; start immediately, independent of
   everything else.
4. **Data** (WS-4 curation) — starts only once tracks 1–3 are green.

---

## Appendix A — Reproducing the failure taxonomy

No GPU required; `rdkit`, `networkx`, `numpy`, `dm-tree` suffice. `entity/entity.py` imports `torch`
only at module scope, so a stub lets the data path be probed without it.

```python
import sys, types
sys.path.insert(0, "AtomFlow/atomflow")
sys.modules.setdefault("torch", types.ModuleType("torch"))   # entity/entity.py imports torch at module scope
from rdkit import Chem
from entity import molecule_processing as mp

for smi in ["[Zn+2]",                                   # F1: IndexError
            "Cc1c2n3c(c1CCC(=O)O)C=C4C(=C(C5=[N]4[Fe]36[N]7=C(C=C8N6C(=C5)C(=C8C)C=C)"
            "C(=C(C7=C2)C)C=C)C)CCC(=O)O"]:             # F2: KeyError DATIVE / F3: embed -1
    mol = Chem.MolFromSmiles(smi)
    for stage, fn in [("pair_feat", mp.mol_pair_featurizer), ("frames", mp.mol_make_fape_frame_idx)]:
        try:    fn(mol); print(stage, "ok")
        except Exception as e: print(stage, "FAIL", type(e).__name__, e)
```

Reference SMILES for 18 metal-containing PDB components are cached in `pdb_metal_ligands.json`
(repo root; fetched from the RCSB chemical-component API — safe to delete and regenerate).

## Appendix B — Evidence log

Checkpoint tensor shapes, read directly from `checkpoint/atomflow.pt`:

| Tensor | Shape | Implication |
|---|---|---|
| `model.feature_embedder.linear_pair_z.weight` | `[128, 5]` | Exactly five bond types; no coordination channel |
| `model.feature_embedder.linear_seq_z_i.weight` | `[128, 147]` | 147 = 64 `t_emb` + 80 `extra_feat` + 2 `entity_type` + 1 `fixed_mask`; **no token-type one-hot** |
| `model.feature_embedder.linear_seq_s.weight` | `[256, 147]` | Same, confirming `enable_sequence: False` |
| `model.feature_embedder.linear_relpos.weight` | `[128, 65]` | `2·relpos_k + 1`, `relpos_k = 32` |
| `*ligand_hint_embedder*` | **absent** | The `enable_ligand_hint` path is untrained |

Measured facts:

- `token_type_num = 140` (21 protein + 119 molecule); `extra_feat_num = 80`; `pair_feat_num = 5`;
  `atom_type_num = 38` with `*MolAtom` at index 37.
- 79 of the 119 molecule token slots correspond to metal elements.
- Bare divalent ions activate 15 of 80 `extra_feat` bits; Zn²⁺/Mg²⁺/Ca²⁺ are identical; the seven
  common divalent ions give 5 distinct vectors, differing only in `radical_e` and `hybridization`.
- Clash thresholds with `clash_overlap_tolerance = 0.5`: metal–N 2.55 Å, metal–O 2.52 Å, metal–S 2.80 Å,
  against true coordination distances of 1.9–2.3 Å.
- CCD ideal coordinates give correct geometry: HEM Fe–N 2.06 Å ×4; HEC Fe–N 2.09 Å ×4;
  CLA Mg–N 2.07–2.17 Å; B12 Co–N 1.93–1.94 Å; SF4 Fe–S 2.27–2.28 Å.
- Fixes validated in isolation: extending `bond_types` with `DATIVE` clears F2 for HEM/HEC/CLA/B12;
  a non-self-referential frame fallback clears F1 for all bare ions and multi-fragment SMILES;
  `useRandomCoords=True` clears F3 for CLA and B12 but **not** HEM/HEC.

*Not assessed:* no GPU inference was run (this machine has none and `app.py` targets `cuda:0`), so no
claim is made here about generated structure quality — only about the data path, the feature
dimensions and the checkpoint contents.
