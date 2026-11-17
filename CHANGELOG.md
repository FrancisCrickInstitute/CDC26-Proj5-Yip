# Changelog

Running record of changes to this repository. Newest first. Each entry says what
changed, why, and what was actually verified as opposed to assumed.

---

## 2026-11-12 — Degenerate frame handling in `make_mol_rigid`

**Files:** `AtomFlow_ICLR2026/AtomFlow/atomflow/gm/flow/utils.py`,
`.../gm/flow/flow.py`, `.../entity/molecule_processing.py`

Fixes silent rank-deficient frames for bare metal ions, single-atom fragments and
linear coordination units. Implemented and statically verified; **test suites not
yet run** (no numpy/torch/rdkit on the dev machine).

### The bug

`Rigid.from_3_points` (`openfold/utils/rigid_utils.py:1258,1262`) puts its epsilon
*inside* the square root:

```python
denom = torch.sqrt(sum((c * c for c in e0)) + eps)   # eps INSIDE
e0 = [c / denom for c in e0]
```

For three coincident points `e0 = p - p = 0`, so `denom = sqrt(0 + 1e-8) = 1e-4`
and the division gives `0 / 1e-4 = 0`. The result is a **zero rotation matrix**:
`det(R) = 0`, fully finite, no exception, no warning.

That matrix reaches `compute_fape` (`gm/flow/utils.py:200`), which calls
`pred_frames.invert()` — a plain transpose for rotation matrices
(`rigid_utils.py:279`). Transposing a singular matrix does not invert it:
`R = 0` so `Rᵀ = 0`, every point maps to the origin, both local position sets
become `0`, and `error_dist = sqrt(0 + eps) = 1e-4`.

So a degenerate token does not contribute nothing — it contributes a **near-perfect
FAPE score**. Since `compute_fape` averages over frames, every frameless metal ion
silently pulls the reported loss *down*. The gradient is equally silent:
`d/dx sqrt(x² + eps)` at `x = 0` is `0 / 1e-4 = 0`.

### Changes

**1. Geometric detection instead of index equality** (`utils.py`)

The previous guard tested `idx[0] == idx[1] == idx[2]`, catching only the explicit
sentinel. Genuinely **collinear but distinct** atoms — a linear M–C–N unit, a trans
L–M–L axis — have three different indices and an equally rank-deficient frame. Both
classes now fall to one test:

```python
v1 = frame_points[0] - frame_points[1]
v2 = frame_points[2] - frame_points[1]
cross = torch.cross(v1, v2, dim=-1)
degenerate = torch.linalg.vector_norm(cross, dim=-1) < 1e-6
```

**2. Sanitise the input, not the output** (`utils.py`)

`torch.where` backpropagates through *both* branches and multiplies the discarded
one by zero, so a non-finite value in the rejected branch poisons the gradient
(`0 * NaN = NaN`; [pytorch/pytorch#23395](https://github.com/pytorch/pytorch/issues/23395)).
Masking only the forward value is not enough. A well-conditioned orthogonal triple
is now substituted **before** the division:

```python
safe = degenerate[..., None]
origin = frame_points[1]
e_x = torch.zeros_like(origin); e_x[..., 0] = 1.0
e_y = torch.zeros_like(origin); e_y[..., 1] = 1.0
p0 = torch.where(safe, origin + e_x, frame_points[0])
p2 = torch.where(safe, origin + e_y, frame_points[2])
pseudo_rigid4x4 = Rigid.from_3_points(p0, origin, p2).to_tensor_4x4()
```

Same trap recorded in `pg` commit `702e40e`, which cost 1098 of 1100 parameters
their gradients: *"The diagonal **is** masked, but masking the FORWARD value does
not help — in backward, 0 times NaN is NaN."*

**3. Assertions** (`utils.py`, risk R5)

`isfinite` on the frames and `det == 1` on the rotations, both under `if __debug__`
so they cost nothing under `python -O`. The determinant check is indexed by the
applied mask, deliberately avoiding the `test_03` failure prazg documented, where
an assertion over *all* tokens trips on masked-out dummy protein tokens that
`make_mol_rigid` correctly leaves as zero matrices.

**4. Violation-score gate** (`flow.py`, the other half of R5)

`while violation > 20` evaluates `False` on NaN, so the retry gate reported success
on a structure it never checked. Now raises `FloatingPointError`.

**5. Sentinel kept as `[i,i,i]`** (`molecule_processing.py`, comment only)

The plan (WS-0.2) prefers `-1` so that forgetting to mask it fails loudly. The
principle is right; `-1` does not deliver it here. `make_complex_feature`
(`data_pipeline.py:160`) stores `entity_feat["fape_frame_idx"] + pos` when
concatenating entities, so with a 100-token protein followed by a ligand at
`pos = 100`, a `-1` becomes `99` — a **valid index into the preceding entity**. It
would gather a real token and build a plausible wrong frame: exactly the silent
failure being removed. A self-triple is invariant under a uniform offset.

Moot for correctness now, since the detector works on coordinates rather than
indices, but it is why the sentinel was not changed.

### Verified

- Epsilon-inside-sqrt confirmed against the vendored source and by executing the
  Gram-Schmidt arithmetic directly.
- All five degeneracy cases now give `det(R) = +1.000000` and finite, where the two
  degenerate classes previously gave `det(R) = 0`:

  | case | detected | det(R) |
  |---|---|---|
  | sentinel `[i,i,i]` (coincident) | yes | 1.000000 |
  | collinear distinct (linear M–C–N) | yes | 1.000000 |
  | collinear, negative direction | yes | 1.000000 |
  | valid tetrahedral-ish frame | no | 1.000000 |
  | valid, off-axis | no | 1.000000 |

- Threshold `1e-6` against real coordination geometry: with 2 Å bonds a 179.9999°
  unit gives `|v1 × v2| ≈ 7e-6` and is kept; only a perfectly linear 180.000° unit
  is rejected, and its frame genuinely is singular. In float32, coordinates around
  10 Å have an epsilon near 1e-6, so the threshold sits at the noise floor.
- All three files compile.

### Not verified

- **Test suites have not been run.** Run `sbatch pg/test_pipeline.sbatch` and the
  `infrastructure/tests/` suite on NEMO before building on this.
- No GPU inference; no claim about generated structure quality.

### Interactions checked

- `infrastructure/20_train_atomflow.py:91` refuses to train unless
  `'degenerate' in inspect.getsource(flow_utils.make_mol_rigid)`. The rewritten
  function still defines `degenerate`, so the guard passes. It is a source-text
  check — confirm on the first real run.
- `infrastructure/04_patch_metal_unblock.py` would otherwise re-inject the old,
  weaker guard: its `P3_OLD` needle is still present verbatim. It skips on
  `MARK = "PATCHED-METAL"`, which both edited files retain. **Do not remove those
  marker comments** without updating that script.

### Known limitation

`mol_mask` is reassigned **locally** inside `make_mol_rigid`. The caller's `is_mol`
is unchanged, so the masking does not propagate to `compute_backbone` or the
violation term in `flow.py:205`. Clearing the molecule mask makes the function fall
through to `rigids4x4`, so a degenerate token keeps the rotation it came in with.
Defensible — the incoming rotation beats an arbitrary identity — but less obviously
right for a bare metal ion, which has no meaningful orientation. Changing it means
altering the caller's mask, which affects the violation term and `compute_backbone`
too, so it is a separate decision.

---

## 2026-11-12 — Merge three feature branches onto `julius`

Three of the four outstanding branches merged with **zero conflicts**. The fourth,
`lectria-metal-extension`, was deliberately skipped.

| Merge | Branch | Lands in |
|---|---|---|
| `2d87c48` | `ruan-infrastructure` | `infrastructure/` + 7 lines in vendored AtomFlow |
| — | `prazg/atomflow-reimpl` | `pg/` |
| — | `origin/evaluation-metrics` | `evaluation/` |

**`prazg/atomflow-reimpl`** (63 files, ~14.7k lines) — a from-paper reimplementation
of AtomFlow, since the release is inference-only. Two-stage organometallic training:
weight surgery widening existing matrices with 20 spliced metal columns, Stage 1 on
tmQM isolated complexes, Stage 2 pocket co-diffusion with a tmQM co-mix that stops
Stage 1 drifting back to zero-init. `pg/ORGANOMETALLIC_PIPELINE.md` is the only
record of several measured constraints (batch size pinned to 1 by a tiling bug,
`max_steps` counting optimizer rather than forward steps, step-based checkpointing
because one epoch over 102k complexes never completes).

**`origin/evaluation-metrics`** (28 files, 3.3k lines) — self-contained
`atomflow_eval` package: validity, geometry, diversity, designability, affinity,
conformer, speed, alignment, reporting, CLI, with a full test suite. Touches nothing
else.

**`ruan-infrastructure`** (44 files, 4.8k lines) — four-module sweep pipeline
(m1 preprocess → m2 encode → m3 train → m4 test) communicating only through typed
contracts, so re-running one module does not invalidate the others. Adds an HTML
training report, ligand input-vs-output fidelity losses, an mmCIF ligand loader, and
an 18-dim metal descriptor block wired in zero-init.

### Why lectria was skipped

It was the only branch that conflicted, and only against `ruan-infrastructure`, never
against `julius`. Both had independently patched the same two bugs in four vendored
AtomFlow files. Skipping it removed the conflict entirely.

What was given up: a pure-torch softmax attention fallback (lectria's
`attention_core.py` is strictly better than ruan's — it runs without the compiled CUDA
kernel rather than merely not crashing on import), a separate metal adapter module,
and geometric collinearity detection for degenerate frames. That last one was ported
independently in the entry above.

### Verified

- All 161 merged Python files parse.
- No module-name collisions between `pg/`, `infrastructure/` and `evaluation/`.
- The vendored AtomFlow patches are internally consistent: the `[i,i,i]` sentinel
  emitted in `molecule_processing.py` is the one `make_mol_rigid` detects.

### Not verified

- Test suites not run (no scientific Python locally).

### Note

Six `.pyc` files are tracked under
`AtomFlow_ICLR2026/AtomFlow/atomflow/entity/__pycache__/`. They predate this work
(commit `1235157`, the original AtomFlow install) and `__pycache__` is not ignored
anywhere. Left alone as out of scope.
