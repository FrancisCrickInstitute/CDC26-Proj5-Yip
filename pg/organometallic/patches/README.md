# Patches to the organometallic AtomFlow archive

Five patches against `CDC26-Proj5-Yip-organometallic.zip` (extracted at
`pg/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow`). Apply with
`patch -p0 < <name>.patch` from that directory. Each file's pre-patch copy is kept
alongside it as `<file>.py.bak`.

The archive is NOT committed here: it carries a 23 MB `checkpoint/atomflow.pt`, and the
repo already tracks a copy of AtomFlow at `AtomFlow_ICLR2026/`. Only the diffs are kept,
so they stay reviewable and do not collide with the parallel metal work on
`ruan-infrastructure` (62947e7, an 18-dim metal descriptor in the same `gm/flow/utils.py`)
or on `lectria-metal-extension` (34b9f64).

## Environment compatibility (restore intended behaviour)

| patch | problem |
|---|---|
| `attention_core` | `import_module("attn_core_inplace_cuda")` at module scope, unguarded. The OpenFold CUDA extension is not built in this env, so importing the package failed outright -- for a kernel used at ONE call site behind `use_memory_efficient_kernel`, which is off by default and force-disabled under fp16. Now guarded; the pure-torch path is unaffected. |
| `structure_module` | The same unguarded import, second occurrence. Its call site is inside `if(inplace_safe):`, which has a pure-torch `else`. |
| `conformer_engine` | RDKit 2026.09 moved `DoTriangleSmoothing` from `rdkit.Chem.rdDistGeom` to `rdkit.DistanceGeometry`. Unpatched, the whole SMILES -> 3D embedding path raises AttributeError, which is what made 6 of the parity suite's benchmark ligands (SF4, FES, HEM, HEC, CLA, B12) error out. Rebound so both layouts work. |

## Numerics (these CHANGE loss computation -- read before trusting)

Both fix the same defect: **the loss VALUE was finite while its GRADIENT was NaN**, so
`train_organometallic.py` could not take a single training step and nothing warned about
it. Measured: 1098 of 1100 parameters received non-finite gradients, on BOTH ligand-only
tmQM input and a real protein+ligand record loaded through the shipped
`OrganometallicComplexDataset`. Per-term isolation put it entirely in `smoothlddt`;
`fape`, `coord_fape`, `distogram` and `violation` were all clean.

| patch | fix |
|---|---|
| `flow` | **Root cause.** `smoothlddt_loss` was fed `Rigid.from_tensor_4x4(...).to_tensor_7()`, and the rotation-matrix -> quaternion conversion (`rot_to_quat`) has non-finite gradients for some rotations. `smoothlddt` is the only loss term taking the quaternion form -- `fape` consumes the 4x4 directly, which is why only this term failed. The loss reads only `[..., 4:]`, the translations, so the quaternion round-trip was never needed: translations now come straight from the 4x4. |
| `utils` | Secondary. `torch.linalg.norm` has a 0/0 gradient where its input is exactly zero, and the diagonal of that difference matrix is identically zero. The diagonal IS masked, but masking the FORWARD value does not help: in backward `0 * NaN = NaN`. Replaced with `sqrt(sum of squares + 1e-12)`, finite everywhere, forward value shifted by ~1e-6 A on the masked diagonal only. |

After both: zero non-finite gradients on both data types, and the Stage 1 freeze check
passes (only the 4 new organometallic column slices move; every protein-learned weight
stays bit-identical).

Note that the base config (`app.build_default_config`) ships every loss weight at 0.0,
including `smoothlddt`. It is `build_base_config()` in `train_organometallic.py` that
enables it at 0.5 -- so this defect was only ever reachable through the fine-tuning script.
