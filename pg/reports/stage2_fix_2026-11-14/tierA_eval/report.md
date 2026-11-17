# Tier A zero-shot evaluation (denoising losses)

- baseline: **base**; models: base, stage1_sel, stage2_s750, stage2_orig, stage2_fix
- t grid [0.1, 0.3, 0.5, 0.7, 0.9], 2 noise draws per (site, t), seed 2026; identical noisy inputs for every model, no self-conditioning
- sites evaluated by every model: 122; dropped (failed in ≥1 model): 0

All metrics are losses (lower = better). Cells: cluster-mean value; Δ = model − baseline with 95 % cluster-bootstrap CI. ✓ = CI entirely below 0 (better), ✗ = entirely above 0 (worse).

**Pre-specified primary result:** split=test, metrics `loss` and `coord_restraint`.

> **Read the primary result together with S1–S3.** A separate t-sweep found this model's steric `violation` inverts with noise level, and that the summed loss weights `coord_restraint` (1.5) thirty times above `violation` (0.05) — so a large coordination gain can hide a steric failure. The primary metrics below are registered and unchanged; they cannot detect that by construction.

- `base`: /nemo/project/proj-datachallenge/2026/proj5-yip/pg/organometallic/CDC26-Proj5-Yip-main/AtomFlow_ICLR2026/AtomFlow/checkpoint/atomflow.pt (raw upstream checkpoint via weight surgery (new columns zero))
- `stage1_sel`: /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt (organometallic-shaped state dict)
- `stage2_s750`: /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2/stage2-step=000750.ckpt (lightning ckpt (global_step=750))
- `stage2_orig`: /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2/stage2-step=002750.ckpt (lightning ckpt (global_step=2750))
- `stage2_fix`: /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2_fix/stage2-step=002750.ckpt (lightning ckpt (global_step=2750))

## split = test (111 sites, 25 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 6.187 | 1.857 | 0.542 | 1.763 | 2.019 | 0.596 | 10.222 |
| stage1_sel | 6.186<br>Δ -0.001 [-0.040, +0.043] | 1.861<br>Δ +0.004 [+0.002, +0.006] ✗ | 0.546<br>Δ +0.004 [-0.001, +0.010] | 1.756<br>Δ -0.007 [-0.035, +0.023] | 2.025<br>Δ +0.006 [+0.002, +0.010] ✗ | 0.597<br>Δ +0.001 [+0.001, +0.002] ✗ | 10.247<br>Δ +0.024 [-0.023, +0.081] |
| stage2_s750 | 4.173<br>Δ -2.014 [-3.473, -0.788] ✓ | 1.842<br>Δ -0.015 [-0.037, +0.008] | 0.533<br>Δ -0.009 [-0.023, +0.004] | 0.306<br>Δ -1.457 [-2.411, -0.636] ✓ | 2.009<br>Δ -0.010 [-0.029, +0.012] | 0.724<br>Δ +0.128 [+0.119, +0.137] ✗ | 12.829<br>Δ +2.607 [+2.072, +3.221] ✗ |
| stage2_orig | 3.893<br>Δ -2.294 [-3.695, -1.000] ✓ | 1.847<br>Δ -0.010 [-0.035, +0.019] | 0.524<br>Δ -0.018 [-0.033, -0.005] ✓ | 0.257<br>Δ -1.506 [-2.406, -0.660] ✓ | 1.971<br>Δ -0.048 [-0.070, -0.026] ✓ | 0.652<br>Δ +0.056 [+0.048, +0.064] ✗ | 9.608<br>Δ -0.614 [-1.164, -0.028] ✓ |
| stage2_fix | 4.289<br>Δ -1.898 [-2.952, -0.937] ✓ | 1.991<br>Δ +0.134 [+0.099, +0.174] ✗ | 0.532<br>Δ -0.009 [-0.027, +0.005] | 0.649<br>Δ -1.114 [-1.819, -0.490] ✓ | 1.974<br>Δ -0.045 [-0.070, -0.020] ✓ | 0.651<br>Δ +0.055 [+0.047, +0.064] ✗ | 2.817<br>Δ -7.405 [-7.916, -6.895] ✓ |

### By noise level t (descriptive)

**t = 0.1**

| model | loss | coord_restraint |
|---|---|---|
| base | 2.164 | 0.488 |
| stage1_sel | 2.167<br>Δ +0.003 [-0.037, +0.038] | 0.480<br>Δ -0.009 [-0.035, +0.014] |
| stage2_s750 | 1.851<br>Δ -0.313 [-0.801, +0.058] | 0.126<br>Δ -0.362 [-0.680, -0.119] ✓ |
| stage2_orig | 1.616<br>Δ -0.548 [-1.007, -0.170] ✓ | 0.120<br>Δ -0.368 [-0.681, -0.123] ✓ |
| stage2_fix | 1.690<br>Δ -0.474 [-0.982, -0.092] ✓ | 0.134<br>Δ -0.354 [-0.689, -0.114] ✓ |

**t = 0.3**

| model | loss | coord_restraint |
|---|---|---|
| base | 4.103 | 0.860 |
| stage1_sel | 4.116<br>Δ +0.012 [-0.039, +0.070] | 0.860<br>Δ +0.000 [-0.033, +0.040] |
| stage2_s750 | 3.167<br>Δ -0.937 [-1.599, -0.353] ✓ | 0.258<br>Δ -0.602 [-1.038, -0.214] ✓ |
| stage2_orig | 2.844<br>Δ -1.260 [-1.988, -0.608] ✓ | 0.180<br>Δ -0.680 [-1.166, -0.257] ✓ |
| stage2_fix | 2.936<br>Δ -1.167 [-1.871, -0.557] ✓ | 0.242<br>Δ -0.618 [-1.078, -0.228] ✓ |

**t = 0.5**

| model | loss | coord_restraint |
|---|---|---|
| base | 6.663 | 1.921 |
| stage1_sel | 6.556<br>Δ -0.106 [-0.264, +0.023] | 1.850<br>Δ -0.072 [-0.180, +0.013] |
| stage2_s750 | 4.499<br>Δ -2.164 [-3.703, -0.820] ✓ | 0.466<br>Δ -1.455 [-2.498, -0.559] ✓ |
| stage2_orig | 4.275<br>Δ -2.388 [-4.032, -0.962] ✓ | 0.438<br>Δ -1.483 [-2.623, -0.546] ✓ |
| stage2_fix | 4.627<br>Δ -2.036 [-3.415, -0.854] ✓ | 0.740<br>Δ -1.181 [-2.121, -0.415] ✓ |

**t = 0.7**

| model | loss | coord_restraint |
|---|---|---|
| base | 7.885 | 2.201 |
| stage1_sel | 8.013<br>Δ +0.128 [-0.087, +0.471] | 2.283<br>Δ +0.082 [-0.065, +0.322] |
| stage2_s750 | 5.226<br>Δ -2.660 [-4.470, -1.036] ✓ | 0.286<br>Δ -1.915 [-3.148, -0.799] ✓ |
| stage2_orig | 4.945<br>Δ -2.940 [-4.733, -1.264] ✓ | 0.252<br>Δ -1.948 [-3.227, -0.810] ✓ |
| stage2_fix | 5.561<br>Δ -2.324 [-3.645, -1.131] ✓ | 0.840<br>Δ -1.360 [-2.277, -0.583] ✓ |

**t = 0.9**

| model | loss | coord_restraint |
|---|---|---|
| base | 10.119 | 3.345 |
| stage1_sel | 10.079<br>Δ -0.041 [-0.139, +0.044] | 3.309<br>Δ -0.036 [-0.099, +0.016] |
| stage2_s750 | 6.125<br>Δ -3.995 [-6.700, -1.563] ✓ | 0.393<br>Δ -2.952 [-4.730, -1.285] ✓ |
| stage2_orig | 5.783<br>Δ -4.336 [-7.075, -1.800] ✓ | 0.296<br>Δ -3.049 [-4.914, -1.307] ✓ |
| stage2_fix | 6.631<br>Δ -3.488 [-5.430, -1.759] ✓ | 1.286<br>Δ -2.059 [-3.381, -0.893] ✓ |

### By a_subtype (descriptive)

**a_subtype = cobalamin** (7 sites, 3 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 3.858 | 2.166 | 0.578 | 0.000 | 1.778 | 0.617 | 11.236 |
| stage1_sel | 3.891<br>Δ +0.033 [+0.024, +0.041] ✗ | 2.174<br>Δ +0.008 [+0.000, +0.019] ✗ | 0.614<br>Δ +0.036 [+0.030, +0.048] ✗ | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.807<br>Δ +0.029 [+0.018, +0.035] ✗ | 0.622<br>Δ +0.005 [+0.004, +0.006] ✗ | 11.142<br>Δ -0.095 [-0.166, -0.026] ✓ |
| stage2_s750 | 3.921<br>Δ +0.062 [-0.046, +0.135] | 2.084<br>Δ -0.082 [-0.087, -0.079] ✓ | 0.555<br>Δ -0.023 [-0.048, +0.002] | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.739<br>Δ -0.039 [-0.079, +0.013] | 0.752<br>Δ +0.135 [+0.123, +0.158] ✗ | 13.239<br>Δ +2.002 [+0.378, +3.736] ✗ |
| stage2_orig | 3.702<br>Δ -0.156 [-0.241, -0.108] ✓ | 2.135<br>Δ -0.031 [-0.049, -0.006] ✓ | 0.548<br>Δ -0.030 [-0.048, -0.003] ✓ | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.706<br>Δ -0.072 [-0.116, -0.030] ✓ | 0.669<br>Δ +0.053 [+0.047, +0.063] ✗ | 8.929<br>Δ -2.307 [-3.636, -0.825] ✓ |
| stage2_fix | 3.593<br>Δ -0.265 [-0.342, -0.170] ✓ | 2.334<br>Δ +0.168 [+0.108, +0.202] ✗ | 0.552<br>Δ -0.025 [-0.048, -0.002] ✓ | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.694<br>Δ -0.084 [-0.139, -0.034] ✓ | 0.665<br>Δ +0.048 [+0.035, +0.059] ✗ | 2.838<br>Δ -8.398 [-9.249, -7.689] ✓ |

**a_subtype = organo_main_group_Hg_Sn_Pb** (5 sites, 4 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 7.526 | 1.642 | 0.512 | 2.771 | 2.268 | 0.598 | 9.817 |
| stage1_sel | 7.620<br>Δ +0.095 [-0.021, +0.305] | 1.645<br>Δ +0.002 [-0.004, +0.008] | 0.512<br>Δ -0.000 [-0.003, +0.002] | 2.835<br>Δ +0.063 [-0.017, +0.207] | 2.271<br>Δ +0.003 [+0.002, +0.004] ✗ | 0.598<br>Δ +0.000 [-0.000, +0.001] | 9.749<br>Δ -0.069 [-0.132, -0.005] ✓ |
| stage2_s750 | 4.256<br>Δ -3.269 [-6.890, +0.281] | 1.670<br>Δ +0.028 [-0.039, +0.124] | 0.514<br>Δ +0.002 [-0.003, +0.008] | 0.432<br>Δ -2.339 [-4.678, +0.000] | 2.290<br>Δ +0.022 [-0.031, +0.075] | 0.717<br>Δ +0.119 [+0.096, +0.146] ✗ | 12.692<br>Δ +2.875 [+1.752, +3.998] ✗ |
| stage2_orig | 4.051<br>Δ -3.475 [-7.267, +0.256] | 1.708<br>Δ +0.065 [-0.036, +0.214] | 0.507<br>Δ -0.005 [-0.011, -0.001] ✓ | 0.354<br>Δ -2.417 [-4.835, +0.000] | 2.266<br>Δ -0.002 [-0.050, +0.082] | 0.658<br>Δ +0.060 [+0.039, +0.089] ✗ | 10.995<br>Δ +1.178 [-1.282, +3.638] |
| stage2_fix | 5.155<br>Δ -2.370 [-5.118, +0.037] | 1.848<br>Δ +0.205 [+0.043, +0.428] ✗ | 0.515<br>Δ +0.003 [-0.017, +0.019] | 1.266<br>Δ -1.505 [-3.188, +0.000] | 2.281<br>Δ +0.012 [-0.039, +0.095] | 0.663<br>Δ +0.065 [+0.047, +0.090] ✗ | 2.718<br>Δ -7.099 [-7.542, -6.626] ✓ |

**a_subtype = transition_metal_organometallic** (99 sites, 19 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 6.098 | 1.832 | 0.535 | 1.736 | 1.984 | 0.589 | 10.092 |
| stage1_sel | 6.072<br>Δ -0.026 [-0.062, +0.001] | 1.835<br>Δ +0.003 [+0.002, +0.005] ✗ | 0.535<br>Δ -0.001 [-0.004, +0.002] | 1.714<br>Δ -0.022 [-0.050, -0.003] ✓ | 1.987<br>Δ +0.002 [+0.001, +0.005] ✗ | 0.589<br>Δ +0.001 [+0.000, +0.001] ✗ | 10.154<br>Δ +0.062 [+0.014, +0.128] ✗ |
| stage2_s750 | 4.152<br>Δ -1.946 [-3.540, -0.558] ✓ | 1.828<br>Δ -0.004 [-0.029, +0.024] | 0.527<br>Δ -0.008 [-0.027, +0.007] | 0.311<br>Δ -1.425 [-2.498, -0.475] ✓ | 1.977<br>Δ -0.007 [-0.030, +0.018] | 0.719<br>Δ +0.130 [+0.119, +0.141] ✗ | 12.823<br>Δ +2.731 [+2.100, +3.472] ✗ |
| stage2_orig | 3.866<br>Δ -2.232 [-3.883, -0.819] ✓ | 1.825<br>Δ -0.006 [-0.039, +0.028] | 0.517<br>Δ -0.018 [-0.038, -0.002] ✓ | 0.264<br>Δ -1.472 [-2.574, -0.518] ✓ | 1.939<br>Δ -0.045 [-0.073, -0.018] ✓ | 0.646<br>Δ +0.058 [+0.048, +0.068] ✗ | 9.631<br>Δ -0.461 [-0.964, +0.036] |
| stage2_fix | 4.157<br>Δ -1.941 [-3.158, -0.775] ✓ | 1.967<br>Δ +0.135 [+0.093, +0.183] ✗ | 0.525<br>Δ -0.010 [-0.033, +0.007] | 0.587<br>Δ -1.149 [-1.941, -0.415] ✓ | 1.943<br>Δ -0.041 [-0.073, -0.012] ✓ | 0.645<br>Δ +0.056 [+0.046, +0.067] ✗ | 2.838<br>Δ -7.254 [-7.915, -6.637] ✓ |

### By contacts (descriptive)

**contacts = contacts==0** (76 sites, 20 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 3.574 | 1.894 | 0.559 | 0.000 | 1.944 | 0.593 | 10.436 |
| stage1_sel | 3.581<br>Δ +0.007 [+0.000, +0.014] ✗ | 1.895<br>Δ +0.001 [-0.003, +0.005] | 0.564<br>Δ +0.004 [-0.001, +0.012] | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.951<br>Δ +0.007 [+0.003, +0.012] ✗ | 0.594<br>Δ +0.001 [+0.001, +0.002] ✗ | 10.447<br>Δ +0.012 [-0.026, +0.050] |
| stage2_s750 | 3.735<br>Δ +0.160 [+0.118, +0.205] ✗ | 1.873<br>Δ -0.021 [-0.044, +0.006] | 0.561<br>Δ +0.001 [-0.007, +0.009] | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.934<br>Δ -0.010 [-0.031, +0.016] | 0.724<br>Δ +0.132 [+0.121, +0.142] ✗ | 12.777<br>Δ +2.341 [+1.816, +2.943] ✗ |
| stage2_orig | 3.533<br>Δ -0.042 [-0.099, +0.020] | 1.882<br>Δ -0.011 [-0.042, +0.023] | 0.552<br>Δ -0.007 [-0.016, +0.001] | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.898<br>Δ -0.046 [-0.071, -0.021] ✓ | 0.650<br>Δ +0.058 [+0.048, +0.067] ✗ | 9.590<br>Δ -0.845 [-1.405, -0.270] ✓ |
| stage2_fix | 3.356<br>Δ -0.218 [-0.284, -0.147] ✓ | 2.036<br>Δ +0.143 [+0.104, +0.187] ✗ | 0.562<br>Δ +0.003 [-0.007, +0.011] | 0.000<br>Δ +0.000 [+0.000, +0.000] | 1.903<br>Δ -0.041 [-0.069, -0.014] ✓ | 0.652<br>Δ +0.059 [+0.049, +0.069] ✗ | 2.845<br>Δ -7.591 [-8.184, -7.009] ✓ |

**contacts = contacts>0** (35 sites, 9 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 11.574 | 1.675 | 0.469 | 5.470 | 2.233 | 0.592 | 9.863 |
| stage1_sel | 11.538<br>Δ -0.035 [-0.147, +0.094] | 1.681<br>Δ +0.006 [+0.004, +0.009] ✗ | 0.471<br>Δ +0.002 [-0.003, +0.006] | 5.440<br>Δ -0.030 [-0.108, +0.064] | 2.235<br>Δ +0.002 [+0.000, +0.004] ✗ | 0.593<br>Δ +0.001 [+0.000, +0.001] ✗ | 9.893<br>Δ +0.030 [-0.066, +0.164] |
| stage2_s750 | 5.055<br>Δ -6.518 [-8.121, -4.432] ✓ | 1.693<br>Δ +0.018 [-0.029, +0.077] | 0.442<br>Δ -0.027 [-0.065, +0.005] | 0.971<br>Δ -4.499 [-5.512, -3.189] ✓ | 2.239<br>Δ +0.006 [-0.031, +0.046] | 0.719<br>Δ +0.127 [+0.112, +0.142] ✗ | 13.079<br>Δ +3.216 [+2.213, +4.238] ✗ |
| stage2_orig | 4.632<br>Δ -6.942 [-8.610, -4.727] ✓ | 1.700<br>Δ +0.025 [-0.028, +0.107] | 0.434<br>Δ -0.035 [-0.077, -0.002] ✓ | 0.817<br>Δ -4.653 [-5.701, -3.262] ✓ | 2.198<br>Δ -0.035 [-0.082, +0.022] | 0.652<br>Δ +0.060 [+0.047, +0.074] ✗ | 10.085<br>Δ +0.222 [-0.840, +1.346] |
| stage2_fix | 6.007<br>Δ -5.566 [-6.968, -3.759] ✓ | 1.814<br>Δ +0.139 [+0.053, +0.261] ✗ | 0.435<br>Δ -0.034 [-0.079, +0.003] | 1.902<br>Δ -3.568 [-4.476, -2.436] ✓ | 2.197<br>Δ -0.035 [-0.090, +0.030] | 0.645<br>Δ +0.053 [+0.040, +0.069] ✗ | 2.830<br>Δ -7.033 [-7.571, -6.470] ✓ |

## split = val (11 sites, 5 clusters)

| model | loss | fape | coord_fape | coord_restraint | distogram | smoothlddt | violation |
|---|---|---|---|---|---|---|---|
| base | 5.397 | 1.951 | 0.557 | 1.147 | 2.081 | 0.603 | 10.432 |
| stage1_sel | 5.389<br>Δ -0.008 [-0.039, +0.017] | 1.952<br>Δ +0.001 [-0.004, +0.007] | 0.557<br>Δ +0.001 [-0.009, +0.010] | 1.138<br>Δ -0.009 [-0.027, +0.000] | 2.083<br>Δ +0.002 [-0.005, +0.008] | 0.604<br>Δ +0.001 [+0.000, +0.002] ✗ | 10.482<br>Δ +0.050 [-0.057, +0.125] |
| stage2_s750 | 4.134<br>Δ -1.263 [-4.113, +0.211] | 1.925<br>Δ -0.025 [-0.066, +0.016] | 0.551<br>Δ -0.006 [-0.036, +0.021] | 0.185<br>Δ -0.962 [-2.886, +0.000] | 2.088<br>Δ +0.007 [-0.027, +0.045] | 0.735<br>Δ +0.133 [+0.110, +0.154] ✗ | 13.231<br>Δ +2.799 [+1.774, +3.705] ✗ |
| stage2_orig | 3.867<br>Δ -1.530 [-4.529, +0.033] | 1.927<br>Δ -0.024 [-0.075, +0.027] | 0.536<br>Δ -0.021 [-0.055, +0.009] | 0.144<br>Δ -1.003 [-3.008, +0.000] | 2.039<br>Δ -0.042 [-0.082, -0.019] ✓ | 0.660<br>Δ +0.057 [+0.036, +0.079] ✗ | 10.269<br>Δ -0.162 [-1.183, +0.779] |
| stage2_fix | 4.246<br>Δ -1.151 [-3.154, -0.106] ✓ | 2.135<br>Δ +0.184 [+0.143, +0.242] ✗ | 0.561<br>Δ +0.004 [-0.011, +0.019] | 0.479<br>Δ -0.668 [-2.004, +0.000] | 2.056<br>Δ -0.025 [-0.083, +0.022] | 0.658<br>Δ +0.056 [+0.040, +0.071] ✗ | 3.330<br>Δ -7.102 [-8.550, -5.785] ✓ |

_Too few clusters for inference; descriptive only._

---

# Secondary analyses

Added 2026-11-13 19:30, after the primary specification and **declared as secondary**. None of these feeds the primary verdict above. They exist because the t-sweep (job 63976115) showed the registered metrics cannot express a steric failure this model is known to have. Population is split=test throughout.

## S1 · Steric violation by noise level

Steric violation is the one loss term computed from coordinates alone, so unlike
fape/distogram/smoothlddt it measures the structure itself rather than distance from a
reference. On B/C/D validation it inverted with noise level. Does it invert on held-out
organometallic chemistry too?

| t | stage1_sel | stage2_fix | stage2_orig | stage2_s750 | baseline |
|---|---|---|---|---|---|
| 0.1 | 2.37 (Δ -0.00) | 1.17 (Δ -1.20) | 1.63 (Δ -0.74) | 2.37 (Δ -0.00) | 2.37 |
| 0.3 | 6.17 (Δ +0.00) | 1.44 (Δ -4.73) | 2.80 (Δ -3.38) | 4.66 (Δ -1.52) | 6.17 |
| 0.5 | 9.73 (Δ +0.01) | 2.19 (Δ -7.53) | 6.06 (Δ -3.67) | 9.38 (Δ -0.34) | 9.72 |
| 0.7 | 14.17 (Δ -0.03) | 3.87 (Δ -10.32) | 13.42 (Δ -0.77) | 18.73 (Δ +4.54) | 14.19 |
| 0.9 | 18.79 (Δ +0.14) | 5.41 (Δ -13.24) | 24.14 (Δ +5.49) | 29.01 (Δ +10.35) | 18.65 |

- **stage1_sel**: better than baseline at low t, worse from **t = 0.3** upward — the sampler starts at t = 1, so generation lives above that point.
- **stage2_fix**: better than or equal to baseline at every t measured — no inversion on Tier A.
- **stage2_orig**: better than baseline at low t, worse from **t = 0.9** upward — the sampler starts at t = 1, so generation lives above that point.
- **stage2_s750**: better than baseline at low t, worse from **t = 0.7** upward — the sampler starts at t = 1, so generation lives above that point.

## S2 · What the loss delta is made of

How much of the `loss` delta does each weighted term contribute? Weights are exactly
those in `flow.py` (`fape` 1.0, `coord_fape` 0.5, `distogram` 0.3, `smoothlddt` 0.5,
**`violation` 0.05**, **`coord_restraint` 1.5**). If the reconstructed sum matches the
measured delta, the decomposition is complete.

| model | fape | coord_fape | distogram | smoothlddt | violation | coord_restraint | sum | measured Δloss |
|---|---|---|---|---|---|---|---|---|
| stage1_sel | +0.004 | +0.002 | +0.002 | +0.001 | +0.001 | -0.010 | -0.001 | -0.001 |
| stage2_s750 | -0.015 | -0.004 | -0.003 | +0.064 | +0.130 | -2.186 | -2.014 | -2.014 |
| stage2_orig | -0.010 | -0.009 | -0.014 | +0.028 | -0.031 | -2.259 | -2.294 | -2.294 |
| stage2_fix | +0.134 | -0.005 | -0.013 | +0.027 | -0.370 | -1.671 | -1.898 | -1.898 |

A loss improvement carried almost entirely by `coord_restraint` is the fine-tune
optimising the term it was trained on. Whether that is progress depends on whether the
terms it traded away matter for the task — and for binder design, sterics do.

## S3 · The violation weight that would flip the verdict

The verdict depends on a weight nobody re-examined. Holding every other term fixed,
`loss` delta is linear in the violation weight:

    Δloss(w) = Δ(other weighted terms) + w · Δviolation

so there is an exact weight at which the fine-tune stops looking better. Shipped value
is **0.05**.

| model | Δ other terms | Δ violation (raw) | flip weight w\* | w\* / 0.05 |
|---|---|---|---|---|
| stage1_sel | -0.002 | +0.024 | **0.084** | 2× |
| stage2_s750 | -2.144 | +2.607 | **0.822** | 16× |
| stage2_orig | -2.264 | -0.614 | — (violation also improves) | — |
| stage2_fix | -1.528 | -7.405 | — (violation also improves) | — |

Read w\* as: the violation weight would have to exceed this for the summed loss to
call the fine-tune worse than the untuned model. A w\* far above 0.05 means the
configured weighting cannot express the steric failure, whatever the data shows.

## S4 · Zero-contact sites as a test of the coordination-pull mechanism

About half of Tier A has **zero** metal–protein contacts. That is normally a limitation,
but here it is a free experiment. If the steric degradation is driven by the
coordination term pulling protein toward the metal, then sites with no protein donors
near the metal have little to pull and should degrade **less**. If they degrade just as
much, the coordination pull is not the mechanism and something more general is wrong.

| stratum | stage1_sel | stage2_fix | stage2_orig | stage2_s750 | clusters |
|---|---|---|---|---|---|
| contacts==0 | Δ +0.01 | Δ -7.59 | Δ -0.85 | Δ +2.34 | 20 |
| contacts>0 | Δ +0.03 | Δ -7.03 | Δ +0.22 | Δ +3.22 | 9 |

Interpretation is directional, not inferential: these strata are small and this is
a secondary analysis.

## S5 · Stage 1 vs Stage 2: where the damage enters

Stage 1 trained **10,752 parameters** — only the new organometallic input columns, every
pre-existing weight frozen and verified bit-identical. Stage 2 trained all 5.74 M. If
Stage 1 alone leaves sterics intact and only Stage 2 breaks them, the damage belongs to
the full fine-tune rather than to the added inputs, which narrows what needs changing.

| model | violation Δ | coord_restraint Δ |
|---|---|---|
| stage1_sel | +0.024 | -0.007 |
| stage2_s750 | +2.607 | -1.457 |
| stage2_orig | -0.614 | -1.506 |
| stage2_fix | -7.405 | -1.114 |

## S6 · Worst cluster, not just the mean

A design tool is used one target at a time, so the worst cluster matters more than the
mean. A model that is acceptable on average and catastrophic on a fifth of targets is
not usable.

| model | mean Δ | median Δ | worst Δ | clusters worse | % worse |
|---|---|---|---|---|---|
| stage1_sel | +0.02 | +0.02 | +0.51 | 13/25 | 52 % |
| stage2_s750 | +2.61 | +2.33 | +6.33 | 25/25 | 100 % |
| stage2_orig | -0.61 | -0.82 | +2.66 | 7/25 | 28 % |
| stage2_fix | -7.41 | -7.32 | -5.43 | 0/25 | 0 % |

## S7 · Does the penalty scale with complex size?

Generated binders collapsed with the *whole* 100-residue chain inside 6 Å of the
cofactor, so it is worth asking whether the steric penalty grows with how much
structure there is. Spearman correlation between complex size and the per-site
violation delta:

| model | rho (n_tokens vs Δviolation) | sites |
|---|---|---|
| stage1_sel | -0.06 | 111 |
| stage2_s750 | +0.01 | 111 |
| stage2_orig | -0.12 | 111 |
| stage2_fix | -0.21 | 111 |
