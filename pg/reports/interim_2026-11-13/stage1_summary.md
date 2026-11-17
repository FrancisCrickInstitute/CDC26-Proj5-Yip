# Stage 1 (tmQM warm-up): validation analysis

- metrics: `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/lightning_logs/version_0/metrics.csv`
- validation evaluations: 40 (steps 249–9999)
- final export: atomflow_stage1_tmqm.pt
- step checkpoints: 40, last `stage1-step=010000.ckpt`
- checkpoint used to initialise Stage 2: val step 3749 (`stage1-step=003750.ckpt`)
- recommended checkpoint by the smoothlddt-constrained rule: val step 3749 (smoothed val/loss 2.2709, smoothlddt 0.6316 vs threshold 0.6321; 13/40 admissible)

| metric | first | last | best (step) | start~ | end~ | change | slope /1k ± SE | t |
|---|---|---|---|---|---|---|---|---|
| val/coord_fape | 0.7576 | 0.7520 | 0.7508 (5999) | 0.7588 | 0.7518 | -0.9% | -0.0005 ± 0.0001 | -6.9 |
| val/distogram | 3.5800 | 3.3192 | 3.3007 (8499) | 3.6104 | 3.3358 | -7.6% | -0.0256 ± 0.0021 | -11.9 |
| val/fape | 0.5579 | 0.5294 | 0.5294 (9999) | 0.5634 | 0.5319 | -5.6% | -0.0028 ± 0.0003 | -10.2 |
| val/loss | 2.3246 | 2.2212 | 2.2203 (8499) | 2.3398 | 2.2290 | -4.7% | -0.0099 ± 0.0009 | -11.2 |
| val/smoothlddt | 0.6278 | 0.6401 | 0.6250 (499) | 0.6276 | 0.6410 | +2.1% | +0.0016 ± 0.0002 | +10.4 |

start~/end~ = mean of the first/last 3 evaluations. All metrics are losses (lower is better). |t| > ~2.5 is a trend beyond evaluation noise.

![validation curves](val_curves.png)

![training loss](train_loss.png)

## Log highlights

```
  trainable columns  144: 164 of  167  model.feature_embedder.linear_seq_z_i.weight
  trainable columns  144: 164 of  167  model.feature_embedder.linear_seq_z_j.weight
  trainable columns  144: 164 of  167  model.feature_embedder.linear_seq_s.weight
  trainable columns    5:   9 of    9  model.feature_embedder.linear_pair_z.weight
  tensors with requires_grad: 4; params in them 86,656 / 5,736,024; EFFECTIVE trainable (masked columns only) 10,752 (0.187% of the model)
Non-trainable params: 5.6 M                                                     
PASS: only the new organometallic columns changed; every protein-learned weight is bit-identical.
wrote /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/atomflow_stage1_tmqm.pt
```
