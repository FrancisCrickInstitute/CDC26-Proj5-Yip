# Stage 2 (B/C/D + 20% tmQM): validation analysis

- metrics: `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2/lightning_logs/version_0/metrics.csv`
- validation evaluations: 7 (steps 244–1714)
- final export: NONE (run did not finish)
- step checkpoints: 6, last `stage2-step=001500.ckpt`
- recommended checkpoint by the smoothlddt-constrained rule: val step 734 (smoothed val/loss 5.6021, smoothlddt 0.7264 vs threshold 0.7404; 4/7 admissible)

| metric | first | last | best (step) | start~ | end~ | change | slope /1k ± SE | t |
|---|---|---|---|---|---|---|---|---|
| val/coord_fape | 0.6364 | 0.6217 | 0.5770 (1469) | 0.6172 | 0.6041 | -2.1% | -0.0157 ± 0.0142 | -1.1 |
| val/coord_restraint | 1.3174 | 0.3778 | 0.3778 (1714) | 1.0691 | 0.6178 | -42.2% | -0.5790 ± 0.1960 | -3.0 |
| val/distogram | 1.7422 | 1.7820 | 1.6179 (489) | 1.6647 | 1.7652 | +6.0% | +0.0717 ± 0.0492 | +1.5 |
| val/fape | 2.2242 | 2.4675 | 2.0372 (734) | 2.1306 | 2.3713 | +11.3% | +0.1909 ± 0.0942 | +2.0 |
| val/loss | 6.4106 | 4.9534 | 4.9319 (734) | 5.7251 | 5.3894 | -5.9% | -0.6675 ± 0.4068 | -1.6 |
| val/smoothlddt | 0.7262 | 0.7529 | 0.7217 (489) | 0.7235 | 0.7517 | +3.9% | +0.0232 ± 0.0074 | +3.1 |
| val/violation | 20.1250 | 13.9465 | 13.7912 (734) | 16.4213 | 17.6780 | +7.7% | -0.3051 ± 2.6180 | -0.1 |

start~/end~ = mean of the first/last 3 evaluations. All metrics are losses (lower is better). |t| > ~2.5 is a trend beyond evaluation noise.

![validation curves](val_curves.png)

![training loss](train_loss.png)

## Log highlights

```
wrote /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt
loaded ALREADY-UPGRADED checkpoint /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt
trainable 5,735,992 / 5,736,024 params (freeze_pair_stack=False)
Non-trainable params: 32                                                        
```
