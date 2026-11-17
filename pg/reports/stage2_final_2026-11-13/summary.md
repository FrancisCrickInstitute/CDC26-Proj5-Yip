# Stage 2 (B/C/D + 20% tmQM): validation analysis

- metrics: `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2/lightning_logs/version_0/metrics.csv`
- validation evaluations: 11 (steps 244–2694)
- final export: NONE (run did not finish)
- step checkpoints: 11, last `stage2-step=002750.ckpt`
- recommended checkpoint by the smoothlddt-constrained rule: val step 2694 (smoothed val/loss 4.2827, smoothlddt 0.6690 vs threshold 0.7616; 11/11 admissible)

| metric | first | last | best (step) | start~ | end~ | change | slope /1k ± SE | t |
|---|---|---|---|---|---|---|---|---|
| val/coord_fape | 0.6364 | 0.5709 | 0.5572 (2449) | 0.6172 | 0.5742 | -7.0% | -0.0227 ± 0.0062 | -3.6 |
| val/coord_restraint | 1.3174 | 0.3472 | 0.3027 (2449) | 1.0691 | 0.3695 | -65.4% | -0.4050 ± 0.0828 | -4.9 |
| val/distogram | 1.7422 | 1.6710 | 1.5477 (2449) | 1.6647 | 1.6398 | -1.5% | -0.0139 ± 0.0291 | -0.5 |
| val/fape | 2.2242 | 2.1864 | 1.9187 (2449) | 2.1306 | 2.1287 | -0.1% | -0.0163 ± 0.0634 | -0.3 |
| val/loss | 6.4106 | 4.5288 | 4.0366 (2449) | 5.7251 | 4.5111 | -21.2% | -0.7200 ± 0.1735 | -4.2 |
| val/smoothlddt | 0.7262 | 0.6900 | 0.6481 (2449) | 0.7235 | 0.6864 | -5.1% | -0.0197 ± 0.0108 | -1.8 |
| val/violation | 20.1250 | 13.7979 | 11.9368 (2449) | 16.4213 | 14.1179 | -14.0% | -1.4192 ± 1.0936 | -1.3 |

start~/end~ = mean of the first/last 3 evaluations. All metrics are losses (lower is better). |t| > ~2.5 is a trend beyond evaluation noise.

![validation curves](val_curves.png)

![training loss](train_loss.png)

## Log highlights

```
wrote /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt
loaded ALREADY-UPGRADED checkpoint /nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage1_tmqm/selection/atomflow_stage1_selected.pt
trainable 5,735,992 / 5,736,024 params (freeze_pair_stack=False)
Non-trainable params: 32                                                        
[2026-11-13T14:38:29.075] error: *** JOB 63953938 ON ga133 CANCELLED AT 2026-11-13T14:38:29 DUE TO TIME LIMIT ***
```
