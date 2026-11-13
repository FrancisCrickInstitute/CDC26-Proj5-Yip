# Stage 2 (B/C/D + 20% tmQM): validation analysis

- metrics: `/nemo/project/proj-datachallenge/2026/proj5-yip/pg/runs/stage2/lightning_logs/version_0/metrics.csv`
- validation evaluations: 6 (steps 244–1469)
- final export: NONE (run did not finish)
- step checkpoints: 6, last `stage2-step=001500.ckpt`
- recommended checkpoint by the smoothlddt-constrained rule: val step 734 (smoothed val/loss 5.6021, smoothlddt 0.7264 vs threshold 0.7421; 4/6 admissible)

| metric | first | last | best (step) | start~ | end~ | change | slope /1k ± SE | t |
|---|---|---|---|---|---|---|---|---|
| val/coord_fape | 0.6364 | 0.5770 | 0.5770 (1469) | 0.6172 | 0.5985 | -3.0% | -0.0348 ± 0.0127 | -2.7 |
| val/coord_restraint | 1.3174 | 0.4487 | 0.4487 (1469) | 1.0691 | 0.8963 | -16.2% | -0.5031 ± 0.2702 | -1.9 |
| val/distogram | 1.7422 | 1.7289 | 1.6179 (489) | 1.6647 | 1.7244 | +3.6% | +0.0536 ± 0.0679 | +0.8 |
| val/fape | 2.2242 | 2.2315 | 2.0372 (734) | 2.1306 | 2.3090 | +8.4% | +0.1322 ± 0.1243 | +1.1 |
| val/loss | 6.4106 | 5.1751 | 4.9319 (734) | 5.7251 | 5.7521 | +0.5% | -0.5186 ± 0.5623 | -0.9 |
| val/smoothlddt | 0.7262 | 0.7425 | 0.7217 (489) | 0.7235 | 0.7458 | +3.1% | +0.0243 ± 0.0105 | +2.3 |
| val/violation | 20.1250 | 21.8419 | 13.7912 (734) | 16.4213 | 18.1847 | +10.7% | +1.8604 ± 3.2529 | +0.6 |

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
