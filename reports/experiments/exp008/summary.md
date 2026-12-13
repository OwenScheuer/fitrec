# Experiment 008: the held-out test set

The one-time evaluation of the model chosen in Exp 007, pre-registered in
`configs/exp008.json` (commit `0fea89e0d905d2e429c42b9539ff2913ce7496eb`) before the test split was loaded. Frozen
filters v2 (2026-11-07). The target is heart rate; nothing here measures fitness or VO2 max.

## Result

**The cross-validated result replicated**: the chosen model beats the trees on athletes it has never seen, with the interval below 0.

Test athletes, frozen v2 targets: 5,149 runs from 78 athletes. Chosen − GBM:
**-0.299 [-0.626, -0.085] bpm** (paired athlete-mean, 95% link-group bootstrap; 74% of athletes better
with the chosen model). Cross-validation estimate, for comparison: -0.168 [-0.210, -0.130].

![Primary comparison](figures/primary.png)

| Model | Athlete-mean MAE [95% CI] | minus GBM [95% CI] |
| --- | --- | --- |
| Population ridge (no history) | 14.05 [12.36, 15.75] | +6.615 [+5.274, +8.027] |
| Static personal offset (Exp 001) | 9.07 [8.39, 9.73] | +1.635 [+1.149, +2.067] |
| GBM (Exp 004's recipe) | 7.44 [6.77, 8.20] | +0.000 [+0.000, +0.000] |
| Chosen: MLP_feat, 3-seed ensemble (Exp 007) | 7.14 [6.55, 7.77] | -0.299 [-0.626, -0.085] |

## Secondary (descriptive)

| Comparison | Targets | Athletes | Difference [95% CI] |
| --- | --- | --- | --- |
| MLP_feat_h64_short_ens - static | 5149 | 78 | -1.934 [-2.295, -1.570] |
| MLP_feat_h64_short_ens - population_ridge | 5149 | 78 | -6.914 [-8.507, -5.449] |
| GBM - static | 5149 | 78 | -1.635 [-2.067, -1.149] |
| static - population_ridge | 5149 | 78 | -4.980 [-6.580, -3.559] |

### Each seed of the chosen model, against GBM

| Seed | Difference [95% CI] |
| --- | --- |
| 61 | -0.308 [-0.641, -0.087] |
| 62 | -0.260 [-0.566, -0.062] |
| 63 | -0.272 [-0.614, -0.052] |

### Test athletes' early-history targets (e5-v1 rule), chosen − GBM

| Prior runs | Targets | Athletes | Chosen | GBM | Difference [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 1 | 92 | 92 | 8.16 | 8.69 | -0.531 [-0.993, -0.186] |
| 2-3 | 156 | 85 | 6.94 | 7.35 | -0.409 [-1.037, +0.010] |
| 4-5 | 133 | 71 | 7.27 | 7.40 | -0.126 [-0.331, +0.051] |
| 6-10 | 289 | 63 | 6.96 | 7.49 | -0.529 [-1.264, -0.123] |
| >10 | 618 | 73 | 7.43 | 7.66 | -0.231 [-0.591, +0.014] |
| 1-3 | 248 | 95 | 7.36 | 7.83 | -0.466 [-0.977, -0.140] |
| all | 1288 | 100 | 7.23 | 7.57 | -0.337 [-0.672, -0.137] |

### Outside the athlete's usual speed range, chosen − GBM

| Stratum | Targets | Difference [95% CI] |
| --- | --- | --- |
| below_usual | 4158 | +0.018 [-0.143, +0.172] |
| above_usual | 1413 | -0.252 [-0.482, -0.051] |

Without the 34 test targets co-recorded with a training-split workout: -0.300 [-0.627, -0.086].

## Training

Networks and trees trained on training folds 0, 2, 3 and 4, early-stopped on fold
1; population ridge on all five. Matching settings (the most common of Exp 004's): A
MatchParams(decay_days=60.0, route_weight=1.0, bandwidths=(1.0, 0.0, 0.0), kappa=0.0625); B MatchParams(decay_days=60.0, route_weight=10.0, bandwidths=(0.5, 1.0, 1.5), kappa=0.0625). Chosen model's epochs: 11, 7, 8
(cap 30). GBM: 31 leaves, 540 trees.

## Limitations

- 78 test athletes, so intervals are wider than in cross-validation.
- One evaluation. Nothing was changed after the test set was opened, and nothing can be
  tuned on it from now on: any further model would need new held-out data.
- Same dataset, era and app as the training data; this says nothing about other devices
  or populations. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp008 --open-test-set` (15 min). Rebuild this report from saved
tables with `--render-only`.
