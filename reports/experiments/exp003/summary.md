# Experiment 003: neural HR response models

Training split only, grouped 5-fold CV (frozen filters v2 (2026-11-07), base commit
`7ea7cc5241e80b38146b977c17802d57d38ff3e7` plus uncommitted Exp 003 code). **The held-out test set was not loaded.**
This experiment is about predicting heart rate. Accurate HR prediction does not show that a
model represents aerobic fitness, and nothing here estimates VO2 max.

## Question

Can a neural network that reads an athlete's earlier workouts predict HR better than
conventional personalized models, and if so, is that because of the history or just
because of more model capacity?

## Answer in brief

See "What we can infer" at the end; numbers below are athlete-mean MAE in bpm with 95%
intervals from 2000 link-group bootstrap resamples, on the same 29,916 targets for every model.

| label | athlete mean mae | ci low | ci high | diff vs static | diff ci low | diff ci high | athlete median mae |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Population ridge (Exp 001) | 12.5 | 12 | 13 | 3.82 | 3.35 | 4.35 | 10.9 |
| Linear, NN training (capacity control) | 12.5 | 12 | 13 | 3.82 | 3.35 | 4.36 | 10.7 |
| A: population MLP | 12.4 | 11.9 | 13 | 3.77 | 3.3 | 4.29 | 10.8 |
| C0: C without history (ablation) | 12.4 | 11.9 | 13 | 3.78 | 3.3 | 4.31 | 10.8 |
| Static offset (Exp 001) | 8.64 | 8.39 | 8.9 | 0 | 0 | 0 | 8.14 |
| Time-decayed offset (Exp 002) | 8.54 | 8.3 | 8.8 | -0.0939 | -0.13 | -0.06 | 8.05 |
| B: MLP + static offset | 8.52 | 8.28 | 8.79 | -0.114 | -0.156 | -0.064 | 8 |
| D: route- and pace-aware personal linear | 7.87 | 7.63 | 8.13 | -0.764 | -0.852 | -0.681 | 7.36 |
| C: history-conditioned NN | 7.1 | 6.89 | 7.34 | -1.54 | -1.66 | -1.42 | 6.66 |
| C, history removed at test | 12.5 | 12 | 13 | 3.84 | 3.36 | 4.38 | 10.7 |
| C, another athlete's history | 16.8 | 16.2 | 17.4 | 8.16 | 7.59 | 8.76 | 15.2 |
| C, history HR replaced by predicted HR | 11.7 | 11.2 | 12.3 | 3.06 | 2.55 | 3.63 | 10 |

![MAE by model](figures/mae_by_model.png)

## Models

| Model | Inputs | Fitted on |
| --- | --- | --- |
| Population ridge, static, time-decayed | As Exp 001 and 002, recomputed here | Ridge on all four training folds |
| A_lin | The 10 Exp 001 inputs; linear; NN training procedure and L1 loss | Three training folds; early stopping on the fourth |
| A | Same inputs; MLP (64-64, GELU, dropout 0.1) | Same |
| B | A plus the Exp 001 shrunk offset from A's residuals on prior workouts | A as above; shrinkage on the four training folds |
| C | Per sample: the 10 inputs plus z, an encoding of up to 32 prior workouts. Each token: that workout's measured mean, early and late HR, HR and time share in 4 speed bands, mean speed, grade, duration, and its age and start distance from the target. Attention pooling with a learned null token; no athlete-ID embedding | Three training folds, on all their workouts with at least one prior; early stopping on eligible targets of the fourth |
| C0 | C's architecture with history always masked: the capacity-matched no-history ablation | Same as C |
| D | Population ridge plus a per-target linear correction in speed, grade, and elapsed time, fitted by weighted ridge to prior workouts' residuals; weights decay over 60 days and favour priors from the same start; route weight and slope penalty tuned on the validation fold | Ridge on four folds; tuning on the validation fold with a three-fold ridge |

Training: CPU, `torch.use_deterministic_algorithms(True)`, fixed seeds, 5 threads, AdamW
(lr 0.001, weight decay 0.0001), time-weighted L1 loss, early stopping (patience
3 epochs for A, 4 for C). During C's training, history is dropped for
15% of workouts and randomly truncated for 30%, so one model handles
any amount of history. Normalizers come from the three NN training folds only.

**Held-out athletes.** Athletes in the evaluation fold contribute nothing to any weights,
normalizers, shrinkage constants, or tuning choices. Their own earlier workouts (ended
before each target started, within 182.625 days) are used only as inputs at
prediction time: as C's history tokens, and for the offsets and coefficients of the
static, time-decayed, B, and D models.

## Paired comparisons

| model | baseline | model mae | difference | ci low | ci high | share athletes better |
| --- | --- | --- | --- | --- | --- | --- |
| A: population MLP | Static offset (Exp 001) | 12.4 | 3.77 | 3.3 | 4.29 | 0.176 |
| B: MLP + static offset | Static offset (Exp 001) | 8.52 | -0.114 | -0.156 | -0.064 | 0.654 |
| D: route- and pace-aware personal linear | Static offset (Exp 001) | 7.87 | -0.764 | -0.852 | -0.681 | 0.894 |
| C: history-conditioned NN | Static offset (Exp 001) | 7.1 | -1.54 | -1.66 | -1.42 | 0.93 |
| B: MLP + static offset | Time-decayed offset (Exp 002) | 8.52 | -0.0198 | -0.0772 | 0.0475 | 0.552 |
| D: route- and pace-aware personal linear | Time-decayed offset (Exp 002) | 7.87 | -0.67 | -0.753 | -0.593 | 0.86 |
| C: history-conditioned NN | Time-decayed offset (Exp 002) | 7.1 | -1.44 | -1.56 | -1.33 | 0.921 |
| C: history-conditioned NN | D: route- and pace-aware personal linear | 7.1 | -0.773 | -0.875 | -0.672 | 0.812 |
| C: history-conditioned NN | B: MLP + static offset | 7.1 | -1.42 | -1.55 | -1.31 | 0.919 |
| C: history-conditioned NN | C0: C without history (ablation) | 7.1 | -5.31 | -5.83 | -4.85 | 0.98 |
| A: population MLP | Population ridge (Exp 001) | 12.4 | -0.041 | -0.118 | 0.036 | 0.563 |
| Linear, NN training (capacity control) | Population ridge (Exp 001) | 12.5 | 0.00747 | -0.0518 | 0.0634 | 0.557 |
| A: population MLP | Linear, NN training (capacity control) | 12.4 | -0.0484 | -0.124 | 0.0475 | 0.57 |
| C0: C without history (ablation) | A: population MLP | 12.4 | 0.00273 | -0.0579 | 0.0586 | 0.491 |
| C: history-conditioned NN | C, history removed at test | 7.1 | -5.38 | -5.9 | -4.91 | 0.982 |
| C: history-conditioned NN | C, another athlete's history | 7.1 | -9.7 | -10.3 | -9.14 | 0.989 |
| C: history-conditioned NN | C, history HR replaced by predicted HR | 7.1 | -4.59 | -5.13 | -4.13 | 0.943 |

![Paired](figures/paired.png)

## Is it the history or the capacity?

- Capacity without history: A against the ridge, -0.04 bpm (-0.12 to +0.04; 56% of athletes better); the linear
  model trained the same way, +0.01 bpm (-0.05 to +0.06; 56% of athletes better). C0 against A, +0.00 bpm (-0.06 to +0.06; 49% of athletes better).
- History in the network: C against C0, -5.31 bpm (-5.83 to -4.85; 98% of athletes better).
- But against the simplest use of history: C against B (A plus an offset), -1.42 bpm (-1.55 to -1.31; 92% of athletes better);
  C against D, -0.77 bpm (-0.87 to -0.67; 81% of athletes better).
- Test-time controls for C: removing its history, -5.38 bpm (-5.90 to -4.91; 98% of athletes better) (C better by this much);
  giving it another athlete's history, -9.70 bpm (-10.27 to -9.14; 99% of athletes better); replacing the HR
  in its history with the population model's predicted HR (workload kept),
  -4.59 bpm (-5.13 to -4.13; 94% of athletes better).

What C's representation contains, per athlete (fold models; probes at steady 8-12 km/h,
flat, 30 min):

| comparison | pearson r athletes | athletes |
| --- | --- | --- |
| C probe HR at 10 km/h vs static offset | 0.886 | 442 |
| C probe slope (bpm per km/h) vs D personal speed coefficient | 0.316 | 442 |
| SD across athletes of C probe slope (bpm per km/h) | 1.19 | 442 |
| SD across athletes of D speed coefficient (bpm per km/h) | 1.04 | 442 |

Where C attends (attention share against the share of tokens in each group):

| group | attention share | token share |
| --- | --- | --- |
| null token | 0.00529 |  |
| age 0-7 d | 0.316 | 0.0688 |
| age 7-30 d | 0.338 | 0.215 |
| age 30-90 d | 0.244 | 0.418 |
| age > 90 d | 0.0968 | 0.299 |
| same start | 0.671 | 0.546 |
| different start | 0.324 | 0.454 |

## History, routes, speeds

![History curve](figures/history_curve.png)

| prior workouts | B | C | D | static |
| --- | --- | --- | --- | --- |
| 0 | 12.4 | 12.5 | 12.5 | 12.5 |
| 1 | 9.38 | 7.99 | 9.24 | 9.51 |
| 3 | 8.68 | 7.38 | 8.34 | 8.81 |
| 5 | 8.57 | 7.24 | 8.14 | 8.69 |
| 10 | 8.46 | 7.13 | 7.91 | 8.57 |
| 32 | 8.51 | 7.1 | 7.87 | 8.62 |

Strata (difference from the static offset, same targets):

| by | stratum | targets | athletes | model | athlete mean mae | diff vs static | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| history_stratum | 10-19 | 8,227 | 442 | static | 8.72 | 0 | 0 | 0 |
| history_stratum | 10-19 | 8,227 | 442 | decay60 | 8.64 | -0.0841 | -0.124 | -0.0444 |
| history_stratum | 10-19 | 8,227 | 442 | D | 7.97 | -0.753 | -0.85 | -0.658 |
| history_stratum | 10-19 | 8,227 | 442 | B | 8.61 | -0.106 | -0.151 | -0.0542 |
| history_stratum | 10-19 | 8,227 | 442 | C0 | 12.5 | 3.8 | 3.3 | 4.35 |
| history_stratum | 10-19 | 8,227 | 442 | C | 7.16 | -1.57 | -1.71 | -1.43 |
| history_stratum | 20-49 | 16,309 | 313 | static | 8.55 | 0 | 0 | 0 |
| history_stratum | 20-49 | 16,309 | 313 | decay60 | 8.44 | -0.108 | -0.152 | -0.0682 |
| history_stratum | 20-49 | 16,309 | 313 | D | 7.71 | -0.84 | -0.942 | -0.741 |
| history_stratum | 20-49 | 16,309 | 313 | B | 8.39 | -0.154 | -0.195 | -0.114 |
| history_stratum | 20-49 | 16,309 | 313 | C0 | 11.8 | 3.22 | 2.68 | 3.78 |
| history_stratum | 20-49 | 16,309 | 313 | C | 6.94 | -1.61 | -1.74 | -1.46 |
| history_stratum | 50+ | 5,380 | 83 | static | 8.56 | 0 | 0 | 0 |
| history_stratum | 50+ | 5,380 | 83 | decay60 | 8.4 | -0.16 | -0.235 | -0.0907 |
| history_stratum | 50+ | 5,380 | 83 | D | 7.6 | -0.963 | -1.14 | -0.802 |
| history_stratum | 50+ | 5,380 | 83 | B | 8.43 | -0.131 | -0.227 | -0.0351 |
| history_stratum | 50+ | 5,380 | 83 | C0 | 11.6 | 3.02 | 2.1 | 4.04 |
| history_stratum | 50+ | 5,380 | 83 | C | 6.69 | -1.87 | -2.19 | -1.56 |
| route | familiar route | 26,142 | 438 | static | 8.19 | 0 | 0 | 0 |
| route | familiar route | 26,142 | 438 | decay60 | 8.09 | -0.107 | -0.144 | -0.0703 |
| route | familiar route | 26,142 | 438 | D | 7.4 | -0.79 | -0.871 | -0.712 |
| route | familiar route | 26,142 | 438 | B | 8.08 | -0.11 | -0.144 | -0.0782 |
| route | familiar route | 26,142 | 438 | C0 | 12 | 3.77 | 3.31 | 4.25 |
| route | familiar route | 26,142 | 438 | C | 6.85 | -1.35 | -1.46 | -1.24 |
| route | new route | 3,774 | 396 | static | 10.8 | 0 | 0 | 0 |
| route | new route | 3,774 | 396 | decay60 | 10.8 | -0.0121 | -0.0833 | 0.0611 |
| route | new route | 3,774 | 396 | D | 10.1 | -0.627 | -0.761 | -0.49 |
| route | new route | 3,774 | 396 | B | 10.5 | -0.253 | -0.332 | -0.17 |
| route | new route | 3,774 | 396 | C0 | 13.9 | 3.14 | 2.56 | 3.72 |
| route | new route | 3,774 | 396 | C | 8.3 | -2.46 | -2.73 | -2.18 |
| speed_vs_history | faster than usual | 4,608 | 411 | static | 10.1 | 0 | 0 | 0 |
| speed_vs_history | faster than usual | 4,608 | 411 | decay60 | 10.2 | 0.0906 | 0.0209 | 0.165 |
| speed_vs_history | faster than usual | 4,608 | 411 | D | 8.92 | -1.16 | -1.35 | -0.978 |
| speed_vs_history | faster than usual | 4,608 | 411 | B | 9.72 | -0.354 | -0.458 | -0.256 |
| speed_vs_history | faster than usual | 4,608 | 411 | C0 | 13 | 2.97 | 2.35 | 3.62 |
| speed_vs_history | faster than usual | 4,608 | 411 | C | 7.01 | -3.07 | -3.35 | -2.74 |
| speed_vs_history | slower than usual | 3,857 | 380 | static | 10.7 | 0 | 0 | 0 |
| speed_vs_history | slower than usual | 3,857 | 380 | decay60 | 10.5 | -0.201 | -0.284 | -0.115 |
| speed_vs_history | slower than usual | 3,857 | 380 | D | 9.56 | -1.18 | -1.35 | -1.01 |
| speed_vs_history | slower than usual | 3,857 | 380 | B | 10.8 | 0.0487 | -0.0182 | 0.117 |
| speed_vs_history | slower than usual | 3,857 | 380 | C0 | 13.6 | 2.83 | 2.28 | 3.4 |
| speed_vs_history | slower than usual | 3,857 | 380 | C | 8.37 | -2.37 | -2.65 | -2.1 |
| speed_vs_history | usual | 21,451 | 437 | static | 8.06 | 0 | 0 | 0 |
| speed_vs_history | usual | 21,451 | 437 | decay60 | 7.94 | -0.113 | -0.157 | -0.0733 |
| speed_vs_history | usual | 21,451 | 437 | D | 7.44 | -0.613 | -0.699 | -0.531 |
| speed_vs_history | usual | 21,451 | 437 | B | 7.95 | -0.109 | -0.142 | -0.0728 |
| speed_vs_history | usual | 21,451 | 437 | C0 | 12 | 3.91 | 3.41 | 4.42 |
| speed_vs_history | usual | 21,451 | 437 | C | 6.98 | -1.08 | -1.18 | -0.975 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | static | 13.2 | 0 | 0 | 0 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | decay60 | 12.9 | -0.335 | -0.519 | -0.157 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | D | 11.5 | -1.75 | -2.22 | -1.22 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | B | 13.6 | 0.334 | 0.207 | 0.463 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | C0 | 16.2 | 3 | 1.98 | 3.99 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | C | 10 | -3.19 | -3.83 | -2.59 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | static | 9.66 | 0 | 0 | 0 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | decay60 | 9.53 | -0.13 | -0.187 | -0.0719 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | D | 8.85 | -0.81 | -0.931 | -0.691 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | B | 9.62 | -0.038 | -0.0924 | 0.0132 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | C0 | 13.4 | 3.77 | 3.18 | 4.42 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | C | 7.81 | -1.85 | -2.08 | -1.63 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | static | 9.01 | 0 | 0 | 0 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | decay60 | 8.99 | -0.0253 | -0.0807 | 0.0307 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | D | 8.27 | -0.746 | -0.875 | -0.628 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | B | 8.94 | -0.0779 | -0.139 | -0.016 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | C0 | 12.5 | 3.52 | 2.98 | 4.1 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | C | 7.2 | -1.82 | -2.09 | -1.56 |
| speed_stratum | >=13 km/h | 4,378 | 239 | static | 12.2 | 0 | 0 | 0 |
| speed_stratum | >=13 km/h | 4,378 | 239 | decay60 | 12.3 | 0.0966 | -0.0276 | 0.222 |
| speed_stratum | >=13 km/h | 4,378 | 239 | D | 10.8 | -1.45 | -1.79 | -1.12 |
| speed_stratum | >=13 km/h | 4,378 | 239 | B | 11.2 | -1.04 | -1.24 | -0.869 |
| speed_stratum | >=13 km/h | 4,378 | 239 | C0 | 13.5 | 1.21 | 0.541 | 1.94 |
| speed_stratum | >=13 km/h | 4,378 | 239 | C | 8.08 | -4.17 | -4.87 | -3.39 |

## Early versus late in the workout

| elapsed | static | decay60 | D | A | B | C0 | C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0-5 min | 11.4 | 11.3 | 10.8 | 13.7 | 11.2 | 13.8 | 10.2 |
| 5-15 min | 8.39 | 8.27 | 7.57 | 12.2 | 8.21 | 12.2 | 6.92 |
| 15-30 min | 8.15 | 8.07 | 7.4 | 12.2 | 8.08 | 12.2 | 6.49 |
| 30-60 min | 8.31 | 8.24 | 7.5 | 12.4 | 8.24 | 12.4 | 6.67 |
| 60-90 min | 8.62 | 8.56 | 8.14 | 12.3 | 8.5 | 12.4 | 7.09 |

![Error by minute](figures/error_by_minute.png)

## What the population models learned

![Population response](figures/population_response.png)

Steady-state probes vary one input with the others fixed. Real inputs co-vary, so these are
descriptions of the fitted functions, not physiological dose-response curves.

## Training, seeds, failures

![Training curves](figures/training_curves.png)

Epochs run (including patience) and fold settings:

| fold | val fold | D route weight | D slope lambda | k ridge | k mlp | targets | athletes | C train workouts | ridge probe 10kmh | A probe 10kmh | seconds | A lin epochs | A epochs | C0 epochs | C epochs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 10 | 1 | 0.575 | 0.541 | 6,695 | 89 | 21,619 | 149.1 | 149.8 | 116.8 | 11 | 9 | 9 | 24 |
| 1 | 2 | 10 | 1 | 0.575 | 0.583 | 6,366 | 89 | 22,983 | 148.9 | 149.8 | 94.1 | 11 | 6 | 15 | 14 |
| 2 | 3 | 10 | 1 | 0.562 | 0.552 | 5,562 | 88 | 23,233 | 148.7 | 148.9 | 93.2 | 9 | 7 | 8 | 18 |
| 3 | 4 | 10 | 1 | 0.586 | 0.581 | 6,187 | 88 | 23,525 | 148.0 | 148.3 | 83.4 | 9 | 5 | 5 | 20 |
| 4 | 0 | 10 | 1 | 0.574 | 0.565 | 5,106 | 88 | 22,865 | 147.9 | 148.8 | 93 | 5 | 5 | 11 | 17 |

Seed variation on fold 0 (athlete-mean MAE on that fold):

| model | mean | std | min | max | count |
| --- | --- | --- | --- | --- | --- |
| A | 12.1 | 0.00654 | 12.1 | 12.1 | 3 |
| C | 7.06 | 0.0823 | 6.99 | 7.15 | 3 |
| C0 | 12 | 0.026 | 12 | 12.1 | 3 |

Model D tuning on the validation folds (mean over folds):

| route weight | slope lambda | val athlete mae |
| --- | --- | --- |
| 1 | 0.1 | 8.05 |
| 1 | 0.3 | 8.03 |
| 1 | 1 | 8.03 |
| 1 | 10 | 8.22 |
| 1 | 100 | 8.47 |
| 1 | 1,000,000,000,000 | 8.54 |
| 3 | 0.1 | 7.91 |
| 3 | 0.3 | 7.9 |
| 3 | 1 | 7.89 |
| 3 | 10 | 8.02 |
| 3 | 100 | 8.3 |
| 3 | 1,000,000,000,000 | 8.42 |
| 10 | 0.1 | 7.89 |
| 10 | 0.3 | 7.88 |
| 10 | 1 | 7.87 |
| 10 | 10 | 7.92 |
| 10 | 100 | 8.16 |
| 10 | 1,000,000,000,000 | 8.38 |
| 30 | 0.1 | 7.93 |
| 30 | 0.3 | 7.93 |
| 30 | 1 | 7.91 |
| 30 | 10 | 7.93 |
| 30 | 100 | 8.08 |
| 30 | 1,000,000,000,000 | 8.39 |
| 100 | 0.1 | 7.99 |
| 100 | 0.3 | 7.98 |
| 100 | 1 | 7.97 |
| 100 | 10 | 7.98 |
| 100 | 100 | 8.03 |
| 100 | 1,000,000,000,000 | 8.42 |

**Decision recorded:** in the first full run, D's grid was route weight 1, 3, 10 and slope
penalty 1, 10, 100, infinite, and every fold selected route weight 10 and penalty 1, both at
the grid's edge. A baseline tuned at its edge is probably under-tuned, which would flatter
the neural model, so the grid was widened to route weights [1.0, 3.0, 10.0, 30.0, 100.0] and penalties
['0.1', '0.3', '1', '10', '100', '1e+12'] before this run. Nothing else changed; the neural models'
training is deterministic, and their results matched the first run exactly.

Failure cases, C against D:

| group | targets | mean C minus D | share new route | share unusual speed | median prior workouts | median days since last | median target speed kmh |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all targets | 29,916 | -0.801 | 0.126 | 0.283 | 29 | 3.02 | 11.4 |
| worst 5% for C relative to D | 1,496 | 4.83 | 0.176 | 0.418 | 26.5 | 3.57 | 11.3 |

Two example workouts (C's worst case relative to D, and a typical one) are plotted in
`figures/example_workouts.png`. That figure shows individual workouts' HR, so it stays on
the local machine and is excluded from Git.

## What we can infer

**Capacity alone does nothing here.** Without history, the MLP matches the ridge (A against
ridge -0.04 (-0.12 to +0.04)), a linear model trained the same way also matches it, and C's
architecture with history masked (C0) matches A. Nonlinearity and the L1 loss add nothing at
the population level.

**History conditioning does.** C against C0, the same network without history:
-5.31 (-5.83 to -4.85) bpm. Against the best conventional model D: -0.77 (-0.87 to -0.67) bpm, with
81% of athletes better. Seed spread on one fold is 0.08 bpm, far smaller.

**The gain depends on the athlete's own measured HR.**
- Another athlete's history makes C much worse than no history at all (16.8 against
  12.5 bpm), so the encoding is athlete-specific and C relies on it.
- Replacing the HR in the history with the population model's predicted HR, keeping
  workload, routes, and timing, leaves C at 11.7 bpm. Most of the gain comes from
  measured HR; about 0.8 bpm comes from workload and context alone (which speeds and
  routes the athlete runs, and when).
- One prior workout already gives C 7.99 bpm, better than the static offset with
  all history (8.62).

**What the representation looks like.**
- Its HR level at a steady 10 km/h correlates r = 0.89 with the static offset across
  athletes: largely an athlete HR level.
- Its HR-speed slope correlates only r = 0.32 with D's personal speed coefficient.
  C's slopes vary across athletes (SD 1.19 bpm per km/h), but whether they
  reflect real individual responses or noise is not established.
- Attention favours recent and same-route workouts. Tokens 0-7 days old are 7% of tokens but
  get 32% of attention; same-start tokens are 55% of tokens and get 67%. This matches
  Exp 002: route similarity carries information.

**Where C helps most is where D is weakest.** On new routes, C is -2.46 against
the static offset and D -0.63; at 13 km/h or faster, C -4.17 and D
-1.45; when faster than the athlete's usual pace, C -3.07 and D -1.16.
A plausible reading is that C reads HR at similar speeds from the speed-band summaries,
which a single linear slope cannot. That is an interpretation, not a tested mechanism.

**Not established.**
- Whether a non-neural model given the same token information (for example HR by speed
  band, weighted by recency and route) would match C. This experiment shows that richer
  history helps and that C uses it, not that a neural network is required. This is the most
  important next control.
- Anything about aerobic fitness. HR at a given speed also moves with heat, fatigue,
  illness, hydration, device, sensor fit, route, and effort. C's representation is an HR
  predictor; no part of it has been validated against VO2 max or any fitness measure.
- Held-out test performance; all numbers are cross-validated on the training split.

## Limitations and unverified points

- HR is the target. Nothing here measures or validates aerobic fitness, and a lower HR
  error is not evidence that a representation tracks VO2 max.
- One architecture size, one learning rate, and a fixed training budget; no search. A
  differently sized network could change the comparison in either direction.
- The neural models train on three folds and the ridge on four, a small data disadvantage
  for the neural models.
- Determinism holds for the same machine, PyTorch 2.15.0, and 5 threads; other thread
  counts or hardware can change floating-point summation order.
- C sees at most 32 prior workouts; the static and D models see the whole window.
- Device, route, and pace proxies are coarse; weather is mostly missing; effort is unknown.
- Probes and attention describe the fitted models, not causal physiology.

Runtime: 11 minutes.
