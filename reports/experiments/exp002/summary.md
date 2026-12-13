# Experiment 002: temporal adaptation baselines

Training split only, grouped 5-fold CV (frozen filters v2 (2026-11-07), code at
`fc3ad09af01dc4dc3fb1f63de6117ac6d9c34f6a` plus uncommitted changes at run time). **The held-out test set was not
loaded.** No neural networks. Errors are HR prediction errors, not fitness measures.

**Question.** Does the timing and evolution of an athlete's earlier HR residuals improve
prediction beyond a static personal offset?

## Conclusions

**Answer: timing helps, but only slightly, and most of the help looks like similar
conditions rather than evolving physiology.**

- **Small but consistent gain.** Time-decayed: -0.094 bpm (-0.131 to -0.059). Trend-aware:
  -0.085 bpm (-0.109 to -0.062). That is about 1% of the static error (8.64 bpm), with
  63% and 61% of athletes improved. Every outer fold independently selected the
  same parameters (decay_60d, trend_lam100): long memory, close to static.
- **Negative result: the last 5 workouts alone are worse than all prior workouts**,
  +0.058 bpm (-0.002 to +0.118). Short decay constants (3-14 days) are much worse; recency only helps
  as a mild re-weighting of a long history.
- **Order matters.** Each method beats its own shuffled control (residuals permuted
  among the same priors), so the gain depends on which residuals are recent.
- **But the gain is concentrated where the target resembles recent runs:**
  - Same start location as the last prior: -0.168 (-0.212 to -0.124); different start:
    -0.031 (-0.079 to +0.026).
  - With priors restricted to other routes, decay against static is -0.054 (-0.116 to +0.012), an
    interval that includes zero.
  - Pace within 0.5 km/h of the last 5: -0.162 (-0.211 to -0.116); pace differing by at least
    1.5 km/h: +0.109 (+0.012 to +0.205) (worse than static).
  - Last prior within 2 days: -0.197 (-0.261 to -0.139); more than 14 days: +0.038 (-0.028 to +0.098).
- **Device changes don't explain it.** Restricted to priors with the target's device
  signature, decay against static is -0.060 (-0.100 to -0.017).
- **The residuals do have temporal structure.** Semivariance rises from 57 bpm²
  (0-3 days apart) to 71 bpm² (4-6 months). Among same-device pairs starting
  elsewhere, it rises less, from 84 to 91 bpm², and from a higher level:
  route explains much of the similarity, but some slow drift remains.
- **Route matters more than timing.** On the same targets, the static offset from all
  priors is 0.52 bpm better than one from other-route priors only, several times the
  gain from timing. The population model's grade inputs don't capture route-specific HR.

None of this measures fitness. A drift in HR residuals can come from training, but also
from season, heat, fatigue, illness, device wear, or changing routes and paces.

## Design

Everything except the offset is Exp 001 unchanged: the same target-workout inputs, the
same population ridge fitted on the other four folds, the same eligible targets
(29,916), the same prior windows (the athlete's own primary-tier comparable runs that
ended before the target started, within 182.625 days), and the same shrinkage k.
Each method turns the prior workouts' mean residuals into one offset:

| Method | Offset | Tuned |
| --- | --- | --- |
| Static (Exp 001) | Shrunk mean of all prior residuals: sum r / (n + k) | No |
| Recent | The same over the 5 most recent prior workouts | No |
| Time-decayed | Weights exp(-age / tau), age in days from prior end to target start: sum w r / (sum w + k) | tau in [3.0, 7.0, 14.0, 30.0, 60.0, 120.0, 240.0] days, or static |
| Trend-aware | Level at the target's time from a linear fit of residual on time (x in units of 30 days), level shrunk by k, slope by lambda | lambda in [0.1, 1.0, 10.0, 100.0, 1000.0], or static |

**Tuning.** For each outer fold, every grid value is scored on inner folds drawn from the
other four (population model refitted on the remaining three), and the lowest
inner athlete-mean MAE wins. The static offset is a candidate in both families, so
"no temporal weighting" can be selected. Outer-fold targets play no part in selection.

**Temporal-shuffling control.** For each target, the prior residuals are randomly
permuted among its own prior workouts while their dates stay fixed, then the same
method and selected parameter are applied (mean over 5 permutations). This keeps
each target's set of prior residuals and only destroys their order. The static offset is
unchanged by construction.

**Uncertainty.** 95% percentile intervals from 2000 bootstrap resamples of link groups.
Differences are paired: per athlete, then averaged.

## Results

| label | athlete mean mae | ci low | ci high | diff vs static | diff ci low | diff ci high | share athletes better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Static offset (all prior, Exp 001) | 8.64 | 8.38 | 8.89 | 0 | 0 | 0 | 0 |
| Recent offset (last 5 prior) | 8.69 | 8.43 | 8.95 | 0.0584 | -0.00227 | 0.118 | 0.43 |
| Time-decayed offset (tuned) | 8.54 | 8.28 | 8.79 | -0.0939 | -0.131 | -0.0588 | 0.629 |
| Trend-aware offset (tuned) | 8.55 | 8.29 | 8.79 | -0.0848 | -0.109 | -0.0623 | 0.613 |
| Recent, shuffled control | 8.94 | 8.68 | 9.2 | 0.308 | 0.28 | 0.338 | 0.0905 |
| Time-decayed, shuffled control | 8.74 | 8.48 | 8.98 | 0.101 | 0.0799 | 0.125 | 0.249 |
| Trend-aware, shuffled control | 8.68 | 8.42 | 8.93 | 0.0461 | 0.037 | 0.0552 | 0.265 |
| Population only (no history) | 12.5 | 12 | 13 | 3.82 | 3.36 | 4.31 | 0.181 |

Selected parameters per outer fold:

| fold | shrinkage k | selected decay | selected trend | targets | athletes |
| --- | --- | --- | --- | --- | --- |
| 0 | 0.575 | decay_60d | trend_lam100 | 6,695 | 89 |
| 1 | 0.575 | decay_60d | trend_lam100 | 6,366 | 89 |
| 2 | 0.562 | decay_60d | trend_lam100 | 5,562 | 88 |
| 3 | 0.586 | decay_60d | trend_lam100 | 6,187 | 88 |
| 4 | 0.574 | decay_60d | trend_lam100 | 5,106 | 88 |

Each temporal method against its own shuffled control (negative means real order helps):

| label | athlete mean mae | diff vs shuffled | diff ci low | diff ci high |
| --- | --- | --- | --- | --- |
| Recent offset (last 5 prior) | 8.69 | -0.25 | -0.306 | -0.194 |
| Time-decayed offset (tuned) | 8.54 | -0.195 | -0.232 | -0.162 |
| Trend-aware offset (tuned) | 8.55 | -0.131 | -0.155 | -0.109 |

![Paired differences](figures/paired_vs_static.png)

Inner-CV tuning curves (mean over outer folds; dotted: static):

![Tuning](figures/tuning_curves.png)

| method | mean | min | max |
| --- | --- | --- | --- |
| static | 8.64 | 8.54 | 8.7 |
| recent | 8.69 | 8.59 | 8.75 |
| decay_3d | 10.7 | 10.6 | 10.8 |
| decay_7d | 9.71 | 9.57 | 9.78 |
| decay_14d | 9.07 | 8.93 | 9.12 |
| decay_30d | 8.65 | 8.54 | 8.69 |
| decay_60d | 8.54 | 8.44 | 8.6 |
| decay_120d | 8.56 | 8.46 | 8.62 |
| decay_240d | 8.59 | 8.49 | 8.65 |
| trend_lam0.1 | 8.85 | 8.75 | 8.9 |
| trend_lam1 | 8.81 | 8.7 | 8.86 |
| trend_lam10 | 8.66 | 8.55 | 8.7 |
| trend_lam100 | 8.55 | 8.45 | 8.61 |
| trend_lam1000 | 8.61 | 8.51 | 8.68 |

All grid values on the outer folds, for description only (not used for selection):

| model | athlete mean mae | diff vs static | diff ci low | diff ci high |
| --- | --- | --- | --- | --- |
| static | 8.64 | 0 | 0 | 0 |
| recent | 8.69 | 0.0584 | -0.00227 | 0.118 |
| decay_3d | 10.7 | 2.07 | 1.77 | 2.4 |
| decay_7d | 9.71 | 1.08 | 0.885 | 1.29 |
| decay_14d | 9.07 | 0.429 | 0.312 | 0.567 |
| decay_30d | 8.65 | 0.0127 | -0.0507 | 0.0775 |
| decay_60d | 8.54 | -0.0939 | -0.131 | -0.0588 |
| decay_120d | 8.56 | -0.0805 | -0.102 | -0.0598 |
| decay_240d | 8.59 | -0.049 | -0.0604 | -0.0382 |
| trend_lam0.1 | 8.86 | 0.219 | 0.13 | 0.306 |
| trend_lam1 | 8.81 | 0.174 | 0.0909 | 0.253 |
| trend_lam10 | 8.66 | 0.0251 | -0.0326 | 0.0805 |
| trend_lam100 | 8.55 | -0.0848 | -0.109 | -0.0623 |
| trend_lam1000 | 8.61 | -0.0248 | -0.0296 | -0.0204 |

### Temporal structure of the residuals

Semivariance of two workout residuals from the same athlete, by days between them. A
curve rising with lag means recent workouts resemble the target more than older ones.
The second line keeps only pairs with the same device signature and starts more
than 500 m apart, removing two obvious sources of short-term similarity.

| subset | lag days | pairs | semivariance bpm2 |
| --- | --- | --- | --- |
| all pairs | 0-3 | 21,611 | 57 |
| all pairs | 3-7 | 34,829 | 55.4 |
| all pairs | 7-14 | 57,100 | 59.1 |
| all pairs | 14-30 | 120,737 | 60.9 |
| all pairs | 30-60 | 200,603 | 65.1 |
| all pairs | 60-120 | 345,620 | 69.4 |
| all pairs | 120-182.625 | 309,620 | 71.2 |
| same device, different start | 0-3 | 6,862 | 84 |
| same device, different start | 3-7 | 11,541 | 80.1 |
| same device, different start | 7-14 | 19,833 | 81.3 |
| same device, different start | 14-30 | 42,553 | 82.1 |
| same device, different start | 30-60 | 73,620 | 86 |
| same device, different start | 60-120 | 130,968 | 89 |
| same device, different start | 120-182.625 | 119,971 | 90.7 |

![Variogram](figures/residual_variogram.png)

Distribution of offsets (bpm) and of each athlete's change in static offset from first to last target:

| index | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_offset_bpm | 29,916 | 0.221 | 10.3 | -34 | -6.39 | 0.241 | 6.77 | 41.3 |
| decay_offset_bpm | 29,916 | -0.0102 | 10.1 | -43.4 | -6.41 | 0.0594 | 6.42 | 39.7 |
| trend_offset_bpm | 29,916 | -0.0183 | 10.3 | -39.4 | -6.59 | 0.00864 | 6.53 | 40.8 |

| index | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_offset_change_first_to_last_target | 442 | -2.16 | 5.33 | -21.8 | -4.85 | -1.31 | 0.81 | 18 |

### History length and time gaps

![Gain by gap and history](figures/gain_by_gap_and_history.png)

| stratum | model | targets | athletes | athlete mean mae | diff vs static | diff ci low | diff ci high | by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10-19 | static | 8,227 | 442 | 8.72 | 0 | 0 | 0 | history_stratum |
| 10-19 | recent | 8,227 | 442 | 8.77 | 0.052 | -0.0227 | 0.125 | history_stratum |
| 10-19 | decay_selected | 8,227 | 442 | 8.64 | -0.0841 | -0.127 | -0.0416 | history_stratum |
| 10-19 | trend_selected | 8,227 | 442 | 8.65 | -0.0696 | -0.0942 | -0.0475 | history_stratum |
| 20-49 | static | 16,309 | 313 | 8.55 | 0 | 0 | 0 | history_stratum |
| 20-49 | recent | 16,309 | 313 | 8.59 | 0.0461 | -0.031 | 0.125 | history_stratum |
| 20-49 | decay_selected | 16,309 | 313 | 8.44 | -0.108 | -0.149 | -0.0684 | history_stratum |
| 20-49 | trend_selected | 16,309 | 313 | 8.46 | -0.0845 | -0.123 | -0.046 | history_stratum |
| 50+ | static | 5,380 | 83 | 8.56 | 0 | 0 | 0 | history_stratum |
| 50+ | recent | 5,380 | 83 | 8.63 | 0.0662 | -0.0953 | 0.246 | history_stratum |
| 50+ | decay_selected | 5,380 | 83 | 8.4 | -0.16 | -0.236 | -0.0887 | history_stratum |
| 50+ | trend_selected | 5,380 | 83 | 8.45 | -0.115 | -0.208 | -0.0228 | history_stratum |
| 0-2 d | static | 10,592 | 402 | 8.46 | 0 | 0 | 0 | gap_stratum |
| 0-2 d | recent | 10,592 | 402 | 8.34 | -0.12 | -0.226 | -0.0147 | gap_stratum |
| 0-2 d | decay_selected | 10,592 | 402 | 8.26 | -0.197 | -0.261 | -0.139 | gap_stratum |
| 0-2 d | trend_selected | 10,592 | 402 | 8.31 | -0.148 | -0.191 | -0.11 | gap_stratum |
| 2-7 d | static | 12,908 | 422 | 8.5 | 0 | 0 | 0 | gap_stratum |
| 2-7 d | recent | 12,908 | 422 | 8.56 | 0.0573 | -0.0202 | 0.137 | gap_stratum |
| 2-7 d | decay_selected | 12,908 | 422 | 8.38 | -0.118 | -0.168 | -0.0689 | gap_stratum |
| 2-7 d | trend_selected | 12,908 | 422 | 8.41 | -0.0966 | -0.127 | -0.0671 | gap_stratum |
| 7-14 d | static | 3,865 | 406 | 8.86 | 0 | 0 | 0 | gap_stratum |
| 7-14 d | recent | 3,865 | 406 | 8.95 | 0.0891 | -0.0343 | 0.222 | gap_stratum |
| 7-14 d | decay_selected | 3,865 | 406 | 8.78 | -0.0869 | -0.147 | -0.027 | gap_stratum |
| 7-14 d | trend_selected | 3,865 | 406 | 8.78 | -0.082 | -0.126 | -0.0397 | gap_stratum |
| >14 d | static | 2,551 | 411 | 9.22 | 0 | 0 | 0 | gap_stratum |
| >14 d | recent | 2,551 | 411 | 9.42 | 0.207 | 0.0736 | 0.344 | gap_stratum |
| >14 d | decay_selected | 2,551 | 411 | 9.25 | 0.0376 | -0.0283 | 0.0978 | gap_stratum |
| >14 d | trend_selected | 2,551 | 411 | 9.23 | 0.0118 | -0.0431 | 0.0603 | gap_stratum |

### Device, terrain, and workout confounding

Recency could help for reasons unrelated to physiology: a device or app change shifts
recorded HR or GPS speed; recent runs may repeat the same route; recent runs may have
similar pace. Proxies (all from prior windows and the target's own non-HR data):
device signature = raw speed field present x fractional altitude values (a barometric
proxy); same start = within 500 m of the last prior workout's start; pace
difference = target moving speed minus the mean of the last 5 prior; season at the
start location.

| stratum | model | targets | athletes | athlete mean mae | diff vs static | diff ci low | diff ci high | by |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| False | static | 24,257 | 441 | 8.62 | 0 | 0 | 0 | device_changed_since_last |
| False | recent | 24,257 | 441 | 8.66 | 0.0467 | -0.0275 | 0.122 | device_changed_since_last |
| False | decay_selected | 24,257 | 441 | 8.52 | -0.1 | -0.148 | -0.0504 | device_changed_since_last |
| False | trend_selected | 24,257 | 441 | 8.53 | -0.0882 | -0.119 | -0.0574 | device_changed_since_last |
| True | static | 5,659 | 304 | 8.77 | 0 | 0 | 0 | device_changed_since_last |
| True | recent | 5,659 | 304 | 8.9 | 0.133 | 0.00698 | 0.267 | device_changed_since_last |
| True | decay_selected | 5,659 | 304 | 8.7 | -0.0675 | -0.124 | -0.00817 | device_changed_since_last |
| True | trend_selected | 5,659 | 304 | 8.7 | -0.0652 | -0.105 | -0.0231 | device_changed_since_last |
| False | static | 12,155 | 412 | 9.35 | 0 | 0 | 0 | same_start_as_last |
| False | recent | 12,155 | 412 | 9.51 | 0.166 | 0.0842 | 0.248 | same_start_as_last |
| False | decay_selected | 12,155 | 412 | 9.32 | -0.0308 | -0.0795 | 0.0264 | same_start_as_last |
| False | trend_selected | 12,155 | 412 | 9.31 | -0.0393 | -0.0699 | -0.00732 | same_start_as_last |
| True | static | 17,761 | 427 | 8.2 | 0 | 0 | 0 | same_start_as_last |
| True | recent | 17,761 | 427 | 8.13 | -0.077 | -0.15 | 0.000722 | same_start_as_last |
| True | decay_selected | 17,761 | 427 | 8.04 | -0.168 | -0.212 | -0.124 | same_start_as_last |
| True | trend_selected | 17,761 | 427 | 8.07 | -0.131 | -0.161 | -0.103 | same_start_as_last |
| 0-0.5 km/h | static | 15,347 | 433 | 7.78 | 0 | 0 | 0 | pace_stratum |
| 0-0.5 km/h | recent | 15,347 | 433 | 7.61 | -0.165 | -0.248 | -0.0824 | pace_stratum |
| 0-0.5 km/h | decay_selected | 15,347 | 433 | 7.62 | -0.162 | -0.211 | -0.116 | pace_stratum |
| 0-0.5 km/h | trend_selected | 15,347 | 433 | 7.64 | -0.135 | -0.166 | -0.106 | pace_stratum |
| 0.5-1.5 km/h | static | 11,306 | 426 | 8.68 | 0 | 0 | 0 | pace_stratum |
| 0.5-1.5 km/h | recent | 11,306 | 426 | 8.76 | 0.0716 | -0.00564 | 0.147 | pace_stratum |
| 0.5-1.5 km/h | decay_selected | 11,306 | 426 | 8.6 | -0.0817 | -0.131 | -0.0315 | pace_stratum |
| 0.5-1.5 km/h | trend_selected | 11,306 | 426 | 8.61 | -0.0757 | -0.107 | -0.045 | pace_stratum |
| >=1.5 km/h | static | 3,263 | 330 | 13.4 | 0 | 0 | 0 | pace_stratum |
| >=1.5 km/h | recent | 3,263 | 330 | 14 | 0.655 | 0.482 | 0.831 | pace_stratum |
| >=1.5 km/h | decay_selected | 3,263 | 330 | 13.5 | 0.109 | 0.0116 | 0.205 | pace_stratum |
| >=1.5 km/h | trend_selected | 3,263 | 330 | 13.4 | 0.0768 | 0.0108 | 0.143 | pace_stratum |
| autumn | static | 7,800 | 361 | 8.85 | 0 | 0 | 0 | season |
| autumn | recent | 7,800 | 361 | 8.87 | 0.0216 | -0.0815 | 0.119 | season |
| autumn | decay_selected | 7,800 | 361 | 8.72 | -0.125 | -0.188 | -0.0694 | season |
| autumn | trend_selected | 7,800 | 361 | 8.74 | -0.107 | -0.162 | -0.0599 | season |
| spring | static | 7,609 | 362 | 8.57 | 0 | 0 | 0 | season |
| spring | recent | 7,609 | 362 | 8.55 | -0.0132 | -0.115 | 0.0889 | season |
| spring | decay_selected | 7,609 | 362 | 8.45 | -0.122 | -0.177 | -0.0681 | season |
| spring | trend_selected | 7,609 | 362 | 8.47 | -0.0935 | -0.132 | -0.0551 | season |
| summer | static | 7,826 | 370 | 8.93 | 0 | 0 | 0 | season |
| summer | recent | 7,826 | 370 | 9.02 | 0.0888 | -0.0241 | 0.199 | season |
| summer | decay_selected | 7,826 | 370 | 8.88 | -0.0555 | -0.111 | 0.00346 | season |
| summer | trend_selected | 7,826 | 370 | 8.88 | -0.0549 | -0.0971 | -0.00839 | season |
| winter | static | 6,681 | 357 | 8.56 | 0 | 0 | 0 | season |
| winter | recent | 6,681 | 357 | 8.63 | 0.0659 | -0.0547 | 0.182 | season |
| winter | decay_selected | 6,681 | 357 | 8.49 | -0.0672 | -0.149 | 0.0198 | season |
| winter | trend_selected | 6,681 | 357 | 8.49 | -0.0655 | -0.122 | -0.0102 | season |

Restricting the prior workouts used (targets with at least 5 remaining priors):
time-decayed against static on **other routes only** and on the **same device signature only**:

| restriction | model | targets | athletes | athlete mean mae | diff vs restricted static | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| other_route | static_other_route | 21,157 | 412 | 9.78 | 0 | 0 | 0 |
| other_route | decay_selected_other_route | 21,157 | 412 | 9.72 | -0.0538 | -0.116 | 0.0116 |
| other_route | static | 21,157 | 412 | 9.26 | -0.515 | -0.617 | -0.426 |
| other_route | decay_selected | 21,157 | 412 | 9.16 | -0.619 | -0.733 | -0.511 |
| same_device | static_same_device | 28,595 | 440 | 8.62 | 0 | 0 | 0 |
| same_device | decay_selected_same_device | 28,595 | 440 | 8.56 | -0.0596 | -0.1 | -0.0173 |
| same_device | static | 28,595 | 440 | 8.59 | -0.0329 | -0.059 | -0.00941 |
| same_device | decay_selected | 28,595 | 440 | 8.5 | -0.118 | -0.156 | -0.0791 |

## Decisions

- Methods share Exp 001's prior window (182.625 days), so they differ only in weighting.
  "All available prior workouts" therefore means all in the window, as in Exp 001.
- "Recent" uses the 5 most recent prior comparable runs, the pool from which eligibility is defined.
- Shrinkage k is not retuned; it is Exp 001's, estimated on training folds per outer fold.
- Ages are measured from each prior workout's end to the target's start.
- The selection criterion is the athlete-mean MAE, the same metric as reported.

## Limitations

- Proxies for device and route are coarse; real device identity is not recorded.
- Residuals inherit Exp 001's population model, including its underprediction late in runs.
- The shuffled control removes order but keeps the window, so it cannot detect value in
  *which* workouts fall inside the window.
- Strata are not independent and many are reported; treat single strata with caution.
- Better HR prediction from recent residuals is not evidence of changing fitness: heat,
  fatigue, illness, device and route all change over time too.

Runtime: 168 s.
