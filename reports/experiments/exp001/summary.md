# Experiment 001: heart-rate prediction baselines

Grouped 5-fold cross-validation on the training split only (frozen filters
v2 (2026-11-07), commit `fc3ad09af01dc4dc3fb1f63de6117ac6d9c34f6a`). **The held-out test set was
not loaded.** No neural networks, no VO2 max estimation. Errors describe how well
heart rate can be predicted from pace, grade, and time; they are not fitness measures.

## Task

For each eligible target workout (a primary-tier comparable run), predict heart rate
at every recorded sample. Scoring is time-weighted MAE in bpm within a workout (each
sample weighted by the time it represents, from the actual timestamps), averaged over
an athlete's target workouts, then over athletes. Samples with invalid HR (outside
30-230 bpm) are neither fitted nor scored.

**Prediction-time inputs**

| Source | Inputs | Constraint |
| --- | --- | --- |
| Target workout | Elapsed minutes; GPS speed smoothed over 30 s, 120 s, 600 s; grade smoothed over 60 s, 300 s; products and squares listed under coefficients | At sample i, only samples 0..i of the same workout; never its HR |
| Prior workouts | Mean residual of the population model (personalized); time-weighted mean HR (recent HR) | Same athlete; primary-tier comparable runs that **ended** before the target started, within 182.625 days |
| Population model | Coefficients | Fitted on the four other folds: other athletes only |

Not used: athlete ID, link group, split or fold labels, six-month cohort or coverage
features, the target workout's HR, gender, weather, or anything after the target's start.
Smoothing starts from 0 km/h and 0 grade at the first sample, so no later sample is used.
Speed is GPS-derived, with segments above 45 km/h treated as GPS jumps and skipped.

## Results

39,018 training-split comparable runs, 18,518,345 samples. Targets:
29,916 eligible workouts from 442 athletes.
Intervals are 95% percentile intervals from 2000 bootstrap resamples of
link groups (athletes linked by shared recordings resampled together).

| label | athlete mean mae | ci low | ci high | diff vs population | diff ci low | diff ci high | workout mean mae | athlete median mae | athlete p90 mae | share athletes better than population |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Constant (training mean HR) | 14.2 | 13.7 | 14.6 | 1.7 | 1.45 | 1.96 | 13.6 | 13.1 | 21.1 | 0.197 |
| Population regression (no history) | 12.5 | 11.9 | 13 | 0 | 0 | 0 | 12.1 | 10.9 | 19.8 | 0 |
| Population + offset from prior workouts | 8.64 | 8.4 | 8.89 | -3.82 | -4.31 | -3.34 | 8.48 | 8.14 | 12 | 0.819 |
| Recent HR mean, last 5 prior | 11.1 | 10.8 | 11.4 | -1.39 | -1.91 | -0.883 | 10.8 | 10.6 | 15.1 | 0.448 |

The no-history controls are the constant and the population model. "Share better"
is the share of athletes whose mean MAE is lower than under the population model.

All variants:

| label | athlete mean mae | ci low | ci high | diff vs population | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- |
| Constant (training mean HR) | 14.2 | 13.7 | 14.6 | 1.7 | 1.45 | 1.96 |
| Population regression (no history) | 12.5 | 11.9 | 13 | 0 | 0 | 0 |
| Population + offset from last 1 prior | 9.51 | 9.26 | 9.79 | -2.94 | -3.34 | -2.56 |
| Population + offset from last 2 prior | 9.01 | 8.75 | 9.27 | -3.44 | -3.9 | -3.01 |
| Population + offset from last 3 prior | 8.81 | 8.56 | 9.06 | -3.65 | -4.12 | -3.19 |
| Population + offset from last 5 prior | 8.69 | 8.45 | 8.95 | -3.76 | -4.24 | -3.29 |
| Population + offset from last 10 prior | 8.57 | 8.33 | 8.83 | -3.88 | -4.37 | -3.4 |
| Population + offset from last 20 prior | 8.6 | 8.36 | 8.86 | -3.85 | -4.35 | -3.37 |
| Population + offset from prior workouts | 8.64 | 8.4 | 8.89 | -3.82 | -4.31 | -3.34 |
| Recent HR mean, last 1 prior | 12.2 | 11.9 | 12.6 | -0.224 | -0.801 | 0.331 |
| Recent HR mean, last 3 prior | 11.2 | 10.9 | 11.5 | -1.25 | -1.78 | -0.742 |
| Recent HR mean, last 5 prior | 11.1 | 10.8 | 11.4 | -1.39 | -1.91 | -0.883 |
| Recent HR mean, last 10 prior | 10.9 | 10.6 | 11.2 | -1.53 | -2.05 | -1.03 |

![MAE by model](figures/mae_by_model.png)

### Cold start versus history

Using more of the athlete's own prior workouts, from none (population only, the
cold-start case) to all in the window:

| family | prior workouts | athlete mean mae | ci low | ci high |
| --- | --- | --- | --- | --- |
| personalized | 0 | 12.5 | 11.9 | 13 |
| personalized | 1 | 9.51 | 9.26 | 9.79 |
| personalized | 2 | 9.01 | 8.75 | 9.27 |
| personalized | 3 | 8.81 | 8.56 | 9.06 |
| personalized | 5 | 8.69 | 8.45 | 8.95 |
| personalized | 10 | 8.57 | 8.33 | 8.83 |
| personalized | 20 | 8.6 | 8.36 | 8.86 |
| personalized | all | 8.64 | 8.4 | 8.89 |
| recent_hr | 1 | 12.2 | 11.9 | 12.6 |
| recent_hr | 3 | 11.2 | 10.9 | 11.5 |
| recent_hr | 5 | 11.1 | 10.8 | 11.4 |
| recent_hr | 10 | 10.9 | 10.6 | 11.2 |

![History curve](figures/history_curve.png)

By the number of prior comparable runs in the window at the target's start
(every target has at least 10, so a true cold start appears only as the 0 point
above):

| history stratum | model | label | targets | athletes | athlete mean mae | ci low | ci high | diff vs population | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10-19 | constant | Constant (training mean HR) | 8,227 | 442 | 14.2 | 13.8 | 14.7 | 1.68 | 1.41 | 1.95 |
| 10-19 | population | Population regression (no history) | 8,227 | 442 | 12.6 | 12 | 13.1 | 0 | 0 | 0 |
| 10-19 | personal_all | Population + offset from prior workouts | 8,227 | 442 | 8.72 | 8.45 | 9 | -3.84 | -4.35 | -3.35 |
| 10-19 | recent_hr_5 | Recent HR mean, last 5 prior | 8,227 | 442 | 11.2 | 10.9 | 11.5 | -1.38 | -1.94 | -0.863 |
| 20-49 | constant | Constant (training mean HR) | 16,309 | 313 | 13.6 | 13.1 | 14.1 | 1.74 | 1.46 | 2.03 |
| 20-49 | population | Population regression (no history) | 16,309 | 313 | 11.9 | 11.3 | 12.4 | 0 | 0 | 0 |
| 20-49 | personal_all | Population + offset from prior workouts | 16,309 | 313 | 8.55 | 8.27 | 8.8 | -3.31 | -3.84 | -2.8 |
| 20-49 | recent_hr_5 | Recent HR mean, last 5 prior | 16,309 | 313 | 11 | 10.7 | 11.4 | -0.816 | -1.39 | -0.264 |
| 50+ | constant | Constant (training mean HR) | 5,380 | 83 | 13.4 | 12.5 | 14.4 | 1.87 | 1.24 | 2.52 |
| 50+ | population | Population regression (no history) | 5,380 | 83 | 11.6 | 10.5 | 12.6 | 0 | 0 | 0 |
| 50+ | personal_all | Population + offset from prior workouts | 5,380 | 83 | 8.56 | 7.93 | 9.19 | -3 | -3.98 | -2.08 |
| 50+ | recent_hr_5 | Recent HR mean, last 5 prior | 5,380 | 83 | 11 | 10.2 | 11.8 | -0.558 | -1.67 | 0.522 |

![Per-athlete distribution](figures/athlete_mae_ecdf.png)

### Per fold

| fold | constant | population | personal all | recent hr 5 | targets | athletes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 13.4 | 11.9 | 8.48 | 10.8 | 6,695 | 89 |
| 1 | 14.2 | 13.3 | 8.35 | 10.8 | 6,366 | 89 |
| 2 | 13.4 | 11.3 | 8.7 | 11.3 | 5,562 | 88 |
| 3 | 13.6 | 11.9 | 8.49 | 10.8 | 6,187 | 88 |
| 4 | 13.6 | 11.7 | 8.38 | 10.6 | 5,106 | 88 |

Fits per fold (shrinkage k is in workouts, estimated on the training folds only):

| fold | shrinkage k | constant bpm | train workouts | train samples | targets | target athletes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.575 | 149.5 | 30,395 | 14,435,885 | 6,695 | 89 |
| 1 | 0.575 | 149.6 | 30,809 | 14,658,743 | 6,366 | 89 |
| 2 | 0.562 | 149.4 | 31,760 | 15,059,051 | 5,562 | 88 |
| 3 | 0.586 | 148.9 | 31,052 | 14,729,575 | 6,187 | 88 |
| 4 | 0.574 | 148.7 | 32,056 | 15,190,126 | 5,106 | 88 |

### Error over the workout

![Error by elapsed minute](figures/error_by_elapsed_minute.png)

### Overlap sensitivity

Targets that have a co-recorded workout (same time and place, another account) in a
different fold or in the test set, as listed by the v2 recording audit, removed:

| label | targets | athletes | athlete mean mae | ci low | ci high | diff vs population | targets excluded |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Constant (training mean HR) | 29,783 | 442 | 14.1 | 13.7 | 14.6 | 1.69 | 133 |
| Population regression (no history) | 29,783 | 442 | 12.4 | 11.9 | 12.9 | 0 | 133 |
| Population + offset from prior workouts | 29,783 | 442 | 8.61 | 8.37 | 8.87 | -3.83 | 133 |
| Recent HR mean, last 5 prior | 29,783 | 442 | 11 | 10.7 | 11.3 | -1.41 | 133 |

## Unit checks

| check | workouts | p05 | median | p95 |
| --- | --- | --- | --- | --- |
| HR span / metadata duration (time unit: seconds if ~1) | 39,018 | 0.999 | 1 | 1.06 |
| Median sampling interval per workout (s) | 39,018 | 3 | 6 | 10 |
| Raw speed field / GPS segment speed (speed unit: km/h if ~1) | 8,081 | 0.997 | 1.01 | 1.02 |
| Time-weighted mean HR per workout (bpm) | 39,018 | 126.1 | 150.0 | 171.9 |
| Median absolute segment grade (altitude assumed metres) | 39,018 | 0 | 0.0135 | 0.0399 |

Timestamps are seconds and GPS speed agrees with the raw `speed` field where present,
so speed is km/h. Altitude units are not documented; grade assumes metres. If a device
recorded feet, its grades are 3.28 times too steep, which the population model can't detect.

## Population coefficients (standardized, mean and range across folds)

| term | mean | min | max |
| --- | --- | --- | --- |
| intercept | 149.2 | 148.7 | 149.6 |
| elapsed_min | 6.47 | 4.44 | 8.38 |
| elapsed_min_sq | -3.5 | -4.51 | -2.72 |
| speed_30s | 5.93 | 5.68 | 6.11 |
| speed_120s | 6.97 | 6.41 | 7.62 |
| speed_600s | 0.626 | 0.0254 | 1.03 |
| speed_120s_sq | -5.29 | -6.14 | -4.46 |
| grade_60s | -0.525 | -0.644 | -0.449 |
| grade_300s | -0.365 | -0.45 | -0.29 |
| grade_60s_x_speed_120s | 2.5 | 2.4 | 2.56 |
| speed_600s_x_elapsed_min | -2.02 | -2.79 | -0.849 |

Coefficients describe associations in this model only. They are not physiological estimates.

## Failures and weak points

- **The population model is weak.** Without athlete history it is only
  1.7 bpm better than predicting the training mean HR
  (12.5 against 14.2), and the constant beats it
  for 20% of athletes. Most of the error is a per-athlete HR level
  that pace, grade, and time don't explain.
- **Late-run drift is underpredicted.** After 75 minutes the population model's mean
  error is +1.3 bpm and the personalized one's +3.0 bpm (actual minus
  predicted), rising toward the end: elapsed-time terms don't capture the HR rise.
- **The first minutes are poorly predicted** (MAE 15.5 bpm at minute 0 for the
  population model), because HR at the start depends on the state before the run.
- **Recent HR alone is a poor baseline.** The last workout's mean HR is no better than the
  population model (-0.22 bpm, interval -0.80 to
  +0.33), and with 50+ prior runs the last-5 mean's advantage
  has an interval including zero (-1.67 to +0.52).
- **More history barely helps after about 10 runs**; the curve is flat from 10 to all.

## Limitations

- **The target is HR, not fitness.** Better HR prediction does not imply a better fitness
  estimate, and the offset is not a fitness measure.
- **Linear, global population model.** No athlete-specific slopes, lags beyond the fixed
  smoothing windows, or cardiac drift beyond the elapsed-time terms.
- **The population model is fitted on other athletes' workouts from any date**, including
  dates after the target. No athlete's own future is used, but era or device trends across
  athletes could leak slightly.
- **Selection.** Targets require at least 10 recent prior comparable runs, so these are
  regular runners on structurally similar runs; results don't extend to other workouts or people.
- **Time weighting** gives long pauses more weight on their single sample; comparable runs
  pause at most 10% of the time.
- **Shrinkage** is estimated on training folds from in-sample residuals, which slightly
  understates within-athlete variance.
- **Uncertainty** covers resampling of athletes, not choices of features, windows, or filters,
  which were fixed before seeing results.
- **Altitude units** are unverified, and grade from altitude is noisy.
- The six-month cohorts are not used anywhere in this experiment.

Runtime: 35 s.
