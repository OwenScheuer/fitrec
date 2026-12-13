# Experiment 010: approach A baselines for VO2 peak

Pre-registered in `docs/phase2/exp010_preregistration.md` and `configs/exp010.json`; run at
commit `90d1618516116f7a3130a1887c365f37cda3c885`. Málaga development folds 0-4 only: 631 tests from
553 participants. The Málaga internal test set and TCD were not opened.

The label is **measured VO2 peak** (gas analysis, highest 10-breath mean), not VO2 max: only
55% of these tests meet both maximality criteria.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS` − `ridge_D`, participant-mean MAE: **-0.551 mL/kg/min** (95% participant
bootstrap interval -0.774 to -0.343). Verdict: **supported**.

## Relative VO2 peak (mL/kg/min, primary)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| mean | 6.78 (6.39 to 7.21) | 8.46 (8.01 to 8.95) | -0.01 (-0.02 to -0.00) | -3.21 (-6.64 to 0.52) | 0.40 |
| mass_only | 6.59 (6.20 to 7.02) | 8.21 (7.75 to 8.70) | 0.05 (0.01 to 0.10) | 0.97 (0.62 to 1.32) | 0.38 |
| acsm | 8.86 (8.28 to 9.48) | 11.49 (10.52 to 12.51) | -0.85 (-1.24 to -0.54) | 0.31 (0.23 to 0.39) | 4.54 |
| acsm_cal | 6.16 (5.78 to 6.58) | 7.91 (7.40 to 8.45) | 0.12 (0.05 to 0.18) | 0.92 (0.67 to 1.19) | 0.27 |
| ridge_D | 5.64 (5.28 to 6.00) | 7.20 (6.77 to 7.62) | 0.27 (0.21 to 0.33) | 0.96 (0.84 to 1.09) | 0.35 |
| ridge_S | 5.68 (5.32 to 6.07) | 7.29 (6.82 to 7.80) | 0.25 (0.19 to 0.32) | 1.00 (0.87 to 1.13) | 0.30 |
| ridge_DS | 5.09 (4.77 to 5.44) | 6.56 (6.14 to 6.97) | 0.40 (0.34 to 0.46) | 0.98 (0.90 to 1.07) | 0.31 |
| gbm_DS | 5.50 (5.15 to 5.84) | 6.99 (6.53 to 7.45) | 0.31 (0.24 to 0.39) | 0.81 (0.73 to 0.90) | 0.42 |
| acsm_8kmh | 9.87 (9.23 to 10.50) | 12.40 (11.57 to 13.23) | -1.16 (-1.52 to -0.84) | 0.32 (0.24 to 0.40) | 7.24 |
| acsm_cal_8kmh | 6.17 (5.78 to 6.60) | 7.95 (7.44 to 8.48) | 0.11 (0.05 to 0.17) | 0.99 (0.74 to 1.27) | 0.29 |

## Absolute VO2 peak (L/min, secondary)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| mean | 0.56 (0.52 to 0.60) | 0.70 (0.66 to 0.75) | -0.00 (-0.02 to -0.00) | -3.02 (-7.17 to 0.99) | 0.02 |
| mass_only | 0.49 (0.46 to 0.52) | 0.61 (0.58 to 0.65) | 0.24 (0.17 to 0.30) | 0.96 (0.80 to 1.14) | 0.03 |
| acsm | 0.67 (0.62 to 0.71) | 0.87 (0.80 to 0.94) | -0.53 (-0.86 to -0.26) | 0.42 (0.35 to 0.49) | 0.35 |
| acsm_cal | 0.46 (0.43 to 0.50) | 0.60 (0.56 to 0.65) | 0.26 (0.18 to 0.34) | 0.92 (0.77 to 1.09) | 0.01 |
| ridge_D | 0.42 (0.40 to 0.45) | 0.54 (0.51 to 0.57) | 0.42 (0.34 to 0.48) | 1.00 (0.90 to 1.09) | 0.03 |
| ridge_S | 0.51 (0.48 to 0.55) | 0.65 (0.61 to 0.69) | 0.14 (0.09 to 0.20) | 0.92 (0.76 to 1.11) | 0.02 |
| ridge_DS | 0.38 (0.36 to 0.41) | 0.49 (0.46 to 0.53) | 0.51 (0.44 to 0.56) | 0.99 (0.92 to 1.06) | 0.02 |
| gbm_DS | 0.40 (0.37 to 0.43) | 0.51 (0.48 to 0.55) | 0.47 (0.39 to 0.54) | 0.89 (0.81 to 0.97) | 0.02 |
| acsm_8kmh | 0.76 (0.71 to 0.81) | 0.96 (0.89 to 1.03) | -0.88 (-1.26 to -0.57) | 0.42 (0.35 to 0.49) | 0.56 |
| acsm_cal_8kmh | 0.47 (0.44 to 0.50) | 0.61 (0.57 to 0.65) | 0.25 (0.17 to 0.32) | 0.97 (0.81 to 1.15) | 0.02 |

Absolute predictions divided by body mass, scored against relative VO2 peak (consistency check):

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| mass_only | 6.74 (6.33 to 7.18) | 8.44 (7.94 to 8.97) | -0.00 (-0.08 to 0.06) | 0.51 (0.22 to 0.84) | 0.49 |
| acsm_cal | 6.41 (5.95 to 6.90) | 8.52 (7.83 to 9.21) | -0.02 (-0.18 to 0.12) | 0.49 (0.36 to 0.62) | 0.53 |
| ridge_D | 5.69 (5.34 to 6.06) | 7.23 (6.81 to 7.67) | 0.27 (0.20 to 0.33) | 0.92 (0.81 to 1.05) | 0.40 |
| ridge_DS | 5.16 (4.85 to 5.51) | 6.62 (6.21 to 7.04) | 0.38 (0.32 to 0.45) | 0.93 (0.84 to 1.02) | 0.36 |
| gbm_DS | 5.38 (5.04 to 5.71) | 6.86 (6.42 to 7.32) | 0.34 (0.26 to 0.41) | 0.81 (0.73 to 0.89) | 0.37 |

## Paired differences (participant-mean MAE; negative = first model better)

The first row is the primary test. All others are secondary and descriptive; the last two
check the ACSM running-equation assumption (breaths at >= 8 km/h only).

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS | ridge_D | -0.551 (-0.774 to -0.343) | supported |
| vo2peak_rel | ridge_DS | acsm_cal | -1.075 (-1.380 to -0.765) | supported |
| vo2peak_rel | gbm_DS | ridge_DS | +0.407 (+0.153 to +0.658) | reversed |
| vo2peak_rel | ridge_S | ridge_D | +0.040 (-0.309 to +0.373) | not supported |
| vo2peak_rel | acsm | mean | +2.076 (+1.415 to +2.699) | reversed |
| vo2peak_rel | acsm_8kmh | acsm | +1.008 (+0.489 to +1.524) | reversed |
| vo2peak_rel | acsm_cal_8kmh | acsm_cal | +0.009 (-0.153 to +0.167) | not supported |
| vo2peak_abs | ridge_DS | ridge_D | -0.040 (-0.056 to -0.024) | supported |
| vo2peak_abs | ridge_DS | acsm_cal | -0.081 (-0.106 to -0.058) | supported |
| vo2peak_abs | gbm_DS | ridge_DS | +0.016 (-0.001 to +0.034) | not supported |
| vo2peak_abs | ridge_S | ridge_D | +0.090 (+0.056 to +0.122) | reversed |
| vo2peak_abs | acsm | mean | +0.109 (+0.052 to +0.165) | reversed |
| vo2peak_abs | acsm_8kmh | acsm | +0.090 (+0.054 to +0.126) | reversed |
| vo2peak_abs | acsm_cal_8kmh | acsm_cal | +0.007 (-0.008 to +0.022) | not supported |

## Model carried to the sealed evaluation (Exp 013)

Simplest of acsm_cal, ridge_D, ridge_DS, gbm_DS within 0.25 mL/kg/min of the lowest
development MAE: **ridge_DS**.

| model | mae | within_margin |
| --- | --- | --- |
| acsm_cal | 6.16 | False |
| ridge_D | 5.64 | False |
| ridge_DS | 5.09 | True |
| gbm_DS | 5.50 | False |

## Spread across folds (participant-mean MAE)

| target | model | fold_0 | fold_1 | fold_2 | fold_3 | fold_4 | sd |
| --- | --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | acsm | 0.58 | 0.61 | 0.69 | 0.79 | 0.67 | 0.08 |
| vo2peak_abs | acsm_8kmh | 0.71 | 0.68 | 0.78 | 0.86 | 0.76 | 0.07 |
| vo2peak_abs | acsm_cal | 0.47 | 0.43 | 0.49 | 0.47 | 0.46 | 0.02 |
| vo2peak_abs | acsm_cal_8kmh | 0.50 | 0.46 | 0.48 | 0.46 | 0.47 | 0.02 |
| vo2peak_abs | gbm_DS | 0.37 | 0.43 | 0.42 | 0.40 | 0.38 | 0.03 |
| vo2peak_abs | mass_only | 0.52 | 0.47 | 0.49 | 0.46 | 0.52 | 0.03 |
| vo2peak_abs | mean | 0.59 | 0.54 | 0.53 | 0.53 | 0.61 | 0.04 |
| vo2peak_abs | ridge_D | 0.44 | 0.42 | 0.44 | 0.39 | 0.42 | 0.02 |
| vo2peak_abs | ridge_DS | 0.39 | 0.39 | 0.39 | 0.35 | 0.38 | 0.02 |
| vo2peak_abs | ridge_S | 0.53 | 0.51 | 0.49 | 0.50 | 0.53 | 0.02 |
| vo2peak_rel | acsm | 7.62 | 8.13 | 9.30 | 10.64 | 8.55 | 1.17 |
| vo2peak_rel | acsm_8kmh | 9.23 | 8.89 | 10.25 | 11.07 | 9.87 | 0.86 |
| vo2peak_rel | acsm_cal | 6.06 | 5.76 | 6.48 | 6.25 | 6.26 | 0.27 |
| vo2peak_rel | acsm_cal_8kmh | 6.44 | 5.94 | 6.29 | 5.89 | 6.32 | 0.24 |
| vo2peak_rel | gbm_DS | 5.17 | 5.89 | 5.87 | 5.44 | 5.10 | 0.37 |
| vo2peak_rel | mass_only | 6.85 | 6.31 | 6.62 | 6.27 | 6.91 | 0.30 |
| vo2peak_rel | mean | 7.04 | 6.36 | 7.01 | 6.45 | 7.08 | 0.35 |
| vo2peak_rel | ridge_D | 5.65 | 5.70 | 5.83 | 5.33 | 5.69 | 0.19 |
| vo2peak_rel | ridge_DS | 5.04 | 5.21 | 5.30 | 4.76 | 5.15 | 0.21 |
| vo2peak_rel | ridge_S | 5.76 | 5.65 | 5.85 | 5.33 | 5.82 | 0.21 |

## Bland-Altman (first test per participant; prediction − measured)

| target | model | n | bias | sd | loa_lo | loa_hi |
| --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | acsm | 553 | 0.35 | 0.79 | -1.19 | 1.89 |
| vo2peak_abs | acsm_8kmh | 553 | 0.56 | 0.78 | -0.97 | 2.09 |
| vo2peak_abs | acsm_cal | 553 | 0.01 | 0.60 | -1.17 | 1.20 |
| vo2peak_abs | acsm_cal_8kmh | 553 | 0.02 | 0.61 | -1.17 | 1.21 |
| vo2peak_abs | gbm_DS | 553 | 0.02 | 0.51 | -0.97 | 1.02 |
| vo2peak_abs | mass_only | 553 | 0.03 | 0.61 | -1.16 | 1.22 |
| vo2peak_abs | mean | 553 | 0.03 | 0.70 | -1.35 | 1.40 |
| vo2peak_abs | ridge_D | 553 | 0.03 | 0.53 | -1.01 | 1.08 |
| vo2peak_abs | ridge_DS | 553 | 0.03 | 0.49 | -0.93 | 0.99 |
| vo2peak_abs | ridge_S | 553 | 0.02 | 0.65 | -1.25 | 1.29 |
| vo2peak_rel | acsm | 553 | 4.53 | 10.46 | -15.97 | 25.03 |
| vo2peak_rel | acsm_8kmh | 553 | 7.26 | 10.01 | -12.36 | 26.87 |
| vo2peak_rel | acsm_cal | 553 | 0.29 | 7.81 | -15.03 | 15.61 |
| vo2peak_rel | acsm_cal_8kmh | 553 | 0.32 | 7.83 | -15.03 | 15.67 |
| vo2peak_rel | gbm_DS | 553 | 0.41 | 6.92 | -13.15 | 13.97 |
| vo2peak_rel | mass_only | 553 | 0.43 | 8.11 | -15.45 | 16.32 |
| vo2peak_rel | mean | 553 | 0.45 | 8.34 | -15.90 | 16.80 |
| vo2peak_rel | ridge_D | 553 | 0.41 | 7.10 | -13.51 | 14.33 |
| vo2peak_rel | ridge_DS | 553 | 0.35 | 6.46 | -12.31 | 13.02 |
| vo2peak_rel | ridge_S | 553 | 0.33 | 7.19 | -13.76 | 14.43 |

## Subgroups (relative, descriptive)

| by | group | participants | mae ridge_D | mae ridge_DS | mean_error ridge_D | mean_error ridge_DS |
| --- | --- | --- | --- | --- | --- | --- |
| age_band | 18-29 | 295 | 5.65 | 5.10 | 0.68 | 0.71 |
| age_band | 30-44 | 216 | 5.49 | 5.11 | -0.32 | -0.47 |
| age_band | 45+ | 42 | 6.29 | 4.86 | 1.48 | 1.56 |
| label_tertile | high | 184 | 6.53 | 5.80 | -6.27 | -4.98 |
| label_tertile | low | 185 | 7.16 | 6.16 | 6.44 | 5.33 |
| label_tertile | middle | 184 | 3.21 | 3.30 | 0.86 | 0.56 |
| protocol | ramp | 362 | 5.69 | 5.03 | 1.34 | 0.33 |
| protocol | step | 191 | 5.54 | 5.20 | -1.51 | 0.28 |
| sex | F | 65 | 4.92 | 4.80 | 0.40 | 0.34 |
| sex | M | 488 | 5.73 | 5.13 | 0.34 | 0.31 |

## Sensitivity analyses (pre-registered, descriptive; participant-mean MAE)

| scenario | target | tests | participants | mae_mean | mae_acsm_cal | mae_ridge_D | mae_ridge_DS | mae_gbm_DS | ridge_DS - ridge_D (95% CI) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cutoff 85% (common subset) | vo2peak_rel | 516 | 451 | 6.44 | 5.84 | 5.55 | 5.07 | 5.42 | -0.48 (-0.71 to -0.25) |
| cutoff 85% (common subset) | vo2peak_abs | 516 | 451 | 0.51 | 0.43 | 0.42 | 0.38 | 0.41 | -0.03 (-0.05 to -0.02) |
| cutoff 80% (common subset) | vo2peak_rel | 516 | 451 | 6.44 | 5.84 | 5.55 | 5.13 | 5.54 | -0.42 (-0.63 to -0.22) |
| cutoff 80% (common subset) | vo2peak_abs | 516 | 451 | 0.51 | 0.44 | 0.42 | 0.39 | 0.41 | -0.03 (-0.04 to -0.02) |
| cutoff 75% (common subset) | vo2peak_rel | 516 | 451 | 6.44 | 5.89 | 5.55 | 5.16 | 5.66 | -0.39 (-0.60 to -0.19) |
| cutoff 75% (common subset) | vo2peak_abs | 516 | 451 | 0.51 | 0.44 | 0.42 | 0.39 | 0.43 | -0.03 (-0.04 to -0.01) |
| maximal tests only | vo2peak_rel | 348 | 316 | 6.43 | 5.73 | 5.43 | 4.86 | 5.28 | -0.56 (-0.84 to -0.29) |
| maximal tests only | vo2peak_abs | 348 | 316 | 0.51 | 0.42 | 0.40 | 0.36 | 0.38 | -0.04 (-0.06 to -0.02) |
| first test per participant | vo2peak_rel | 553 | 553 | 6.72 | 6.14 | 5.59 | 5.04 | 5.45 | -0.54 (-0.78 to -0.33) |
| first test per participant | vo2peak_abs | 553 | 553 | 0.56 | 0.47 | 0.42 | 0.38 | 0.41 | -0.04 (-0.06 to -0.02) |
| ramp protocol | vo2peak_rel | 419 | 362 | 6.65 | 5.86 | 5.52 | 5.05 | 5.64 | -0.47 (-0.73 to -0.20) |
| ramp protocol | vo2peak_abs | 419 | 362 | 0.58 | 0.46 | 0.42 | 0.39 | 0.42 | -0.04 (-0.06 to -0.02) |
| step protocol | vo2peak_rel | 212 | 193 | 6.61 | 6.24 | 5.63 | 5.30 | 6.28 | -0.33 (-0.58 to -0.08) |
| step protocol | vo2peak_abs | 212 | 193 | 0.51 | 0.45 | 0.41 | 0.39 | 0.47 | -0.02 (-0.03 to -0.00) |

## Ridge coefficients (standardised inputs, relative target, mean of 5 outer folds)

| model | alpha | age | sex_female | weight | height | hr_start | hr_slope | speed_at_cutoff | protocol_ramp | missingindicator_hr_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge_D | 2.296 | -0.412 | -3.474 | -5.047 | 2.523 | nan | nan | nan | nan | nan |
| ridge_DS | 5.464 | -0.140 | -2.670 | -3.873 | 1.698 | 1.098 | 0.710 | 3.523 | -2.143 | -0.117 |
| ridge_S | 4.832 | nan | nan | nan | nan | 1.448 | 0.693 | 4.668 | -2.831 | -0.118 |

## Inputs

Missing share per feature (main cutoff):

| feature | missing_share |
| --- | --- |
| hr_start | 0.000 |
| hr_slope | 0.002 |
| speed_at_cutoff | 0.000 |
| protocol_ramp | 0.000 |
| acsm_rel | 0.006 |
| acsm_rel_8kmh | 0.076 |

| variable | count | mean | std | min | 10% | 50% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hr_start | 631.00 | 92.90 | 16.61 | 41.00 | 70.50 | 93.50 | 113.00 | 139.00 |
| hr_slope | 630.00 | 9.68 | 3.87 | 0.16 | 6.26 | 8.88 | 14.11 | 42.18 |
| speed_at_cutoff | 631.00 | 11.41 | 2.17 | 7.00 | 8.60 | 11.35 | 14.10 | 18.75 |
| protocol_ramp | 631.00 | 0.66 | 0.47 | 0.00 | 0.00 | 1.00 | 1.00 | 1.00 |
| acsm_rel | 627.00 | 52.29 | 10.22 | 31.73 | 39.28 | 52.05 | 65.23 | 94.85 |
| acsm_rel_8kmh | 583.00 | 55.49 | 9.30 | 33.79 | 43.76 | 54.91 | 67.56 | 90.20 |
| running_seconds | 631.00 | 300.68 | 130.48 | 62.00 | 124.00 | 304.00 | 469.00 | 745.00 |
| age | 631.00 | 30.86 | 9.11 | 18.00 | 20.60 | 28.80 | 43.10 | 63.00 |
| weight | 631.00 | 74.89 | 11.50 | 41.90 | 61.00 | 74.00 | 88.60 | 135.00 |
| height | 631.00 | 175.42 | 7.47 | 151.00 | 165.60 | 176.00 | 184.60 | 201.00 |
| sex_female | 631.00 | 0.12 | 0.33 | 0.00 | 0.00 | 0.00 | 1.00 | 1.00 |
| vo2peak_rel | 631.00 | 47.70 | 8.54 | 27.84 | 36.84 | 47.57 | 58.20 | 84.80 |
| vo2peak_abs | 631.00 | 3.55 | 0.71 | 1.35 | 2.56 | 3.62 | 4.40 | 6.15 |

Participant-level features and predictions: `data/phase2/exp010/` (git-ignored); hashes in its
`manifest.json`. Figure: `figures/calibration_deciles.png`.

Run: `python -m fitrec.vo2.exp010` (58 s).

## Interpretation (written after the run)

**What was measured.** Every number here is scored against **measured VO2 peak**: the most
oxygen each runner used in a 10-breath window, measured by gas analysis during the test. Only
55% of the tests show clear signs of a true maximum. For the rest, the measured peak is
probably below the runner's real VO2 max. No model here estimates VO2 max. The models
estimate the lab's VO2 peak from information available before the test gets hard.

**The primary question: yes, submaximal heart rate and speed add information.**
- On this cohort, measured VO2 peak averages 47.7 mL/kg/min with a standard deviation of 8.5.
- Error of each approach:
  - guessing everyone's average: about 6.8 mL/kg/min;
  - age, sex, mass and height alone (`ridge_D`): 5.64;
  - adding four numbers from the easy part of the test (resting HR, how fast HR climbs with
    speed, the speed where HR reaches 85% of predicted max, and protocol type): 5.09.
- That is 0.55 mL/kg/min better (95% interval 0.34 to 0.77), about 10% lower error. The share
  of variation explained rises from 27% to 40%.
- The pre-registered rule called this **supported**.
- The gain is consistent:
  - every outer fold;
  - maximal tests only;
  - first test per person;
  - ramp and step protocols separately;
  - absolute VO2 peak in L/min.

**It is not only the hard end of the window.** The pre-registered sensitivity analysis
recomputed the features at 80% and 75% of predicted maximum HR. The gain shrinks a little but
stays clear of zero: −0.48, −0.42 and −0.39 mL/kg/min at 85%, 80% and 75%, on the same 516
tests. Information about VO2 peak is already present at moderate effort.

**The textbook method does poorly here.**
- ACSM extrapolation (HR against the oxygen cost of each speed, extended to age-predicted
  maximum HR) is worse than guessing the average: 8.9 against 6.8 mL/kg/min.
  - It overestimates by 4.5 mL/kg/min on average.
  - Its predictions spread far too widely (calibration slope 0.31).
- Recalibrated on training data, it improves to 6.2, still worse than demographics alone.
- Using only breaths at 8 km/h and above, where the running equation unambiguously applies,
  changes nothing after calibration (6.17 against 6.16). The gait and grade assumptions
  (§13.2) are therefore not what holds it back. Likely causes are HR lag on ramps, which
  breaks the steady-state assumption, and the roughly 10 bpm error in age-predicted maximum
  HR.

**Simple beats complex.** Gradient boosting on the same inputs is worse than ridge
regression (5.50 against 5.09). With about 550 people, a linear model is the better choice.

**Heart rate and demographics carry different information.** HR-speed features alone
(`ridge_S`, 5.68) do about as well as demographics alone (5.64). Combined, they do clearly
better than either.

**Individual estimates are still rough.**
- For a single person, the 95% limits of agreement for the best model run from 12 mL/kg/min
  too low to 13 too high.
- Predictions are pulled toward the average (regression to the mean):
  - the fittest third are under-predicted by about 5 mL/kg/min on average;
  - the least fit third are over-predicted by about 5.
- This is a population-level result. It is not an accurate personal test.

**Which input matters.** `speed_at_cutoff` has the largest submaximal coefficient: +3.5
mL/kg/min per standard deviation of speed. That fits the pre-registered warning that it is
the input closest to a performance measure. The ramp-protocol term is −2.1, consistent with
HR lagging speed on continuous ramps.

**Context.** Rosoł et al. (2024) reported an MAE of 4.63 mL/kg/min on this dataset, using
ventilation and breathing-rate features as well as HR. Those come from the gas mask, and a
watch cannot measure them. Their cohort filter and validation also differ, so the numbers
are not directly comparable. Our models use only what a chest strap and treadmill speed
provide.

**Carried forward.** Under the pre-registered rule, `ridge_DS` goes to the one-time sealed
evaluation (Exp 013); no other model is within 0.25 mL/kg/min of it.
- Exp 013 needs stage-level counterparts of the four features to run on Trinity, which
  reports one HR value per stage.
- These are cross-validated development results from one lab with ECG-grade HR and treadmill
  speed. They are not yet evidence about watches or outdoor runs.
