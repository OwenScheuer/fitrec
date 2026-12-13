# Experiment 013: Málaga internal test set

Frozen models fitted on Málaga development participants only; no refitting. Label: measured VO2 peak.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS` − `ridge_D`, participant-mean MAE: **-0.368 mL/kg/min** (95%
participant bootstrap interval -0.765 to +0.042). Verdict: **not supported**.

## Relative VO2 peak (mL/kg/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS | 5.26 (4.52 to 6.06) | 7.15 (5.94 to 8.59) | 0.28 (0.04 to 0.46) | 0.94 (0.70 to 1.15) | 2.42 |
| ridge_D | 5.62 (4.96 to 6.41) | 7.26 (6.18 to 8.54) | 0.26 (0.04 to 0.43) | 1.06 (0.82 to 1.30) | 2.50 |
| acsm_cal | 6.11 (5.31 to 6.96) | 8.00 (6.86 to 9.24) | 0.10 (-0.06 to 0.22) | 1.18 (0.68 to 1.69) | 2.39 |

## Absolute VO2 peak (L/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS | 0.39 (0.34 to 0.45) | 0.53 (0.44 to 0.63) | 0.46 (0.24 to 0.61) | 0.94 (0.79 to 1.07) | 0.18 |
| ridge_D | 0.42 (0.37 to 0.48) | 0.54 (0.47 to 0.63) | 0.43 (0.23 to 0.57) | 0.97 (0.84 to 1.10) | 0.18 |
| acsm_cal | 0.46 (0.41 to 0.53) | 0.60 (0.52 to 0.70) | 0.30 (0.11 to 0.42) | 1.13 (0.85 to 1.45) | 0.19 |

## Paired differences (negative = first model better)

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS | ridge_D | -0.368 (-0.765 to +0.042) | not supported |
| vo2peak_rel | ridge_DS | acsm_cal | -0.857 (-1.473 to -0.253) | supported |
| vo2peak_abs | ridge_DS | ridge_D | -0.027 (-0.055 to +0.002) | not supported |
| vo2peak_abs | ridge_DS | acsm_cal | -0.071 (-0.124 to -0.020) | supported |

## Bland-Altman (first test per participant; prediction − measured)

| target | model | n | bias | sd | loa_lo | loa_hi |
| --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | acsm_cal | 141 | 0.19 | 0.59 | -0.96 | 1.33 |
| vo2peak_abs | ridge_D | 141 | 0.19 | 0.52 | -0.83 | 1.21 |
| vo2peak_abs | ridge_DS | 141 | 0.18 | 0.51 | -0.82 | 1.18 |
| vo2peak_rel | acsm_cal | 141 | 2.38 | 7.89 | -13.08 | 17.84 |
| vo2peak_rel | ridge_D | 141 | 2.54 | 7.01 | -11.19 | 16.27 |
| vo2peak_rel | ridge_DS | 141 | 2.45 | 6.96 | -11.20 | 16.10 |

## malaga cohort

| tests | participants | female_share | maximal_share |
| --- | --- | --- | --- |
| 170 | 141 | 0.16 | 0.51 |
