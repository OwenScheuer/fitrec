# Experiment 013 (DRY RUN on development fold 0): Málaga internal test set

Frozen models fitted on Málaga development participants only; no refitting. Label: measured VO2 peak.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS` − `ridge_D`, participant-mean MAE: **-0.612 mL/kg/min** (95%
participant bootstrap interval -1.012 to -0.208). Verdict: **supported**.

## Relative VO2 peak (mL/kg/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS | 5.04 (4.38 to 5.78) | 6.37 (5.63 to 7.13) | 0.44 (0.28 to 0.55) | 1.02 (0.81 to 1.23) | -0.19 |
| ridge_D | 5.65 (4.95 to 6.44) | 7.05 (6.24 to 7.86) | 0.31 (0.15 to 0.45) | 0.94 (0.72 to 1.16) | -0.35 |
| acsm_cal | 6.06 (5.29 to 6.91) | 7.59 (6.69 to 8.46) | 0.20 (0.09 to 0.29) | 1.73 (1.18 to 2.29) | -0.55 |

## Absolute VO2 peak (L/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS | 0.39 (0.34 to 0.45) | 0.50 (0.43 to 0.56) | 0.55 (0.40 to 0.65) | 1.13 (0.95 to 1.31) | -0.01 |
| ridge_D | 0.44 (0.38 to 0.50) | 0.54 (0.48 to 0.61) | 0.47 (0.30 to 0.58) | 1.17 (0.96 to 1.36) | -0.02 |
| acsm_cal | 0.47 (0.41 to 0.53) | 0.59 (0.51 to 0.66) | 0.38 (0.23 to 0.48) | 1.47 (1.12 to 1.79) | -0.02 |

## Paired differences (negative = first model better)

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS | ridge_D | -0.612 (-1.012 to -0.208) | supported |
| vo2peak_rel | ridge_DS | acsm_cal | -1.024 (-1.749 to -0.334) | supported |
| vo2peak_abs | ridge_DS | ridge_D | -0.044 (-0.072 to -0.016) | supported |
| vo2peak_abs | ridge_DS | acsm_cal | -0.079 (-0.127 to -0.029) | supported |

## Bland-Altman (first test per participant; prediction − measured)

| target | model | n | bias | sd | loa_lo | loa_hi |
| --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | acsm_cal | 109 | -0.02 | 0.58 | -1.16 | 1.12 |
| vo2peak_abs | ridge_D | 109 | -0.02 | 0.54 | -1.06 | 1.03 |
| vo2peak_abs | ridge_DS | 109 | -0.01 | 0.49 | -0.97 | 0.96 |
| vo2peak_rel | acsm_cal | 109 | -0.54 | 7.51 | -15.26 | 14.18 |
| vo2peak_rel | ridge_D | 109 | -0.32 | 6.95 | -13.94 | 13.31 |
| vo2peak_rel | ridge_DS | 109 | -0.17 | 6.29 | -12.51 | 12.16 |

## malaga dryrun cohort

| tests | participants | female_share | maximal_share |
| --- | --- | --- | --- |
| 133 | 109 | 0.13 | 0.53 |
