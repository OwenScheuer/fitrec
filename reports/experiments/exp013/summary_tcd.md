> **INVALID RUN (2026-11-10). Do not interpret.** TCD records height in metres and Málaga in centimetres. The evaluation code passed TCD heights unconverted to models trained on centimetres, so every prediction is meaningless (demographics-only mean error −60 mL/kg/min). The verdict below is an artefact of that error, not a finding. See deviation 13.4 in `docs/phase2/exp013_preregistration.md`.

# Experiment 013: TCD (external)

Frozen external models fitted on the 572 stage-eligible Málaga development tests only; no refitting or recalibration. Label: TCD's reported VO2 peak.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS_stage_ext` − `ridge_D_stage`, participant-mean MAE: **-20.085 mL/kg/min** (95%
participant bootstrap interval -20.592 to -19.518). Verdict: **supported**.

## Relative VO2 peak (mL/kg/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS_stage_ext | 40.55 (39.73 to 41.38) | 40.96 (40.14 to 41.78) | -17.35 (-26.83 to -10.83) | 1.32 (1.15 to 1.49) | -40.39 |
| ridge_D_stage | 60.63 (59.39 to 61.80) | 61.14 (60.04 to 62.24) | -39.89 (-61.18 to -25.41) | 1.39 (1.01 to 1.79) | -60.63 |

## Absolute VO2 peak (L/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS_stage_ext | 3.68 (3.61 to 3.75) | 3.72 (3.65 to 3.79) | -16.44 (-21.80 to -12.35) | 1.44 (1.34 to 1.55) | -3.68 |
| ridge_D_stage | 5.05 (4.96 to 5.14) | 5.08 (4.99 to 5.17) | -31.59 (-41.53 to -24.03) | 1.81 (1.63 to 2.00) | -5.05 |

## Paired differences (negative = first model better)

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS_stage_ext | ridge_D_stage | -20.085 (-20.592 to -19.518) | supported |
| vo2peak_abs | ridge_DS_stage_ext | ridge_D_stage | -1.363 (-1.398 to -1.331) | supported |

## Bland-Altman (first test per participant; prediction − measured)

| target | model | n | bias | sd | loa_lo | loa_hi |
| --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | ridge_DS_stage_ext | 157 | -3.68 | 0.50 | -4.67 | -2.70 |
| vo2peak_abs | ridge_D_stage | 157 | -5.04 | 0.60 | -6.22 | -3.87 |
| vo2peak_rel | ridge_DS_stage_ext | 157 | -40.40 | 6.87 | -53.86 | -26.94 |
| vo2peak_rel | ridge_D_stage | 157 | -60.59 | 7.93 | -76.13 | -45.06 |

## tcd label check

| unit_rule | label_missing_excluded | of_which_non_numeric | tests | participants | sheet3_available | sheet3_equal_within_0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| mL/kg/min | 6 | 1 | 234 | 157 | 234 | 1.00 |

## tcd by sex

| target | model | sex | tests | mae_tests | mean_error |
| --- | --- | --- | --- | --- | --- |
| vo2peak_abs | ridge_DS_stage_ext | F | 74 | 3.42 | -3.42 |
| vo2peak_abs | ridge_DS_stage_ext | M | 160 | 3.89 | -3.89 |
| vo2peak_abs | ridge_D_stage | F | 74 | 4.69 | -4.69 |
| vo2peak_abs | ridge_D_stage | M | 160 | 5.35 | -5.35 |
| vo2peak_rel | ridge_DS_stage_ext | F | 74 | 39.24 | -38.90 |
| vo2peak_rel | ridge_DS_stage_ext | M | 160 | 42.30 | -42.30 |
| vo2peak_rel | ridge_D_stage | F | 74 | 58.11 | -58.11 |
| vo2peak_rel | ridge_D_stage | M | 160 | 63.73 | -63.73 |
