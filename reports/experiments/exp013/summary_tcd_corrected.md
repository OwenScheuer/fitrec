# Experiment 013: TCD (external)

Frozen external models fitted on the 572 stage-eligible Málaga development tests only; no refitting or recalibration. Label: TCD's reported VO2 peak.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS_stage_ext` − `ridge_D_stage`, participant-mean MAE: **-5.218 mL/kg/min** (95%
participant bootstrap interval -5.650 to -4.767). Verdict: **supported**.

## Relative VO2 peak (mL/kg/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS_stage_ext | 8.93 (8.11 to 9.82) | 10.60 (9.41 to 12.06) | -0.23 (-0.66 to 0.01) | 1.18 (1.04 to 1.33) | -8.26 |
| ridge_D_stage | 14.15 (13.17 to 15.08) | 15.53 (14.47 to 16.55) | -1.64 (-2.86 to -0.83) | 1.37 (1.11 to 1.64) | -13.68 |

## Absolute VO2 peak (L/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_DS_stage_ext | 0.56 (0.51 to 0.62) | 0.68 (0.60 to 0.77) | 0.42 (0.29 to 0.51) | 1.17 (1.09 to 1.26) | -0.51 |
| ridge_D_stage | 0.91 (0.84 to 0.98) | 1.01 (0.94 to 1.09) | -0.30 (-0.66 to -0.05) | 1.30 (1.19 to 1.43) | -0.88 |

## Paired differences (negative = first model better)

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS_stage_ext | ridge_D_stage | -5.218 (-5.650 to -4.767) | supported |
| vo2peak_abs | ridge_DS_stage_ext | ridge_D_stage | -0.351 (-0.384 to -0.317) | supported |

## Bland-Altman (first test per participant; prediction − measured)

| target | model | n | bias | sd | loa_lo | loa_hi |
| --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | ridge_DS_stage_ext | 157 | -0.51 | 0.44 | -1.38 | 0.36 |
| vo2peak_abs | ridge_D_stage | 157 | -0.88 | 0.50 | -1.85 | 0.10 |
| vo2peak_rel | ridge_DS_stage_ext | 157 | -8.28 | 6.72 | -21.45 | 4.90 |
| vo2peak_rel | ridge_D_stage | 157 | -13.65 | 7.40 | -28.14 | 0.84 |

## tcd corrected label check

| unit_rule | label_missing_excluded | of_which_non_numeric | tests | participants | sheet3_available | sheet3_equal_within_0.1 |
| --- | --- | --- | --- | --- | --- | --- |
| mL/kg/min | 6 | 1 | 234 | 157 | 234 | 1.00 |

## tcd corrected by sex

| target | model | sex | tests | mae_tests | mean_error |
| --- | --- | --- | --- | --- | --- |
| vo2peak_abs | ridge_DS_stage_ext | F | 74 | 0.48 | -0.38 |
| vo2peak_abs | ridge_DS_stage_ext | M | 160 | 0.64 | -0.63 |
| vo2peak_abs | ridge_D_stage | F | 74 | 0.77 | -0.71 |
| vo2peak_abs | ridge_D_stage | M | 160 | 1.06 | -1.06 |
| vo2peak_rel | ridge_DS_stage_ext | F | 74 | 9.49 | -8.19 |
| vo2peak_rel | ridge_DS_stage_ext | M | 160 | 9.38 | -9.24 |
| vo2peak_rel | ridge_D_stage | F | 74 | 14.22 | -13.23 |
| vo2peak_rel | ridge_D_stage | M | 160 | 15.40 | -15.40 |

## tcd corrected unit check

| feature | tcd_median | development_median | ok |
| --- | --- | --- | --- |
| age | 29.58 | 28.20 | True |
| sex_female | 0.00 | 0.00 | True |
| weight | 66.60 | 74.20 | True |
| height | 176.00 | 176.00 | True |
| hr_slope_stage | 8.01 | 8.20 | True |
| speed_at_cutoff_stage | 14.51 | 11.64 | True |
| protocol_ramp | 0.00 | 1.00 | True |
