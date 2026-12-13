# Exp 013 preparation: the cost of TCD's stage format (Málaga development folds only)

Run at commit `1c0530ef06e276bb78ec49574f4c3996d22b0d96`. No sealed data was read. Settings fixed in `configs/exp013.json`
(`stage_check`) before this ran.

TCD's format is simulated on Málaga development tests:
- **Stages.** 1 km/h speed bands from the first running speed (TCD
  steps by at least 1 km/h). Each stage's speed and HR are averaged over its final third,
  as TCD averages the final minute of each 3-minute stage.
- **Cutoff.** Applied at stage level, as in Exp 009's TCD rule: input stages come before the
  first stage whose HR reaches 85% of 208 − 0.7 × age, and at least
  2 are required.
- **`speed_at_cutoff_stage`** is interpolated between the last input stage and the crossing
  stage.
- **`hr_start`** stays Exp 010's definition; TCD will use its standing resting HR.

The comparison is on the same tests, by 5-fold participant-grouped cross-validation, with Exp
010's ridge settings.

| development tests | crossed at stage level | stage-eligible | step-protocol stage-eligible |
| --- | --- | --- | --- |
| 631 | 629 | 572 | 187 |

## Relative VO2 peak, participant-mean MAE (95% CI), mL/kg/min

| subset | tests | participants | ridge_D | ridge_DS | ridge_DS_stage |
| --- | --- | --- | --- | --- | --- |
| stage-eligible development tests | 572 | 501 | 5.54 (5.17-5.92) | 5.01 (4.68-5.34) | 4.99 (4.66-5.32) |
| step protocol only | 187 | 172 | 5.28 (4.67-5.92) | 4.93 (4.34-5.54) | 4.97 (4.36-5.60) |

## Paired differences (negative = first model better)

| subset | target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- | --- |
| stage-eligible development tests | vo2peak_rel | ridge_DS_stage | ridge_D | -0.552 (-0.770 to -0.337) | supported |
| stage-eligible development tests | vo2peak_rel | ridge_DS_stage | ridge_DS | -0.014 (-0.100 to +0.076) | not supported |
| stage-eligible development tests | vo2peak_rel | ridge_DS | ridge_D | -0.538 (-0.761 to -0.323) | supported |
| stage-eligible development tests | vo2peak_abs | ridge_DS_stage | ridge_D | -0.041 (-0.057 to -0.026) | supported |
| stage-eligible development tests | vo2peak_abs | ridge_DS_stage | ridge_DS | -0.002 (-0.009 to +0.004) | not supported |
| stage-eligible development tests | vo2peak_abs | ridge_DS | ridge_D | -0.039 (-0.055 to -0.023) | supported |
| step protocol only | vo2peak_rel | ridge_DS_stage | ridge_D | -0.304 (-0.599 to -0.032) | supported |
| step protocol only | vo2peak_rel | ridge_DS_stage | ridge_DS | +0.040 (-0.077 to +0.147) | not supported |
| step protocol only | vo2peak_rel | ridge_DS | ridge_D | -0.344 (-0.638 to -0.062) | supported |
| step protocol only | vo2peak_abs | ridge_DS_stage | ridge_D | -0.023 (-0.043 to -0.005) | supported |
| step protocol only | vo2peak_abs | ridge_DS_stage | ridge_DS | -0.002 (-0.008 to +0.005) | not supported |
| step protocol only | vo2peak_abs | ridge_DS | ridge_D | -0.022 (-0.041 to -0.003) | supported |

## Agreement of stage and breath features (stage-eligible tests)

| feature | correlation_breath_vs_stage |
| --- | --- |
| hr_slope | 0.702 |
| speed_at_cutoff | 0.959 |

| feature | count | mean | std | min | 10% | 50% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| n_stages | 572.00 | 10.62 | 2.19 | 3.00 | 8.00 | 11.00 | 13.00 | 17.00 |
| n_input_stages | 572.00 | 5.03 | 2.03 | 2.00 | 2.00 | 5.00 | 8.00 | 12.00 |
| hr_slope | 572.00 | 9.25 | 3.33 | 0.16 | 6.23 | 8.69 | 12.93 | 42.18 |
| hr_slope_stage | 572.00 | 8.81 | 3.55 | -0.92 | 5.46 | 8.20 | 12.84 | 31.88 |
| speed_at_cutoff | 572.00 | 11.75 | 1.98 | 7.80 | 9.10 | 11.72 | 14.30 | 18.75 |
| speed_at_cutoff_stage | 572.00 | 11.80 | 2.03 | 8.29 | 9.22 | 11.64 | 14.45 | 18.93 |

## Post-hoc check: 2 km/h stages (added after seeing the result above)

The 1 km/h simulation gives a median of 5 input stages; TCD has 3. This was rerun with 2 km/h
stages, which gives a median of 3 input stages on 438 tests. Tests with fewer stages drop out,
so this subset is selected. Table: `tables/stage_check_posthoc_2kmh.csv`.

- Relative VO2 peak MAE: `ridge_D` 5.39, `ridge_DS` 4.95, `ridge_DS_stage` 4.97.
- Stage against breath: +0.025 (−0.094 to +0.148).
- Stage against demographics: −0.42 (−0.63 to −0.19).

This does not change the frozen TCD model, which uses 1 km/h as pre-specified.
