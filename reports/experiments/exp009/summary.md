# Experiment 009: Phase 2 cohorts, labels and splits

Pre-registered in `configs/exp009.json`; run at commit `556b62ed55c586cb6c8bbeb38df8511acc057afd`. No model was
trained. This experiment freezes the Phase 2 data rules. The raw files matched their recorded
SHA-256 hashes.

## Frozen rules

- **Label**: relative VO2 peak (mL/kg/min), the highest mean of 10 consecutive
  valid breaths between the start of the test and the last breath at its maximum speed,
  divided by body mass (TCD's own definition uses 10 breaths). Absolute VO2 peak (L/min) is
  secondary. Maximality is recorded, never used to exclude: RER at the peak window
  >= 1.10, and peak HR >= 95% of 208 - 0.7 x age.
- **Input window (VO2-free)**: from the start of the test until the rolling median of
  10 HR values first reaches 85% of 208 - 0.7 x age. For
  TCD, the stages before the first stage at or above that HR. No gas, lactate, body-fat, peak
  speed or test-duration variable may be an input.
- **Cohort**: adults (age >= 18); HR outside 40-230 bpm and VO2 or VCO2
  outside 100-8000 mL/min set missing; a test needs at least
  80% valid VO2 breaths in the exercise phase and valid HR in the input window,
  and at least 60 s at >= 6.5 km/h before the cutoff.
- **Splits**: Málaga participants (all 857, before exclusions) assigned
  by a seeded hash (seed 9) within sex x first-test protocol strata: 20% to a
  sealed internal test set, the rest to 5 CV folds. All repeat tests of a participant
  share one split. TCD is entirely sealed for external validation.

## Málaga (development and internal test)

| step | removed_tests | tests | participants |
| --- | --- | --- | --- |
| all tests | 0 | 992 | 857 |
| excluded: no_breaths | 0 | 992 | 857 |
| excluded: minor | 145 | 847 | 737 |
| excluded: vo2_missing | 9 | 838 | 728 |
| excluded: cutoff_not_reached | 3 | 835 | 725 |
| excluded: short_input | 34 | 801 | 694 |
| excluded: hr_missing | 0 | 801 | 694 |

Eligible tests per participant:

| tests_per_participant | participants |
| --- | --- |
| 1 | 605 |
| 2 | 74 |
| 3 | 13 |
| 4 | 1 |
| 5 | 1 |

| split | participants | tests | female_share | ramp_share | median_age |
| --- | --- | --- | --- | --- | --- |
| 0 | 109 | 133 | 0.13 | 0.63 | 28.30 |
| 1 | 111 | 122 | 0.10 | 0.66 | 29.65 |
| 2 | 108 | 121 | 0.10 | 0.68 | 29.80 |
| 3 | 114 | 129 | 0.11 | 0.67 | 28.10 |
| 4 | 111 | 126 | 0.14 | 0.69 | 27.85 |
| test | 141 | 170 | 0.16 | 0.64 | 30.95 |

Development set: 631 tests from 553 participants. Sealed internal test:
170 tests from 141 participants (labels not computed).

### Development set only: input window

| measure | n | mean | sd | p10 | median | p90 |
| --- | --- | --- | --- | --- | --- | --- |
| window_seconds | 631.00 | 602.58 | 168.14 | 389.00 | 592.00 | 829.00 |
| running_seconds | 631.00 | 300.68 | 130.48 | 124.00 | 304.00 | 469.00 |
| window_speeds | 631.00 | 36.71 | 28.38 | 5.00 | 35.00 | 74.00 |

### Development set only: label

Computed after the splits were fixed; the splits use no measurement.

| group | n | mean | sd | p10 | median | p90 |
| --- | --- | --- | --- | --- | --- | --- |
| all | 631.00 | 47.70 | 8.54 | 36.84 | 47.57 | 58.20 |
| female | 76.00 | 40.92 | 6.46 | 31.38 | 41.08 | 48.13 |
| male | 555.00 | 48.63 | 8.37 | 37.71 | 48.81 | 58.91 |
| absolute_L_min | 631.00 | 3.55 | 0.71 | 2.56 | 3.62 | 4.40 |

Share of development tests meeting each maximality criterion:

| rer_criterion | hr_criterion | both | tests |
| --- | --- | --- | --- |
| 0.63 | 0.84 | 0.55 | 631 |

## TCD (sealed external set)

Running tests only. Participants are reconstructed as unique (gender, date of birth)
pairs; the date of birth is never stored. The label sheet and the summary's VO2 max column
were not read.

| step | removed_tests | tests | participants |
| --- | --- | --- | --- |
| all tests | 0 | 284 | 179 |
| excluded: identity_unknown | 1 | 283 | 178 |
| excluded: minor | 17 | 266 | 170 |
| excluded: cutoff_not_reached | 0 | 266 | 170 |
| excluded: few_stages | 26 | 240 | 158 |

| tests | participants | female_share | median_age | median_input_stages | rest_hr_share | header_actual_power | header_velocity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 240 | 158 | 0.34 | 29.58 | 3.00 | 1.00 | 265 | 18 |

## Notes

- Málaga stores speed only: treadmill grade is not recorded, so it is treated as constant.
- TCD running files label the speed column "Actual Power" in 265 of
  283 files; its values are treadmill speeds in km/h,
  and it is read as speed.
- TCD gives one HR value per stage (end of a 3-minute stage); Málaga gives one per breath.
  Any model meant for external validation must use features computable from stage values.
- Participant-level outputs: `data/phase2/exp009/` (git-ignored). Output hashes are in its
  `manifest.json`.

Run: `python -m fitrec.vo2.exp009` (11 s).
