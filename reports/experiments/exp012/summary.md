# Experiment 012: does the Phase 1 network transfer to VO2 peak?

Pre-registered in `docs/phase2/exp012_preregistration.md` and `configs/exp012.json`; run at
commit `4c056488168cc99b60df97ea6fcf64d8c16e2fc7`. Málaga development folds 0-4 only: 631 tests from
553 participants. The Málaga internal test set, TCD and Phase 1's test
athletes were not opened. The label is **measured VO2 peak**, not VO2 max.

Phase 1's chosen network (`MLP_feat`) needs earlier workouts, which Málaga does not have, so it
was not used (§2 of the pre-registration). The transferred network is Exp 003's population
Model A. All five of its fold models reproduced Exp 003's recorded 10 km/h prediction to within
0.001 bpm before any Málaga data was read.

## Primary result (pre-registered, relative VO2 peak)

`ridge_DS_fitrec` − `ridge_DS_inhouse`: **-0.006 mL/kg/min** (95% participant bootstrap
interval -0.032 to +0.021). Verdict: **not supported**.

Transfer also had to beat the existing baseline: `ridge_DS_fitrec` − `ridge_DS` = +0.003
(-0.013 to +0.020), not supported. **Transfer useful by the pre-registered criterion:
no.**

## Relative VO2 peak (mL/kg/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_D | 5.64 (5.28 to 5.98) | 7.20 (6.75 to 7.62) | 0.27 (0.21 to 0.33) | 0.96 (0.84 to 1.09) | 0.35 |
| ridge_D_inhouse | 5.38 (5.02 to 5.72) | 6.92 (6.48 to 7.36) | 0.33 (0.26 to 0.39) | 0.98 (0.88 to 1.09) | 0.35 |
| ridge_D_fitrec | 5.32 (4.96 to 5.66) | 6.87 (6.42 to 7.31) | 0.34 (0.27 to 0.40) | 0.97 (0.86 to 1.08) | 0.31 |
| ridge_DS | 5.09 (4.76 to 5.42) | 6.56 (6.13 to 6.98) | 0.40 (0.33 to 0.46) | 0.98 (0.89 to 1.07) | 0.31 |
| ridge_DS_random | 5.09 (4.76 to 5.42) | 6.55 (6.13 to 6.97) | 0.40 (0.33 to 0.46) | 0.96 (0.88 to 1.04) | 0.29 |
| ridge_DS_inhouse | 5.10 (4.77 to 5.42) | 6.56 (6.13 to 6.99) | 0.40 (0.33 to 0.46) | 0.98 (0.90 to 1.07) | 0.37 |
| ridge_DS_fitrec | 5.09 (4.76 to 5.42) | 6.56 (6.12 to 6.99) | 0.40 (0.33 to 0.45) | 0.99 (0.90 to 1.07) | 0.31 |

## Absolute VO2 peak (L/min)

| model | MAE (95% CI) | RMSE | R² | calibration slope | mean error |
| --- | --- | --- | --- | --- | --- |
| ridge_D | 0.42 (0.40 to 0.45) | 0.54 (0.50 to 0.57) | 0.42 (0.34 to 0.48) | 1.00 (0.90 to 1.09) | 0.03 |
| ridge_D_inhouse | 0.40 (0.37 to 0.43) | 0.51 (0.48 to 0.55) | 0.46 (0.39 to 0.52) | 1.01 (0.93 to 1.09) | 0.03 |
| ridge_D_fitrec | 0.40 (0.37 to 0.42) | 0.51 (0.48 to 0.54) | 0.47 (0.40 to 0.53) | 1.00 (0.92 to 1.08) | 0.02 |
| ridge_DS | 0.38 (0.36 to 0.41) | 0.49 (0.46 to 0.53) | 0.51 (0.44 to 0.57) | 0.99 (0.92 to 1.06) | 0.02 |
| ridge_DS_random | 0.38 (0.36 to 0.41) | 0.49 (0.46 to 0.53) | 0.51 (0.44 to 0.56) | 0.98 (0.91 to 1.05) | 0.02 |
| ridge_DS_inhouse | 0.38 (0.36 to 0.41) | 0.49 (0.46 to 0.53) | 0.50 (0.44 to 0.56) | 0.99 (0.92 to 1.06) | 0.03 |
| ridge_DS_fitrec | 0.38 (0.36 to 0.41) | 0.49 (0.46 to 0.53) | 0.50 (0.44 to 0.56) | 1.00 (0.93 to 1.08) | 0.02 |

## Paired differences (negative = first model better)

The first row is the primary test, and the second is the extra condition for calling transfer
useful. The rest are descriptive.

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | ridge_DS_fitrec | ridge_DS_inhouse | -0.006 (-0.032 to +0.021) | not supported |
| vo2peak_rel | ridge_DS_fitrec | ridge_DS | +0.003 (-0.013 to +0.020) | not supported |
| vo2peak_rel | ridge_DS_fitrec | ridge_DS_random | -0.002 (-0.057 to +0.051) | not supported |
| vo2peak_rel | ridge_D_fitrec | ridge_D_inhouse | -0.056 (-0.098 to -0.013) | supported |
| vo2peak_rel | ridge_DS_inhouse | ridge_DS | +0.009 (-0.015 to +0.032) | not supported |
| vo2peak_rel | ridge_D_fitrec | ridge_D | -0.318 (-0.481 to -0.159) | supported |
| vo2peak_abs | ridge_DS_fitrec | ridge_DS_inhouse | -0.001 (-0.003 to +0.001) | not supported |
| vo2peak_abs | ridge_DS_fitrec | ridge_DS | -0.001 (-0.003 to +0.001) | not supported |
| vo2peak_abs | ridge_DS_fitrec | ridge_DS_random | -0.001 (-0.005 to +0.003) | not supported |
| vo2peak_abs | ridge_D_fitrec | ridge_D_inhouse | -0.004 (-0.007 to -0.001) | supported |
| vo2peak_abs | ridge_DS_inhouse | ridge_DS | +0.001 (-0.001 to +0.002) | not supported |
| vo2peak_abs | ridge_D_fitrec | ridge_D | -0.026 (-0.038 to -0.014) | supported |

## How well each reference predicts HR on Málaga windows (held-out folds)

`fitrec` is Phase 1 Model A, used as is. `inhouse` is the same architecture trained in the lab.
`random` is untrained.

| reference | hr_mae_bpm_participant_mean | hr_mae_bpm_median_test |
| --- | --- | --- |
| fitrec | 11.46 | 10.41 |
| inhouse | 11.87 | 9.98 |
| random | 15.48 | 14.95 |

## Residual features (fitrec and random; fixed, no fitting)

| feature | count | mean | std | min | 10% | 50% | 90% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fitrec_res_mean | 631.00 | 2.50 | 10.86 | -44.84 | -11.33 | 2.39 | 16.56 | 30.10 |
| fitrec_res_slope | 630.00 | 5.45 | 3.41 | -4.86 | 2.38 | 4.89 | 9.02 | 36.17 |
| random_res_mean | 631.00 | -12.99 | 7.75 | -52.21 | -22.88 | -12.74 | -3.18 | 5.54 |
| random_res_slope | 630.00 | 9.90 | 3.89 | 0.37 | 6.47 | 9.09 | 14.34 | 42.39 |

## Ridge coefficients (standardised, relative target, mean of 5 folds)

| model | alpha | age | sex_female | weight | height | hr_start | hr_slope | speed_at_cutoff | protocol_ramp | missingindicator_hr_slope | fitrec_res_mean | fitrec_res_slope | missingindicator_fitrec_res_slope | inhouse_res_mean | inhouse_res_slope | missingindicator_inhouse_res_slope | random_res_mean | random_res_slope | missingindicator_random_res_slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge_DS_fitrec | 8.632 | -0.330 | -2.634 | -3.807 | 1.640 | 1.131 | 0.503 | 3.104 | -2.119 | -0.068 | -0.426 | 0.086 | -0.068 | nan | nan | nan | nan | nan | nan |
| ridge_DS_inhouse | 7.264 | -0.075 | -2.661 | -3.834 | 1.684 | 1.066 | 0.450 | 3.588 | -2.092 | -0.058 | nan | nan | nan | 0.226 | 0.246 | -0.058 | nan | nan | nan |
| ridge_DS_random | 0.005 | -0.025 | -2.706 | -3.924 | 1.745 | 1.185 | 56.738 | 3.471 | -2.070 | -0.064 | nan | nan | nan | nan | nan | nan | 0.223 | -56.081 | -0.064 |
| ridge_D_fitrec | 3.160 | -1.241 | -2.934 | -4.387 | 1.874 | nan | nan | nan | nan | nan | -2.265 | -0.530 | -0.112 | nan | nan | nan | nan | nan | nan |
| ridge_D_inhouse | 4.528 | -1.000 | -2.975 | -4.482 | 1.927 | nan | nan | nan | nan | nan | nan | nan | nan | -2.121 | -0.166 | -0.066 | nan | nan | nan |

Run: `python -m fitrec.vo2.exp012` (139 s).

## Interpretation (written after the run)

**Could the Phase 1 network be used at all? Only partly.**
- The network Phase 1 actually chose (`MLP_feat`) learns about a person from their *earlier
  workouts*, and Málaga has none: one lab session per person. Faking that history from the
  same test would have been far outside what it was trained on, so it was not used.
- What could be transferred is Phase 1's population network (Exp 003 Model A). It predicts the
  heart rate of a typical FitRec runner from speed and time.
- It reproduced Exp 003 exactly. As a heart-rate predictor on the lab treadmill, it is as
  accurate as the same network trained on the lab data itself: 11.5 against 11.9 bpm. What it
  learned about heart rate does carry over to the lab.

**The primary question: no transfer benefit.** Measuring each person's heart rate against the
FitRec network's expectation, on top of Exp 010's features, is no better than measuring it
against a same-sized network trained in the lab: −0.006 mL/kg/min (95% interval −0.032 to
+0.021), **not supported**. It also adds nothing to Exp 010's model itself (+0.003, −0.013 to
+0.020). By the pre-registered criterion, **transfer is not useful here**. All of these are
measured VO2 peak, not VO2 max.

**What the network does know, Exp 010's four features already capture.**
- Without Exp 010's features, the FitRec residual features improve on demographics alone by
  0.32 mL/kg/min (5.32 against 5.64).
- They are slightly better than the lab-trained reference: 0.056, with an interval of 0.013 to
  0.098 (secondary, descriptive).
- So the FitRec network is a marginally better "typical runner" yardstick than one learned
  from about 500 lab tests. But the information it extracts (how high a person's heart rate
  runs for their pace) is the same information `hr_start`, `hr_slope` and `speed_at_cutoff`
  already carry. Once those are in the model, every reference, including the random
  network, gives 5.09 or 5.10.

**A note on the random control.** The untrained network's output is close to linear in
speed, so its residual slope almost duplicates `hr_slope`. Ridge then picks a near-zero
penalty and two large, opposite coefficients (+57 and −56). The predictions are unaffected
(5.09). The coefficients just should not be read.

**What this means.**
- Phase 1's value was personal: learning from a runner's history. That is exactly the part
  these lab data cannot test.
- The population part transfers as a heart-rate model, but it holds no fitness information
  beyond simple pace and heart-rate features.
- Testing the personal part needs data that pairs workout histories with measured VO2,
  which no open dataset provides (proposal §9).
- Exp 013 is unchanged.
