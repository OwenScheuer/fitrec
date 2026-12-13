# Experiment 014 (exploratory): cross-population calibration

**Exploratory, motivated by the Exp 013 calibration failure on TCD; not an independent
confirmation.** Málaga development folds 0-4 only (631 tests, 553
participants). Neither Exp 013 test set was used. Pre-registered in
`docs/phase2/exp014_preregistration.md`; run at commit `c0d0d7d812b66dac4401ddc5fadbd0157deb6de4`.
The baseline reproduces Exp 010's out-of-fold `ridge_DS` predictions exactly (checked in the run).

## Result (pre-registered criteria, relative VO2 peak, mL/kg/min)

Paired participant-mean MAE differences, approach − ridge, with 95% participant-bootstrap
intervals. Negative = approach better. Success needs the V2 interval below 0 **and** the V1
upper bound below +0.25.

| approach | V2 high-fit MAE diff | V1 overall MAE diff | outcome |
| --- | --- | --- | --- |
| ridge_weighted | -0.457 (-0.809 to -0.102) | +0.843 (+0.589 to +1.085) | tradeoff |
| ridge_poly2 | +0.372 (+0.284 to +0.457) | -0.020 (-0.112 to +0.076) | worse for the high fit |
| ridge_calib | -1.769 (-2.043 to -1.509) | +0.435 (+0.247 to +0.616) | tradeoff |

## Bias differences (approach − ridge; positive = less under-prediction)

| approach | V2 bias diff | V1 bias diff |
| --- | --- | --- |
| ridge_weighted | +0.675 (+0.280 to +1.059) | +1.430 (+1.183 to +1.684) |
| ridge_poly2 | -0.372 (-0.457 to -0.284) | -0.077 (-0.172 to +0.019) |
| ridge_calib | +2.054 (+1.776 to +2.338) | -0.034 (-0.231 to +0.168) |

## Cohorts

| group | participants | tests | fitness_mean | fitness_min | fitness_max | female_share |
| --- | --- | --- | --- | --- | --- | --- |
| all development | 553 | 631 | 47.30 | 27.84 | 73.48 | 0.12 |
| V2 training (least fit 80%) | 442 | 498 | 44.33 | 27.84 | 54.57 | 0.14 |
| V2 test (fittest 20%) | 111 | 133 | 59.12 | 54.59 | 73.48 | 0.02 |

## V2: fittest 20%, trained on the other 80%

| model | participants | mae | mae_lo | mae_hi | bias | bias_lo | bias_hi | cal_slope | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge | 111 | 10.28 | 9.41 | 11.23 | -10.28 | -11.23 | -9.41 | 0.14 | -5.43 |
| ridge_calib | 111 | 8.51 | 7.51 | 9.62 | -8.22 | -9.38 | -7.14 | 0.09 | -4.10 |
| ridge_poly2 | 111 | 10.65 | 9.80 | 11.57 | -10.65 | -11.57 | -9.80 | 0.14 | -5.74 |
| ridge_weighted | 111 | 9.82 | 8.72 | 11.01 | -9.60 | -10.85 | -8.44 | 0.05 | -5.58 |

## V1: overall (five development folds)

| model | participants | mae | mae_lo | mae_hi | bias | bias_lo | bias_hi | cal_slope | r2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ridge | 553 | 5.09 | 4.77 | 5.42 | 0.31 | -0.24 | 0.86 | 0.98 | 0.40 |
| ridge_calib | 553 | 5.52 | 5.18 | 5.88 | 0.28 | -0.29 | 0.89 | 0.68 | 0.31 |
| ridge_poly2 | 553 | 5.07 | 4.74 | 5.41 | 0.24 | -0.30 | 0.80 | 0.95 | 0.40 |
| ridge_weighted | 553 | 5.93 | 5.57 | 6.30 | 1.74 | 1.15 | 2.36 | 0.64 | 0.22 |

## V1 mean error by fifth of measured fitness

| fifth | model | participants | fitness | bias | mae |
| --- | --- | --- | --- | --- | --- |
| Q1 | ridge | 111 | 35.85 | 6.67 | 7.14 |
| Q1 | ridge_calib | 111 | 35.85 | 4.43 | 6.72 |
| Q1 | ridge_poly2 | 111 | 35.85 | 6.34 | 7.01 |
| Q1 | ridge_weighted | 111 | 35.85 | 5.85 | 7.85 |
| Q2 | ridge | 110 | 42.75 | 2.92 | 4.23 |
| Q2 | ridge_calib | 110 | 42.75 | 2.05 | 5.02 |
| Q2 | ridge_poly2 | 110 | 42.75 | 2.86 | 4.24 |
| Q2 | ridge_weighted | 110 | 42.75 | 3.19 | 5.64 |
| Q3 | ridge | 111 | 47.09 | 0.77 | 3.12 |
| Q3 | ridge_calib | 111 | 47.09 | 0.84 | 4.39 |
| Q3 | ridge_poly2 | 111 | 47.09 | 0.75 | 3.22 |
| Q3 | ridge_weighted | 111 | 47.09 | 2.43 | 5.07 |
| Q4 | ridge | 110 | 51.67 | -1.85 | 3.63 |
| Q4 | ridge_calib | 110 | 51.67 | -0.92 | 4.70 |
| Q4 | ridge_poly2 | 110 | 51.67 | -1.92 | 3.66 |
| Q4 | ridge_weighted | 110 | 51.67 | 0.77 | 5.04 |
| Q5 | ridge | 111 | 59.12 | -6.95 | 7.30 |
| Q5 | ridge_calib | 111 | 59.12 | -5.00 | 6.77 |
| Q5 | ridge_poly2 | 111 | 59.12 | -6.84 | 7.19 |
| Q5 | ridge_weighted | 111 | 59.12 | -3.51 | 6.03 |

## Slope of error on measured value (0 = no conditional bias)

| model | error_on_label_slope | validation |
| --- | --- | --- |
| ridge | -0.58 | overall |
| ridge_calib | -0.40 | overall |
| ridge_poly2 | -0.57 | overall |
| ridge_weighted | -0.39 | overall |
| ridge | -0.94 | high_fit |
| ridge_calib | -0.91 | high_fit |
| ridge_poly2 | -0.95 | high_fit |
| ridge_weighted | -0.96 | high_fit |

## V2 by sex (descriptive)

| sex | model | participants | mae | bias |
| --- | --- | --- | --- | --- |
| F | ridge | 2 | 12.91 | -12.91 |
| F | ridge_calib | 2 | 12.94 | -12.94 |
| F | ridge_poly2 | 2 | 12.30 | -12.30 |
| F | ridge_weighted | 2 | 15.09 | -15.09 |
| M | ridge | 109 | 10.23 | -10.23 |
| M | ridge_calib | 109 | 8.43 | -8.14 |
| M | ridge_poly2 | 109 | 10.62 | -10.62 |
| M | ridge_weighted | 109 | 9.72 | -9.50 |

## Calibration penalty sweep (descriptive; not used to choose λ = 1)

| lambda | high_fit_mae | high_fit_bias | overall_mae | overall_bias |
| --- | --- | --- | --- | --- |
| 0.00 | 10.28 | -10.28 | 5.09 | 0.31 |
| 0.25 | 9.64 | -9.64 | 5.17 | 0.30 |
| 0.50 | 9.14 | -9.10 | 5.27 | 0.29 |
| 1.00 | 8.51 | -8.22 | 5.52 | 0.28 |
| 2.00 | 7.94 | -7.01 | 5.99 | 0.26 |
| 4.00 | 7.67 | -5.64 | 6.64 | 0.24 |
| 16.00 | 7.66 | -3.50 | 7.77 | 0.22 |

![tradeoff](figures/calibration_tradeoff.png)

## Interpretation (written after the run)

**No approach met the pre-registered success rule.** None reduced under-prediction of the
fittest while keeping overall MAE within +0.25 mL/kg/min.

- **Calibration-aware objective (`ridge_calib`, λ = 1): tradeoff.**
  - It gave the largest gain on the fittest 20%: MAE −1.77 (−2.04 to −1.51), and 2.05 mL/kg/min
    less under-prediction.
  - Overall MAE rose by +0.44 (+0.25 to +0.62), beyond the margin.
- **Fitness-range weighting: tradeoff, and dominated by the calibration objective.**
  - It gave a smaller gain on the fittest (−0.46) at a larger overall cost (+0.84).
  - It also shifted every prediction upward (overall bias +1.4).
- **Degree-2 polynomial ridge: no help.** It matched ridge overall (−0.02) and was slightly
  worse for the fittest (+0.37). Extra flexibility inside the training range does not extrapolate
  better.

**The sweep shows the tradeoff is smooth, with no free region.** Each 1 mL/kg/min less
under-prediction of the fittest cost roughly 0.2-0.4 mL/kg/min of overall MAE. At λ = 16 the
fittest are under-predicted by 3.5 instead of 10.3, but overall MAE is 7.8 instead of 5.1.

**Why this happens.** "Calibrated" means two different things here, and with these inputs a
model can only have one of them.
- **Measured values given a prediction.** The baseline is calibrated this way (slope 0.98):
  people predicted at 55 really average about 55.
- **Predictions given measured values.** The baseline is not calibrated this way (error slope
  −0.58): people who really are at 60 are predicted lower.
- Both can hold only when the inputs explain nearly all the variance. Here they explain about
  40% (R² 0.40).
- Forcing the second kind spreads predictions out and breaks the first: `ridge_calib`'s slope
  drops to 0.68, which hurts typical people. **The limit is the information in the inputs, not
  the model's form.**

**On the fittest 20%, every model barely ranks people** (calibration slope 0.05-0.14). The
inputs tell "fitter than the training set", not "how much fitter".

**What this means for TCD (not tested; TCD is consumed).**
- Nothing here would plausibly remove Exp 013's −8 to −14 offset.
- The realistic route is recalibrating with a few lab tests from the new population. That needs
  fresh external data to evaluate honestly.

**Caveats.**
- The fittest 20% includes only 2 women, because relative VO2 ranks men higher. No conclusion
  by sex is possible.
- Part of any group selected for high measured values is label noise, so no model should reach
  zero bias there.
- This is exploratory analysis of data already used in Exp 010-013 development, motivated by
  an observed failure. It is not a confirmation.
