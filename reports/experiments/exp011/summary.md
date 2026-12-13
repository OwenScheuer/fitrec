# Experiment 011: a field-learned prior for VO2 peak estimates from little running

Pre-registered in `docs/phase2/exp011_preregistration.md` and `configs/exp011.json`; run at
commit `9138463c7b612aae6cff37192aa9c64f1c1de674`. Málaga development folds 0-4 only: 631 tests from
553 participants. FitRec training-split runs only. The Málaga internal test
set, TCD and Phase 1's test athletes were not opened.

The label is **measured VO2 peak** from gas analysis, not VO2 max (Exp 009/010).

## Primary result (pre-registered: relative VO2 peak, 2-minute budget)

`curve_fitrec` − `curve_flat`, participant-mean MAE: **+0.002 mL/kg/min** (95%
participant bootstrap interval -0.045 to +0.051). Verdict: **not supported**.

## FitRec prior (fitted on FitRec only, before any Málaga data was read)

- 2855 runs from 648 training-split athletes (7867 candidates, 230618 30-second bins).
- Lag τ = **120 s**, chosen by pooled residual variance on FitRec:

| tau_s | residual_variance |
| --- | --- |
| 15 | 54.78 |
| 30 | 50.54 |
| 45 | 48.29 |
| 60 | 46.85 |
| 90 | 45.14 |
| 120 | 44.71 |

- Prior mean: a = 109.5 bpm, b = 4.19 bpm per km/h. Prior SD: a 46.2, b
  4.39; correlation -0.94.
- FitRec residual SD per 30-second bin: 6.69 bpm (for comparison only).
- **τ sits on the edge of the pre-registered grid** (120 s); the FitRec residual variance was still
  falling. The grid was not extended after seeing this. Outdoor HR drift over long runs may favour a
  long lag that does not reflect treadmill HR kinetics.

## Domain shift: FitRec prior against Málaga curves (no labels)

| quantity | fitrec_mean | fitrec_sd | malaga_full_window_mean | malaga_full_window_sd | lab_prior_mean_over_folds |
| --- | --- | --- | --- | --- | --- |
| a (bpm) | 109.49 | 46.23 | 64.63 | 27.14 | 64.13 |
| b (bpm per km/h) | 4.19 | 4.39 | 10.68 | 4.80 | 10.83 |

Per-fold σ (Málaga training-fold 15-second bins) and lab-centred prior mean:

| fold | sigma | mu_lab_a | mu_lab_b |
| --- | --- | --- | --- |
| 0 | 3.70 | 64.77 | 10.76 |
| 1 | 3.75 | 65.18 | 10.66 |
| 2 | 3.57 | 63.73 | 10.94 |
| 3 | 3.71 | 62.98 | 11.10 |
| 4 | 3.76 | 64.01 | 10.67 |

## Learning curve: relative VO2 peak, participant-mean MAE (95% CI), mL/kg/min

| model | 120s | 180s | 300s | full |
| --- | --- | --- | --- | --- |
| ridge_D | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) |
| curve_pooled | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) | 5.64 (5.28-5.99) |
| curve_flat | 5.36 (5.02-5.70) | 5.37 (5.03-5.71) | 5.37 (5.03-5.71) | 5.33 (5.00-5.68) |
| curve_fitrec | 5.36 (5.02-5.71) | 5.35 (5.01-5.68) | 5.34 (5.00-5.68) | 5.30 (4.96-5.65) |
| curve_lab | 5.35 (5.01-5.69) | 5.35 (5.00-5.70) | 5.36 (5.02-5.70) | 5.33 (4.98-5.68) |
| ridge_DS_budget | 5.55 (5.21-5.90) | 5.48 (5.14-5.83) | 5.32 (4.97-5.67) | 5.09 (4.77-5.43) |

R²:

| model | 120s | 180s | 300s | full |
| --- | --- | --- | --- | --- |
| ridge_D | 0.27 | 0.27 | 0.27 | 0.27 |
| curve_pooled | 0.27 | 0.27 | 0.27 | 0.27 |
| curve_flat | 0.34 | 0.34 | 0.34 | 0.34 |
| curve_fitrec | 0.34 | 0.34 | 0.34 | 0.35 |
| curve_lab | 0.34 | 0.33 | 0.34 | 0.34 |
| ridge_DS_budget | 0.30 | 0.31 | 0.34 | 0.40 |

## Learning curve: absolute VO2 peak (L/min)

| model | 120s | 180s | 300s | full |
| --- | --- | --- | --- | --- |
| ridge_D | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) |
| curve_pooled | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) | 0.42 (0.40-0.45) |
| curve_flat | 0.40 (0.37-0.42) | 0.40 (0.38-0.42) | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) |
| curve_fitrec | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) |
| curve_lab | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) | 0.40 (0.37-0.42) |
| ridge_DS_budget | 0.41 (0.39-0.44) | 0.41 (0.38-0.44) | 0.40 (0.37-0.43) | 0.38 (0.36-0.41) |

## Paired differences (negative = first model better)

The first row is the primary test. All others are secondary and descriptive.

| target | model | versus | MAE difference (95% CI) | verdict |
| --- | --- | --- | --- | --- |
| vo2peak_rel | curve_fitrec@120s | curve_flat@120s | +0.002 (-0.045 to +0.051) | not supported |
| vo2peak_rel | curve_fitrec@120s | ridge_D@120s | -0.280 (-0.427 to -0.130) | supported |
| vo2peak_rel | curve_lab@120s | curve_fitrec@120s | -0.010 (-0.034 to +0.014) | not supported |
| vo2peak_rel | curve_flat@120s | ridge_D@120s | -0.283 (-0.438 to -0.128) | supported |
| vo2peak_rel | curve_pooled@120s | ridge_D@120s | -0.000 (-0.002 to +0.001) | not supported |
| vo2peak_rel | curve_fitrec@120s | ridge_DS_budget@120s | -0.195 (-0.361 to -0.020) | supported |
| vo2peak_rel | curve_lab@120s | curve_flat@120s | -0.007 (-0.056 to +0.042) | not supported |
| vo2peak_rel | curve_fitrec@180s | curve_flat@180s | -0.021 (-0.062 to +0.020) | not supported |
| vo2peak_rel | curve_fitrec@180s | ridge_DS_budget@180s | -0.137 (-0.296 to +0.034) | not supported |
| vo2peak_rel | curve_lab@180s | curve_flat@180s | -0.017 (-0.087 to +0.048) | not supported |
| vo2peak_rel | curve_fitrec@300s | curve_flat@300s | -0.029 (-0.077 to +0.021) | not supported |
| vo2peak_rel | curve_fitrec@300s | ridge_DS_budget@300s | +0.019 (-0.142 to +0.180) | not supported |
| vo2peak_rel | curve_lab@300s | curve_flat@300s | -0.011 (-0.061 to +0.045) | not supported |
| vo2peak_rel | curve_fitrec@full | curve_flat@full | -0.031 (-0.062 to -0.000) | supported |
| vo2peak_rel | curve_fitrec@full | ridge_DS_budget@full | +0.212 (+0.071 to +0.355) | reversed |
| vo2peak_rel | curve_lab@full | curve_flat@full | -0.003 (-0.050 to +0.058) | not supported |
| vo2peak_abs | curve_fitrec@120s | curve_flat@120s | -0.000 (-0.004 to +0.003) | not supported |
| vo2peak_abs | curve_fitrec@120s | ridge_D@120s | -0.025 (-0.036 to -0.013) | supported |
| vo2peak_abs | curve_lab@120s | curve_fitrec@120s | -0.001 (-0.003 to +0.001) | not supported |
| vo2peak_abs | curve_flat@120s | ridge_D@120s | -0.024 (-0.036 to -0.012) | supported |
| vo2peak_abs | curve_pooled@120s | ridge_D@120s | -0.000 (-0.000 to +0.000) | not supported |
| vo2peak_abs | curve_fitrec@120s | ridge_DS_budget@120s | -0.016 (-0.028 to -0.004) | supported |
| vo2peak_abs | curve_lab@120s | curve_flat@120s | -0.001 (-0.005 to +0.003) | not supported |
| vo2peak_abs | curve_fitrec@180s | curve_flat@180s | -0.002 (-0.005 to +0.001) | not supported |
| vo2peak_abs | curve_fitrec@180s | ridge_DS_budget@180s | -0.011 (-0.022 to +0.001) | not supported |
| vo2peak_abs | curve_lab@180s | curve_flat@180s | -0.002 (-0.008 to +0.003) | not supported |
| vo2peak_abs | curve_fitrec@300s | curve_flat@300s | -0.001 (-0.004 to +0.002) | not supported |
| vo2peak_abs | curve_fitrec@300s | ridge_DS_budget@300s | -0.001 (-0.011 to +0.010) | not supported |
| vo2peak_abs | curve_lab@300s | curve_flat@300s | -0.000 (-0.004 to +0.004) | not supported |
| vo2peak_abs | curve_fitrec@full | curve_flat@full | -0.002 (-0.004 to +0.000) | not supported |
| vo2peak_abs | curve_fitrec@full | ridge_DS_budget@full | +0.012 (+0.003 to +0.022) | reversed |
| vo2peak_abs | curve_lab@full | curve_flat@full | +0.000 (-0.003 to +0.004) | not supported |

## Uncertainty: coverage of prediction intervals (participant-weighted) and median width

Nominal 80% and 95%. Within tolerance means within 5% of nominal.

| target | model_name | budget | coverage80 | width80_median | coverage95 | width95_median | within_tolerance80 | within_tolerance95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vo2peak_abs | curve_fitrec | 120s | 0.82 | 1.33 | 0.94 | 2.03 | True | True |
| vo2peak_abs | curve_fitrec | 180s | 0.81 | 1.33 | 0.94 | 2.03 | True | True |
| vo2peak_abs | curve_fitrec | 300s | 0.81 | 1.32 | 0.94 | 2.02 | True | True |
| vo2peak_abs | curve_fitrec | full | 0.81 | 1.32 | 0.95 | 2.01 | True | True |
| vo2peak_abs | curve_flat | 120s | 0.82 | 1.33 | 0.95 | 2.03 | True | True |
| vo2peak_abs | curve_flat | 180s | 0.82 | 1.33 | 0.95 | 2.03 | True | True |
| vo2peak_abs | curve_flat | 300s | 0.82 | 1.32 | 0.94 | 2.01 | True | True |
| vo2peak_abs | curve_flat | full | 0.81 | 1.32 | 0.95 | 2.00 | True | True |
| vo2peak_abs | curve_lab | 120s | 0.81 | 1.33 | 0.95 | 2.02 | True | True |
| vo2peak_abs | curve_lab | 180s | 0.82 | 1.33 | 0.95 | 2.03 | True | True |
| vo2peak_abs | curve_lab | 300s | 0.81 | 1.33 | 0.94 | 2.02 | True | True |
| vo2peak_abs | curve_lab | full | 0.81 | 1.32 | 0.95 | 2.01 | True | True |
| vo2peak_abs | curve_pooled | 120s | 0.80 | 1.39 | 0.95 | 2.12 | True | True |
| vo2peak_abs | curve_pooled | 180s | 0.81 | 1.39 | 0.95 | 2.12 | True | True |
| vo2peak_abs | curve_pooled | 300s | 0.81 | 1.39 | 0.95 | 2.11 | True | True |
| vo2peak_abs | curve_pooled | full | 0.80 | 1.39 | 0.96 | 2.11 | True | True |
| vo2peak_rel | curve_fitrec | 120s | 0.81 | 17.99 | 0.95 | 27.40 | True | True |
| vo2peak_rel | curve_fitrec | 180s | 0.81 | 17.90 | 0.95 | 27.34 | True | True |
| vo2peak_rel | curve_fitrec | 300s | 0.81 | 17.95 | 0.95 | 27.37 | True | True |
| vo2peak_rel | curve_fitrec | full | 0.81 | 17.86 | 0.95 | 27.09 | True | True |
| vo2peak_rel | curve_flat | 120s | 0.81 | 17.89 | 0.95 | 27.42 | True | True |
| vo2peak_rel | curve_flat | 180s | 0.81 | 17.97 | 0.95 | 27.45 | True | True |
| vo2peak_rel | curve_flat | 300s | 0.80 | 17.80 | 0.94 | 27.10 | True | True |
| vo2peak_rel | curve_flat | full | 0.80 | 17.77 | 0.96 | 27.15 | True | True |
| vo2peak_rel | curve_lab | 120s | 0.80 | 17.92 | 0.95 | 27.36 | True | True |
| vo2peak_rel | curve_lab | 180s | 0.80 | 17.99 | 0.95 | 27.40 | True | True |
| vo2peak_rel | curve_lab | 300s | 0.81 | 17.92 | 0.95 | 27.32 | True | True |
| vo2peak_rel | curve_lab | full | 0.80 | 17.83 | 0.95 | 27.26 | True | True |
| vo2peak_rel | curve_pooled | 120s | 0.81 | 18.67 | 0.94 | 28.49 | True | True |
| vo2peak_rel | curve_pooled | 180s | 0.80 | 18.67 | 0.94 | 28.43 | True | True |
| vo2peak_rel | curve_pooled | 300s | 0.80 | 18.68 | 0.94 | 28.56 | True | True |
| vo2peak_rel | curve_pooled | full | 0.80 | 18.61 | 0.94 | 28.46 | True | True |

## Extrapolation stability (share of held-out tests)

`above_observed` / `below_observed`: `v85_hat` outside the lagged speeds in the person's bins.
`implausible`: outside 5-25 km/h; these and b ≤ 0 are set to
missing. `not_estimated`: no curve (flat with too few bins or too little speed range).

| arm | budget | tests | not_estimated | b_nonpositive | above_observed | below_observed | implausible | a_clipped | b_clipped | v85_missing | v85_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fitrec | 120s | 631 | 0.000 | 0.003 | 0.997 | 0.000 | 0.003 | 0.025 | 0.022 | 0.006 | 9.033 |
| fitrec | 180s | 631 | 0.000 | 0.005 | 0.965 | 0.000 | 0.005 | 0.022 | 0.021 | 0.010 | 8.854 |
| fitrec | 300s | 631 | 0.000 | 0.005 | 0.748 | 0.000 | 0.000 | 0.022 | 0.025 | 0.005 | 9.257 |
| fitrec | full | 631 | 0.000 | 0.003 | 0.445 | 0.000 | 0.002 | 0.022 | 0.024 | 0.005 | 9.316 |
| flat | 120s | 631 | 0.000 | 0.011 | 0.897 | 0.000 | 0.008 | 0.024 | 0.024 | 0.019 | 8.136 |
| flat | 180s | 631 | 0.000 | 0.005 | 0.789 | 0.000 | 0.005 | 0.029 | 0.025 | 0.010 | 8.610 |
| flat | 300s | 631 | 0.000 | 0.005 | 0.561 | 0.000 | 0.002 | 0.025 | 0.027 | 0.006 | 9.222 |
| flat | full | 631 | 0.000 | 0.005 | 0.261 | 0.000 | 0.000 | 0.022 | 0.025 | 0.005 | 9.282 |
| lab | 120s | 631 | 0.000 | 0.000 | 0.984 | 0.000 | 0.002 | 0.027 | 0.024 | 0.002 | 8.422 |
| lab | 180s | 631 | 0.000 | 0.003 | 0.894 | 0.000 | 0.003 | 0.022 | 0.027 | 0.006 | 8.665 |
| lab | 300s | 631 | 0.000 | 0.002 | 0.656 | 0.000 | 0.002 | 0.025 | 0.024 | 0.003 | 9.207 |
| lab | full | 631 | 0.000 | 0.002 | 0.342 | 0.000 | 0.002 | 0.022 | 0.022 | 0.003 | 9.281 |
| pooled | 120s | 631 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 11.984 |
| pooled | 180s | 631 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 11.984 |
| pooled | 300s | 631 | 0.000 | 0.000 | 0.968 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 11.984 |
| pooled | full | 631 | 0.000 | 0.000 | 0.832 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 11.984 |

## Windows

| budget | capped | median_window_s | median_bins | flat_defined |
| --- | --- | --- | --- | --- |
| 120s | 0.09 | 379.00 | 8.00 | 1.00 |
| 180s | 0.21 | 438.00 | 12.00 | 1.00 |
| 300s | 0.49 | 553.00 | 20.00 | 1.00 |
| full | 0.00 | 590.00 | 20.00 | 1.00 |

Participant-level outputs: `data/phase2/exp011/` (git-ignored), hashes in its `manifest.json`.
Figure: `figures/learning_curve.png`.

Run: `python -m fitrec.vo2.exp011` (56 s).

## Interpretation (written after the run)

**What was measured.** Every error is against **measured VO2 peak** from gas analysis, not VO2
max (only 55% of tests show a clear maximum; Exp 009). The question was about very little
running: 2 minutes past the warm-up.

**The primary question: the FitRec prior did not help.** At 2 minutes, curves fitted with the
FitRec prior and curves fitted on each person's data alone have the same error: 5.36 against
5.36 mL/kg/min, a difference of +0.002 (95% interval −0.045 to +0.051). The pre-registered
rule calls this **not supported**. The lab-centred prior made no difference either (−0.007).
So it is not only that the outdoor prior transfers badly; at these budgets, no prior on the
curve changes anything.

**Why the prior had nothing to fix.**
- Every Málaga test speeds up continuously or in steps after the warm-up, so even 2 minutes
  (8 bins) span enough speeds to fit a line. The per-person fit was defined for 100% of
  tests at every budget.
- Bins are quiet (σ ≈ 3.7 bpm).
- The FitRec prior is very wide: SD 46 bpm for the intercept and 4.4 bpm per km/h for the
  slope, because outdoor runs vary a lot. It barely pulls on the fit.
- The prior's centre is also far from the lab's: a slope of 4 against 11 bpm per km/h. A
  narrower prior with that centre would probably have hurt.
- The approach-C idea (a prior that rescues sparse, noisy data) needs data that is actually
  sparse or noisy, such as a steady-pace outdoor run with wrist HR. A ramp on a treadmill
  with ECG-grade HR is neither.

**The more useful finding: 2 minutes of running already adds information.**
- Age, sex, height and weight alone: 5.64 mL/kg/min.
- The same plus a heart-rate curve fitted to the first 2 minutes of running: 5.36, better by
  0.28 (interval 0.13 to 0.43), with R² rising from 0.27 to 0.34.
- That is about half of Exp 010's full-window gain (0.55), from roughly the first quarter of
  the easy running.
- At 2 minutes, the curve also beats Exp 010's own feature set computed on the same window
  (5.55): better by 0.20 (interval 0.02 to 0.36).

**But more running does not improve the curve, and the observed pace wins in the end.**
- The curve models stay flat as the budget grows: 5.36 at 2 minutes, 5.30 on the full
  window.
- Exp 010's features improve steadily: 5.55, 5.48, 5.32 and 5.09.
- At the full window, the observed speed at which heart rate reaches 85% of predicted
  maximum beats the curve's extrapolation of it, by 0.21 (interval 0.07 to 0.36).
- In plain terms: early on, extrapolating the line is the best guess available. Once the
  runner actually gets near the cutoff, the observed pace is better than any extrapolation.

**Uncertainty: honest but wide.**
- Prediction intervals are calibrated: 80% intervals cover 80-82% of people and 95% intervals
  cover 94-96%, within the pre-registered tolerance for every arm and budget.
- They are wide: a median of about 18 mL/kg/min for 80% and 27 for 95%.
- They do not narrow with more running (18.0 to 17.9), against the pre-registered
  expectation. Nearly all the uncertainty comes from how well curve features map to VO2 peak
  across people (the residual), not from the curve fit itself.
- So a single person's estimate from 2 minutes is calibrated in a population sense, but too
  wide to be a personal fitness test.

**Extrapolation.**
- At 2 minutes, the estimated speed at 85% of predicted maximum lies beyond every speed the
  person actually ran in 90-100% of tests (`above_observed`). It is a genuine extrapolation.
- It is rarely unstable: b ≤ 0 or outside 5-25 km/h in at most 1.9% of tests (flat arm).
  a_hat and b_hat were clipped in about 2.5% of tests, as the 1%/99% rule implies.

**Lag.** The frozen rule picked τ = 120 s, the top of the grid, and FitRec's residual was
still falling. The grid was not extended. The long lag probably reflects outdoor cardiac drift
rather than treadmill HR kinetics, and it is one more sign that FitRec curves do not describe
lab running well.

**What this changes.**
- The field-prior idea is not supported on lab data. A fair test needs field-like inputs:
  steady pace, noisier HR, or several short runs. No open dataset pairs those with measured
  VO2 (proposal §9).
- The 2-minute curve result is a development-fold finding only. It is not pre-registered for
  the sealed sets, and Exp 013's model stays Exp 010's `ridge_DS`, as approved.
- Reproducibility check: at the full window, `ridge_DS_budget` and `ridge_D` reproduce Exp
  010's point estimates exactly (5.088 and 5.639). The intervals differ slightly because Exp
  011 uses its own bootstrap seed.
