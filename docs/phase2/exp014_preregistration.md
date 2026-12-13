# Experiment 014 pre-registration: cross-population calibration and generalization

Status: **pre-registered and run** (2026-11-10). This file, `configs/exp014.json`, the code
(`src/fitrec/vo2/exp014.py`) and its tests were committed at `c0d0d7d` before any Exp 014 model
was fitted; the run refuses to start unless they are committed unchanged. Run once at that
commit with no deviations; results in `reports/experiments/exp014/summary.md`.

**This is exploratory.** It was designed *after* Exp 013 showed both frozen models under-predicting
TCD's fitter athletes (mean error −8.3 and −13.7 mL/kg/min, calibration slope 1.18). It is
motivated by that observed failure, so it is **not an independent confirmation** of anything. No
Exp 013 label, prediction or metric is used to choose, tune or select anything here. Both Exp 013
test sets are consumed and are not opened again.

## 1. Question

Can we reduce the tendency to **under-predict highly fit people** while **preserving overall
VO2 peak accuracy**, using Málaga development data only?

Under-prediction of the fittest has two separate causes, and the design tests both:

1. **Regression to the mean.** Any model trained to minimise squared error shrinks its
   predictions toward the training mean. People who really are at the top are then
   under-predicted, even inside the training range.
2. **Extrapolation.** TCD's mean (63.7) is above Málaga's 90th percentile, so the fittest
   people in a new population lie outside the range the model was trained on.

## 2. Data and sealing

- **Data:** Exp 010's development feature table (`data/phase2/exp010/features.parquet`): 631 tests
  from 553 adults in Málaga development folds 0-4, with Exp 009's labels.
  - The run checks the file's SHA-256 against Exp 010's manifest.
  - It also checks that no participant is in the sealed Málaga split.
  - No breath file is read and TCD is not touched.
- **Exp 013:** its frozen models, configs and reports are not modified.
- **Target:** relative VO2 peak (mL/kg/min), the target where Exp 013 failed. Absolute VO2 is
  not analysed, to keep the scope small.
- **Measured fitness** below means a participant's mean measured VO2 peak over their tests.

## 3. Models (all with Exp 013's ridge_DS inputs)

Inputs:
- **Demographics:** age, sex_female, weight, height.
- **Submaximal:** hr_start, hr_slope, speed_at_cutoff, protocol_ramp.

Missing values get a median impute plus a missing indicator, then standardisation. The ridge
alpha is chosen from Exp 010's 13 values by an inner GroupKFold(4) by participant, on the training
part only.

| Name | What changes | Fixed setting |
| --- | --- | --- |
| `ridge` (baseline) | nothing: Exp 013's `ridge_DS` recipe | must reproduce Exp 010's out-of-fold `ridge_DS` predictions exactly |
| `ridge_weighted` | **fitness-range weighting**: training tests are weighted by 1 / (number of training tests in their 5 mL/kg/min label bin), normalised to mean 1 and capped at 5, so rare low and high fitness levels count more | bin width 5, cap 5; the inner alpha selection uses the same weighted MSE |
| `ridge_poly2` | **modest nonlinear model**: all degree-2 terms (squares and pairwise products) of the imputed inputs, standardised, then ridge | degree 2; alpha by inner CV |
| `ridge_calib` | **calibration-aware objective**: ridge loss plus a penalty on the training calibration gap. It minimises ‖y − ŷ‖² + α‖β‖² + λ·n·var(y)·(b − 1)², where b = cov(ŷ, y)/var(y) is the slope of predictions on measured values in training. b = 1 means no systematic under-prediction of the fit (or over-prediction of the unfit) | λ = 1, fixed in advance; alpha from the plain ridge inner CV; closed-form solution |

**Why these settings.**
- λ = 1 weights a slope gap in the same units as the squared error, so a gap of 0.1 costs
  0.01·var(y) per test. It is **not tuned**: an inner CV on MSE would always pick λ = 0. A
  descriptive sweep (§6) shows the whole tradeoff instead.
- Tree ensembles were not chosen as the nonlinear model. They cannot predict outside the
  training label range by construction, so the high-fitness test would fail mechanically.
- No other models, settings or searches are run.

## 4. Validation (participant-disjoint)

- **V1, overall:** the five existing development folds. Each test is predicted once by models
  trained on the other four folds.
- **V2, high fitness:**
  - Rank the 553 participants by measured fitness.
  - The top 20% (111 participants, all their tests) form the high-fitness test group. Every model
    is trained on the other 80% only (inner CV inside it).
  - This mimics a new population fitter than anything seen in training. The test group's labels
    start roughly where the training labels stop.

**Caveat, stated in advance.** A group chosen *because* its measured values are high will be
under-predicted by any imperfect model: part of each high value is measurement noise and
day-to-day variation. So V2's absolute bias is not a target to reach zero. The question is whether
an approach does **better than the baseline** on the same people.

## 5. Primary metric and success criteria (relative VO2 peak, mL/kg/min)

**Metric:** participant-mean MAE, the same metric as Exp 010-013. Each participant counts once,
with their tests averaged. Paired 95% intervals come from 2,000 participant bootstrap
resamples, seed 14.

For each approach versus `ridge`:

| Criterion | Definition |
| --- | --- |
| **(a) High-fitness gain** | V2 MAE difference (approach − ridge): 95% interval entirely below 0 |
| **(b) Overall accuracy preserved** | V1 MAE difference: 95% interval upper bound below **+0.25** (the non-inferiority margin, the same 0.25 mL/kg/min margin Exp 010 used for model selection) |

**Outcome per approach (decided before training):**
- **Success:** (a) and (b) both hold.
- **Tradeoff:** (a) holds, (b) does not. Better for the fittest at a cost to everyone else; both
  numbers are reported.
- **No high-fitness gain:** (a) does not hold. Also reported as **worse for the high fit** if
  the V2 interval lies entirely above 0.

**Acceptable tradeoff:**
- An overall MAE increase below 0.25 mL/kg/min is acceptable in exchange for a clear high-fitness
  gain.
- Anything larger is a tradeoff, not a success, however large the high-fitness gain.
- Three comparisons, no multiplicity correction, because the experiment is exploratory.
- If more than one approach succeeds, none is declared "best". All are reported.

## 6. Secondary (descriptive)

1. **V2:** mean signed error (bias) with 95% intervals, and the paired bias difference versus
   ridge.
2. **V1:**
   - calibration slope (measured on predicted), bias and R²;
   - mean signed error in fifths of measured fitness. This shows regression to the mean inside
     the training range.
3. **V2 by sex:** MAE and bias (descriptive; small groups).
4. **λ sweep** for `ridge_calib` over {0, 0.25, 0.5, 1, 2, 4, 16}:
   - V1 MAE, V2 MAE and V2 bias, point estimates only;
   - shows the cost of calibration. Not used to choose λ.

## 7. What this can and cannot show

- **It can show:** whether, on Málaga, an approach reduces under-prediction of people fitter
  than the training set without hurting everyone else.
- **It cannot show:** that the approach would fix TCD. TCD differs in protocol, equipment and
  population, not only in fitness. It is consumed and is not re-scored here. A real test needs a
  new external dataset.
