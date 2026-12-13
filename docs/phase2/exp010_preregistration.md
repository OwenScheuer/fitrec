# Experiment 010 pre-registration: approach A baselines

Status: **approved and run** (2026-11-09). Two clarifications are recorded in §13 before any code ran.
Run at commit `90d1618` with no deviations; results in `reports/experiments/exp010/summary.md`.
Frozen together with `configs/exp010.json`. Nothing in this document had been run at approval:
no feature had been computed and no model fitted.

## 1. Question

Using only inputs a wearable could plausibly provide, how much do submaximal heart-rate and
speed features add to demographics when estimating laboratory-measured VO2 peak, and how do
conventional models compare with a standard physiological method given the same inputs?

The goal is an honest baseline, not the lowest error. Phase 2's later experiments are judged
against what this experiment establishes.

## 2. Data and sealing

- **Data**: Málaga development folds 0-4, frozen by Exp 009: 631 tests from 553 adults.
- **Labels**: Exp 009's VO2 peak (10-breath maximum in the exercise phase).
- **Sealed sets**:
  - The 141 participants in the Málaga internal test set and all of TCD stay sealed.
  - The code filters to folds 0-4 using Exp 009's split file before keeping any breath or
    label: the breath file is parsed with only the time, speed and HR columns, and rows of
    sealed tests are dropped as each chunk is parsed. There is no code path that opens TCD.
  - A unit test feeds sealed participants poisoned breaths and checks that they are never
    read.
- **Repeat tests**: participants with several tests keep all of them in one fold (Exp 009).
  They count once in evaluation (§7).

## 3. Leakage controls

The label is computed from the same test as the inputs, so leakage is the main risk.

1. **Inputs end at the frozen cutoff.**
   - Every submaximal feature uses only breaths before the time the rolling HR median first
     reaches 85% of 208 − 0.7 × age.
   - A unit test changes every breath after the cutoff and checks that the features do not
     change.
2. **No gas or performance variables.**
   - Feature code never reads VO2, VCO2, VE or respiratory rate; a test feeds poisoned values
     in those columns.
   - Peak speed, test duration, time to exhaustion, peak HR and the maximality flags are not
     inputs.
3. **Protocol type is re-derived from the input window.** Exp 009 classified protocol (ramp or
   step) from the whole test for stratification only. As a feature it is recomputed from
   speeds before the cutoff, so it carries no information from the hard part of the test.
4. **Everything fitted is fitted inside the training folds.** This covers standardisation,
   the ridge penalty, ACSM recalibration and boosting.
   - The ridge penalty is chosen by 4-fold inner CV grouped by participant, within the
     training folds.
   - Boosting settings are fixed in advance (§5) and not tuned.
5. **Participant-disjoint evaluation.** Exp 009's folds already keep each participant in one
   fold, and the code asserts this.
6. **No look at outcomes before freezing.** The feature definitions, models, metrics and
   decision rule below are committed before any feature is computed. Any later code fix that
   could change a number is documented as a deviation.

## 4. Permitted inputs, identical across models

All models draw from one permitted pool. Comparisons state which subset each model uses, so
a gain is attributable to inputs or to model form, never to hidden extra information.

| Set | Variables | Notes |
| --- | --- | --- |
| **D** (demographics) | age, sex (female = 1), body mass (kg), height (cm) | All self-reportable |
| **S** (submaximal) | `hr_start`: median of the first 10 valid HR values of the test | Near-rest, walking HR |
| | `hr_slope`: least-squares slope of HR on speed over running breaths (≥ 6.5 km/h) before the cutoff, bpm per km/h | How fast HR climbs with pace |
| | `speed_at_cutoff`: median treadmill speed over the 10 breaths whose median HR first reached the cutoff, km/h (§13.1) | Pace at which HR reaches 85% of predicted maximum |
| | `protocol_ramp`: 1 if the speed increments before the cutoff are ramp-like | Design covariate; HR lags speed more on ramps |

Each S feature has a counterpart computable from stage-level data (resting HR, slope over
stages, interpolated speed at the cutoff). Exp 013 needs those counterparts to validate on
TCD. Nothing beyond D and S is permitted in this experiment.

## 5. Models

| Name | Inputs | What it tests |
| --- | --- | --- |
| `mean` | none | Floor: predicts the training mean |
| `mass_only` | body mass | How much of the target is body size alone (§6) |
| `acsm` | HR, speed, age (subset of S + D) | Standard submaximal extrapolation, **no fitting** (below) |
| `acsm_cal` | `acsm` estimate | Linear recalibration of `acsm` on the training folds |
| `ridge_D` | D | Conventional demographic model |
| `ridge_S` | S | HR-speed information without demographics (ablation) |
| `ridge_DS` | D + S | Conventional regression on the full permitted pool |
| `gbm_DS` | D + S | Non-linear model on the same inputs |

**ACSM submaximal extrapolation.**
1. Convert each running breath before the cutoff to an oxygen cost with the ACSM running
   equation at zero grade: VO2 = 0.2 × speed (m/min) + 3.5 mL/kg/min (§13.2).
2. Fit HR = a + b × VO2_ACSM by least squares.
3. Solve for VO2 at HR = 208 − 0.7 × age; that is the relative estimate.
4. Absolute = relative × mass / 1000.

This is the textbook method. It assumes steady state and level running, and the ramp
protocol violates the first. `acsm_cal` shows whether the method carries information once
its systematic bias is removed.

**Fixed settings.**
- Ridge: inputs standardised on the training folds; penalty from 13 values between 0.001 and
  1000 by inner CV.
- Boosting: scikit-learn `HistGradientBoostingRegressor` with 8 leaves, learning rate 0.05,
  300 iterations, at least 20 samples per leaf, L2 1.0, seed 10. No tuning.
- Missing features: training-fold median plus a missing indicator. The share of missing
  values is reported per feature.

## 6. Relative versus absolute VO2 peak

- **Relative VO2 peak** (mL/kg/min) is absolute VO2 peak divided by body mass. It is the
  conventional fitness measure and the **primary** target.
- Because mass is also an input, a model can predict part of relative VO2 peak from mass
  alone (heavier people tend to have lower values) without any information about the heart.
- **Absolute VO2 peak** (L/min) is dominated by body size and sex, so demographics will
  explain much more of it. A high R² for absolute is therefore not evidence of fitness
  information.

Handling:
1. Both targets are modelled separately with the same models and inputs.
2. `mass_only` is reported for both, so the contribution of body size is visible.
3. The quantity of interest is the **gain of S over D** (`ridge_DS` − `ridge_D`), reported for
   both targets. A gain on relative that vanishes on absolute, or the reverse, is discussed,
   not explained away.
4. As a consistency check, absolute predictions divided by mass are scored against relative
   labels.

## 7. Validation and metrics

- **Folds.** Exp 009's 5 participant-disjoint development folds. Each test is predicted once,
  by models trained on the other 4 folds.
- **Unit.** A participant's error is the mean absolute error over their tests. The headline
  metric is the **participant-mean MAE**, in mL/kg/min and L/min.
- **Uncertainty.**
  - 95% intervals come from 2,000 participant-level bootstrap resamples (seed 10), for each
    model's MAE and for **paired** differences between models.
  - The spread of the 5 per-fold MAEs is also reported.
- **Secondary metrics.**
  - RMSE, R² and calibration slope (regression of label on prediction), with bootstrap
    intervals.
  - Bland-Altman mean bias and 95% limits of agreement, on each participant's first test, so
    observations are independent.
- **Subgroups** (descriptive): sex, age band (18-29, 30-44, 45+), protocol, and label tertile.
  The label tertile shows regression to the mean: under-prediction of the fittest and
  over-prediction of the least fit.

## 8. Hypotheses and decision rules

**Primary** (one test, relative VO2 peak): `ridge_DS` has lower participant-mean MAE than
`ridge_D`. Difference d = MAE(`ridge_DS`) − MAE(`ridge_D`):
- **supported** if the 95% interval of d lies below 0;
- **not supported** if it includes 0;
- **reversed** if it lies above 0.

**Secondary** (reported with intervals, no claims of confirmation):
- `ridge_DS` against `acsm_cal`: regression against physiology.
- `gbm_DS` against `ridge_DS`: non-linearity on the same inputs.
- `ridge_S` against `ridge_D`: HR-speed alone against demographics alone.
- `acsm` against `mean`: does the uncalibrated textbook method beat a constant?
- All of the above for absolute VO2 peak.

**Model carried forward to the sealed evaluation (Exp 013).** On relative VO2 peak, among
`acsm_cal`, `ridge_D`, `ridge_DS` and `gbm_DS`, take the simplest whose development MAE is
within 0.25 mL/kg/min of the lowest. Simplicity order: `acsm_cal`, `ridge_D`, `ridge_DS`,
`gbm_DS`.
- The margin is about 0.5% of the mean label and about 3% of its standard deviation (from
  Exp 009). A smaller difference is not worth extra complexity.
- Exp 013 will compare that model with `ridge_D` and `acsm_cal` on the sealed sets, under its
  own pre-registration.

**What counts as meaningful.**
- A supported primary result with a gain the interval puts well above zero. Even then, it is
  only meaningful in relation to the inputs' limits (§9).
- A not-supported result means that, under this cutoff and these features, submaximal HR and
  speed add nothing measurable to demographics. It would be reported as the main finding and
  would change Phase 2's direction.
- Lowest error alone is not a finding.

## 9. Limitations of the 85% predicted-HRmax cutoff

1. **Predicted maximum HR is imprecise.** Age-based equations, including 208 − 0.7 × age,
   commonly miss an individual's true maximum by around 10 bpm. So the cutoff falls at a
   different fraction of each person's **true** maximum.
   - People whose true maximum is below the prediction stop closer to their real limit.
   - People whose true maximum is above it stop earlier.
   - That error is not random with respect to fitness or age. Features may partly encode how
     wrong the age equation is for a person, rather than fitness.
2. **85% is not everyday easy running.** For many runners it is near or above the
   ventilatory threshold. Results describe moderately hard submaximal running on a
   treadmill, not easy outdoor runs.
3. **`speed_at_cutoff` is close to a performance measure.** It is legitimately VO2-free and a
   watch could observe it, but it is the most label-adjacent input. Its weight is reported,
   and the sensitivity analyses show how much of any gain depends on how hard the window is.
4. **The cutoff decides who is in the cohort.** 34 tests were excluded for too little running
   before it (Exp 009). Those are people whose HR rose fastest, so the cohort is slightly
   selected.
5. **The cutoff was moved from 80% to 85%** after a count-only dry run (disclosed in Exp 009).
   Lower cutoffs are therefore a pre-registered sensitivity analysis, not an afterthought.
6. **Lab conditions.** ECG-grade HR, level treadmill, controlled speed. Wrist HR outdoors is
   noisier, and speed there varies with terrain and wind.

## 10. Sensitivity analyses (pre-registered, descriptive)

1. **Earlier cutoffs (75% and 80% of predicted maximum).** Features are recomputed at each
   cutoff, on the subset of tests with at least 60 s of running before the 75% cutoff, and
   all models are scored on that same subset. If the gain of S over D shrinks sharply at
   lower cutoffs, the information sits in the hard part of the window.
2. **Maximal tests only**: tests meeting both maximality criteria (55% of development tests).
   Checks whether the result depends on label quality.
3. **First test per participant only**: removes repeated-test effects.
4. **By protocol**: ramp and step separately.

## 11. Outputs

- Aggregate tables and figures go to `reports/experiments/exp010/`: per-model metrics with
  intervals, paired differences, per-fold MAE, Bland-Altman, subgroups, sensitivity, feature
  missingness and ridge coefficients.
- Participant-level predictions go to `data/phase2/exp010/` (git-ignored), with hashes in
  `manifest.json`.

## 12. What will be committed before the run

1. This document and `configs/exp010.json`, after your approval.
2. Then the code and its tests, including the leakage tests in §3, committed unchanged before
   the run. The run refuses to start otherwise, as in Exp 008 and 009.
3. Any change to this plan after approval is recorded as a dated deviation in this file.

## 13. Clarifications at approval (2026-11-09, before any code ran)

Requested at approval; they fill in details §3-§5 left open and change no model, metric or
decision rule.

### 13.1 How `speed_at_cutoff` is calculated

- **Cutoff breath.** HR is cleaned as in Exp 009 (values outside 40-230 bpm set missing). At
  each breath, the trailing median of that breath's HR and the 9 before it is computed; all
  10 must be valid, otherwise the median is missing at that breath. The cutoff breath is the
  first breath whose trailing median is at or above 0.85 × (208 − 0.7 × age).
- **Causal by construction.** The trailing median uses only the cutoff breath and earlier
  breaths. Unlike Exp 009's eligibility check, the feature code does not look at the end of
  the exercise phase, so nothing after the cutoff breath can move the cutoff. For every
  eligible test the two cutoffs must agree exactly; the run asserts it.
- **Value.** `speed_at_cutoff` is the median treadmill speed over the same 10 breaths whose
  median HR crossed the threshold (the cutoff breath and the 9 before it).
  - It pairs speed with exactly the breaths that define the HR crossing.
  - Speed is the treadmill's set speed, so it has little noise. The median still stops a
    single mistimed breath at a speed change from setting the value.
- **No interpolation.** HR and speed are sampled on the same breaths, and the crossing is
  defined at a breath. Interpolating between breaths would add a modelling choice without new
  information. The trailing median lags instantaneous HR by about 5 breaths (about 10 s); this
  lag is part of the definition and is not corrected.
- **Never reaching the threshold.** Tests whose median HR never reaches the cutoff were
  excluded by Exp 009 (`cutoff_not_reached`), so no eligible test lacks it. At the 75% and 80%
  sensitivity cutoffs the threshold is lower, so it is always reached no later than the 85%
  one; the run asserts this. If a value were ever missing, the general missing-feature rule
  (§5) would apply. No test is dropped for this feature.
- **Other S features** keep their definitions in §4. They use breaths strictly before the
  cutoff breath; `running_seconds`, the input-window length check, does too.
- **Tests.** A unit test changes every breath after the cutoff breath (HR, speed and time
  order kept) and checks that all four features and the ACSM estimate are unchanged. Another
  checks that a single-breath HR spike cannot trigger the cutoff.

### 13.2 ACSM equation and treadmill grade

- **Equation.** The ACSM metabolic equations are:
  - walking (about 50-100 m/min): VO2 = 0.1 × S + 1.8 × S × G + 3.5;
  - running (above 134 m/min, or above 80 m/min when truly jogging): VO2 = 0.2 × S + 0.9 × S
    × G + 3.5;
  - with S in m/min, G the fractional grade and VO2 in mL/kg/min.
- **Which breaths.** Only breaths at or above 6.5 km/h (108 m/min) before the cutoff enter the
  fit, and they use the **running** equation.
  - 6.5 km/h is Exp 009's frozen running threshold.
  - Gait is not recorded. Between 6.5 and 8 km/h (108-134 m/min), ACSM allows either equation
    depending on whether the person walks or jogs. On a running test past the warm-up,
    jogging is the more likely gait.
  - The 5 km/h warm-up walk is excluded, as in §5. Mixing gaits would put a step change in
    oxygen cost into the HR regression.
- **Assumption check (descriptive).** `acsm_8kmh` and `acsm_cal_8kmh` repeat the method using
  only breaths at or above 8 km/h, where the running equation applies without ambiguity. They
  are compared with `acsm` and `acsm_cal` and do not enter the primary test or model
  selection.
- **Grade.** The Málaga files record speed only. The PhysioNet description (checked
  2026-11-09) gives the treadmill (PowerJog J series), the protocol and the 5 km/h
  warm-up and recovery, but does not state an incline. The grade is therefore assumed to be
  **0%** (level), as recorded in Exp 009.
  - If the lab used a constant incline, such as the 1% sometimes used to mimic outdoor running,
    the running equation underestimates oxygen cost by 0.9 × S × G. At 12 km/h and 1%, that is
    about 1.8 mL/kg/min.
  - That error is nearly a constant offset, which `acsm_cal` absorbs. The uncalibrated `acsm`
    is the variant exposed to it.
  - No grade enters any other model.
- **Failed extrapolation.**
  - The estimate is missing when:
    - fewer than 10 running breaths with valid HR, or fewer than 2 distinct speeds, precede
      the cutoff;
    - HR does not rise with oxygen cost (slope ≤ 0);
    - the extrapolated value falls outside 10-100 mL/kg/min. This is a label-free
      plausibility rule; human VO2 peak lies well inside that range.
  - When the estimate is missing:
    - `acsm` predicts the training-fold mean;
    - `acsm_cal` uses the §5 rule (training median plus a missing indicator).
  - The count of failures is reported.

### 13.3 Other details fixed before the run

- **Inner CV scoring.** The ridge penalty is chosen by mean squared error, the loss ridge
  itself minimises, in the 4-fold participant-grouped inner CV.
- **Training rows.** Models train on tests, unweighted. Evaluation weights participants
  equally (§7).
- **R², RMSE and calibration slope.** These give each participant a total weight of 1, split
  across their tests, matching the participant-mean MAE.
- **Sensitivity analyses** refit every model inside each subset, with the same outer folds,
  and report both targets.
- **Duplicate timestamps.** 308 development tests repeat at least one breath time, sometimes
  with different values. The feature code keeps whichever row Exp 009's cleaning kept: it uses
  the same default sort, and a stable sort would move 2 cutoffs. A label-free dry run
  confirmed that, with this rule, all 631 cutoffs and input-window lengths equal Exp 009's.
  The run asserts it again.
- **Dry run.** Before this commit, the whole pipeline was run once with random fake labels to
  check that it completes. No real label or real result was looked at.
- **Labels.** Labels are not trimmed. Exp 009 already applied the objective data-quality
  rules: valid-breath share, VO2 and VCO2 range per breath, and HR range. No further exclusion
  is made, and none may depend on a label or a model's error.
