# Experiment 011 pre-registration: a field-learned prior for estimates from very little running

Status: **approved and run** (2026-11-09), at commit `9138463`, with no deviations. Results are in
`reports/experiments/exp011/summary.md`. All four choices in §12 were approved as proposed. The safeguards
requested at approval, and the implementation details fixed before any code ran, are in §13.
Frozen together with `configs/exp011.json`. At approval nothing had been run: no prior had been
fitted, no feature computed and no model fitted.

## 1. Question

Phase 1 found that most of what a model learns about a runner arrives in their first few
runs. Exp 010 found that heart rate and speed from the easy part of a treadmill test add real
information about measured VO2 peak (−0.55 mL/kg/min against demographics alone), and that
the gain survives at a 75% cutoff.

Exp 011 asks the low-data version of that question. With only **2 minutes of easy running**,
does a population prior on each person's HR-speed curve make the curve estimate useful? The
prior is learned from the 714 FitRec training-split runners with usable runs, with no VO2 labels. The alternative
is fitting each person's curve on their own data alone.

This is approach C of the Phase 2 proposal. A null result is informative, and the plan treats
it as the main finding if it occurs.

## 2. Data and sealing

- **Málaga**: development folds 0-4 from Exp 009 only (631 tests, 553 adults). Labels are Exp
  009's VO2 peak.
  - Sealing works exactly as in Exp 010 (§2 and §13.3 there): sealed tests are dropped as the
    breath file is parsed, the gas columns are never parsed, and TCD is never opened.
  - The loader and cutoff code are reused from Exp 010 unchanged.
- **FitRec (unlabelled)**: usable runs (`data/processed/usable_runs.parquet`) of athletes in
  Phase 1's **training** split only.
  - Phase 1's test athletes are not used. Their one-time evaluation (Exp 008) is spent, and
    keeping them out keeps that rule simple.
  - FitRec contains no VO2 or fitness label. It is used only to fit the prior (§4).

## 3. Leakage controls

1. **Inputs end at the frozen cutoff.**
   - Every budget window ends at the earlier of the budget and Exp 010's 85% cutoff breath.
     No budget ever sees a breath at or after the cutoff.
   - A unit test changes every breath after the window and checks that the features do not
     change.
2. **Gas and performance variables are excluded.** The same rules and tests as Exp 010 apply.
3. **The prior never sees a label.**
   - The FitRec prior is fitted on FitRec only.
   - The lab-recentred prior (§4.3) uses curve estimates from Málaga **training-fold**
     participants, which contain no labels. It is refitted inside every outer fold.
4. **Everything fitted is fitted inside training folds.** This covers the ridge mapping to VO2
   peak, standardisation, the penalty and the residual variance used for intervals. The
   method is the same as Exp 010.
5. **No look at outcomes before freezing.** Feature definitions, prior settings, models,
   metrics and decision rules are committed before any Málaga feature is computed.
   - Fitting the FitRec prior uses no Málaga data. It may be run and inspected before freezing
     to check that it converges.
   - Its fitted values are then frozen into the run's outputs and reported.

## 4. The per-person HR-speed curve

### 4.1 Model (identical in every arm)

For one person in one session:

```
HR(t) = a + b × v_τ(t) + ε(t)
```

- `v_τ` is treadmill (or GPS) speed passed through a first-order lag with time constant τ.
  This is Phase 1's `ewm_irregular`, so the curve allows for HR trailing a change in speed.
- `a` is HR at zero lagged speed, in bpm, and `b` is bpm per km/h.
- **τ is fixed** at one population value fitted on FitRec (§4.2). It is not fitted per
  person, so the arms differ only in how `a` and `b` are estimated.
- **Data points.** HR and lagged speed are averaged in consecutive 15-second bins, using only
  running at 6.5 km/h or more (Exp 009's threshold). Binning reduces the breath-to-breath
  autocorrelation that would otherwise make posteriors overconfident. A bin needs at least
  3 valid HR values.
- **Noise.** σ, the residual SD per bin, is one pooled value used in every arm. *Fixed at
  approval: it is estimated from Málaga training-fold bins, not FitRec (§13.2).*

### 4.2 FitRec prior (primary arm)

- **Runs used.** Runs of training-split athletes with at least 20 minutes of qualifying bins:
  - speed 6.5-20 km/h;
  - |grade| below 2%, so near-level running;
  - the first 2 minutes dropped.
  - At most 5 runs per athlete, chosen by a seeded hash, with each athlete weighted equally.
- **τ.** τ is the value on the grid {15, 30, 45, 60, 90, 120} s that minimises pooled
  per-run residual variance.
- **Per-run fit.** Within each run, (a, b) is fitted by ordinary least squares on the bins.
- **Prior.** The prior is a Gaussian N(μ, Σ) over (a, b).
  - μ is the athlete-weighted mean of the per-run estimates.
  - Σ is their covariance minus the mean estimation covariance, clipped to positive
    semi-definite. This is a method-of-moments hierarchical estimate.
- **Posterior.** For each Málaga test and budget, the posterior over (a, b) is the conjugate
  Gaussian update of N(μ, Σ) with the person's bins and σ.

### 4.3 Comparison arms

| Arm | How (a, b) is estimated | Role |
| --- | --- | --- |
| `flat` | Ordinary least squares on the person's bins (no prior) | Primary comparator |
| `fitrec_prior` | Posterior mean under the FitRec prior | **Primary arm** |
| `lab_prior` | Posterior mean under N(μ_lab, Σ). μ_lab is the mean full-window OLS estimate of Málaga training-fold participants; Σ is FitRec's | Secondary: separates "a prior helps" from "the FitRec prior transfers" |
| `pooled` | μ only (every person gets the population curve) | Floor: the curve carries no personal information |

When `flat` is undefined (fewer than 3 bins, or one distinct speed), its features are missing.
They are then handled by Exp 010's rule: training median plus a missing indicator. The share
of missing values is reported per budget.

### 4.4 From curve to VO2 peak

Every arm produces the same three curve features:

- `a_hat` and `b_hat`;
- `v85_hat = (0.85 × (208 − 0.7 × age) − a_hat) / b_hat`, the speed at which the curve reaches
  the Exp 010 cutoff.
  - At small budgets, this is an **extrapolation**, unlike Exp 010's observed
    `speed_at_cutoff`.
  - It is undefined when b_hat ≤ 0, and is then handled by the missing-value rule.

The mapping is ridge regression on D + {a_hat, b_hat, v85_hat}, with Exp 010's settings
(13 penalties, 4-fold participant-grouped inner CV, mean squared error). It is fitted
separately per arm and per budget, inside the training folds.

## 5. Budgets

The budget is running time from the first breath at 6.5 km/h or more: **2 (primary), 3 and
5 minutes**, plus the **full window** up to the 85% cutoff.

- Each window is capped at the cutoff. In Exp 010, 10% of tests had less than about 2 minutes
  of running before the cutoff, so about 1 test in 10 is capped at 2 minutes; more are at larger budgets.
- The share of capped tests per budget is reported.
- Capping is not random: fitter people run longer before reaching the cutoff. Larger budgets
  therefore select on fitness, which is one more reason the primary budget is the smallest.

## 6. Models compared at each budget

| Name | Inputs |
| --- | --- |
| `ridge_D` | D only (Exp 010's model, refitted; constant across budgets) |
| `curve_pooled`, `curve_flat`, `curve_fitrec`, `curve_lab` | D + the arm's three curve features |
| `ridge_DS_budget` | D + Exp 010's four S features recomputed on the budget window (benchmark without a curve model) |

## 7. Validation, metrics and uncertainty

- **Folds, unit and bootstrap**: identical to Exp 010.
  - Exp 009's 5 participant-disjoint folds.
  - The metric is participant-mean MAE in mL/kg/min.
  - Paired 95% intervals come from 2,000 participant bootstrap resamples (seed 11).
- **Learning curve**: MAE of every model at every budget, with intervals.
- **Predictive intervals** for the curve arms:
  - 1,000 draws from the person's posterior over (a, b) are passed through the fitted ridge
    mapping.
  - The training-fold residual variance of the mapping is added.
  - The 80% and 95% intervals are read from the resulting distribution.
  - For `flat`, the draws come from the OLS sampling distribution.
- **Reported for intervals**: coverage on held-out folds and median interval width per budget.
- **Domain shift**: FitRec μ against the Málaga training-fold mean of full-window (a, b),
  descriptive.

## 8. Hypotheses and decision rules

**Primary (one test, relative VO2 peak, 2-minute budget).** `curve_fitrec` has lower
participant-mean MAE than `curve_flat`. The difference is d = MAE(`curve_fitrec`) −
MAE(`curve_flat`):

- **supported** if the 95% interval of d lies below 0;
- **not supported** if it includes 0;
- **reversed** if it lies above 0.

**Secondary (descriptive, with intervals).**

1. `curve_fitrec` against `ridge_D` at 2 minutes: does 2 minutes of running add anything to
   demographics at all?
2. `curve_lab` against `curve_fitrec` at 2 minutes: is the field prior worse than a
   lab-centred one, which would show a domain shift?
3. `curve_fitrec` against `curve_flat` at 3 and 5 minutes and at the full window: the expected
   shape is a gain that shrinks as data grow.
4. `curve_fitrec` against `ridge_DS_budget` at each budget.
5. Coverage of 80% and 95% intervals within 5 percentage points of nominal (proposal §5C).
   Widths should shrink with budget.
6. All of the above for absolute VO2 peak.

**What would count as meaningful.**

- A supported primary result means a field prior makes very short efforts usable. It matters
  only if secondary 1 also shows a gain over demographics.
- If the prior beats `flat` but not `ridge_D`, the prior is only repairing a bad per-person
  fit. That would be reported as such.
- A not-supported result with good coverage is still useful: honest uncertainty from a
  2-minute effort.

**No model selection.** Exp 011 does not change the model carried to Exp 013 (`ridge_DS`,
from Exp 010). Adding a curve model to Exp 013 would need Exp 013's own pre-registration to
say so before any sealed data is opened.

## 9. Limitations

1. **Domain shift.**
   - FitRec is outdoor GPS speed on varied terrain; Málaga is a level treadmill.
   - Outdoor running at the same speed costs more oxygen (air resistance), and GPS speed is
     noisy.
   - The FitRec μ may sit at a different HR level from the lab. The `lab_prior` arm and the
     domain-shift table exist to expose this, not to hide it.
2. **A session is not a person.** A FitRec prior over single runs includes day-to-day variation
   (heat, fatigue). That widens Σ, which makes the prior weaker but not wrong.
3. **Linear curve.** HR-speed is close to linear over submaximal running but bends near the
   top. Windows end at 85% of predicted maximum, where linearity is reasonable.
4. **Fixed τ.** One population response time ignores individual kinetics. It keeps the arms
   comparable; per-person τ is a possible follow-up.
5. **The noise model is approximate.** 15-second bins reduce but do not remove
   autocorrelation, so posterior uncertainty may be too narrow. The coverage results will
   show it.
6. **Everything in Exp 010's §9 still applies**, especially the imprecision of predicted
   maximum HR, which enters `v85_hat` directly.

## 10. Outputs

- Aggregate tables and figures go to `reports/experiments/exp011/`:
  - the learning curve figure;
  - the FitRec prior (μ, Σ, τ, σ, and counts of runs and athletes);
  - the domain-shift table;
  - metrics and paired differences per budget;
  - coverage and width;
  - missingness and capping.
- Participant-level outputs go to `data/phase2/exp011/` (git-ignored), with hashes in
  `manifest.json`.

## 11. What will be committed before the run

1. This document and `configs/exp011.json`, after approval.
2. The code and its tests, committed unchanged before the run, including:
   - the leakage test of §3;
   - a test that the conjugate update matches a brute-force posterior on synthetic data;
   - a test that `flat` equals OLS.
   The run refuses to start otherwise.
3. Any change after approval is recorded as a dated deviation here.

## 12. Choices to check at approval

1. **Primary budget: 2 minutes.** It is the smallest budget, so it is the least capped (about 1 test
   in 10). 3 minutes would also be defensible.
2. **Primary prior: FitRec**, rather than lab-recentred. This is the scientific bet in the
   proposal. The lab prior is secondary because it uses Málaga's own curve distribution.
3. **One fixed τ** fitted on FitRec, rather than per-person τ.
4. **No change to Exp 013** from this experiment.

## 13. Safeguards and details fixed at approval (2026-11-09, before any code ran)

### 13.1 Safeguards requested at approval

1. **The arms differ only in the prior.** `curve_flat`, `curve_fitrec`, `curve_lab` and
   `curve_pooled` share everything except the prior on (a, b):
   - the same Málaga breaths, budget windows, 15-second bins, lag τ and noise σ;
   - the same three features and the same clipping, plausibility and missing-value rules;
   - the same ridge mapping and interval procedure.
   `curve_flat` is the same Gaussian update with a flat prior, so its point estimate is OLS
   and its uncertainty is σ²(XᵀX)⁻¹. A unit test checks that with an uninformative prior the
   update returns OLS.
2. **τ comes from FitRec training data alone.** It is chosen on the grid by the pooled residual
   variance of the FitRec prior runs (§4.2). No Málaga data enters that choice, and τ is
   frozen before any Málaga feature is computed. Its value and the residual variance at every
   grid point are reported.
3. **Two-minute features are strictly causal.**
   - The lag filter runs forward from the first breath of the test.
   - Every feature at a budget uses only breaths inside that budget's window, which always
     ends before Exp 010's cutoff breath.
   - A unit test changes every breath after the window (HR, speed and gas) and checks that all
     curve features and the budget S features are unchanged.
4. **Extrapolation stability is reported** for every arm and budget:
   - the share of `v85_hat` above the highest, or below the lowest, lagged speed observed in
     the person's bins;
   - the share with b_hat ≤ 0;
   - the share outside the pre-specified plausible range of **5-25 km/h**;
   - the shares of a_hat and b_hat clipped (§13.2).
   A `v85_hat` with b_hat ≤ 0 or outside 5-25 km/h is set to missing and imputed by the
   training-median rule, identically in every arm.
5. **Results are reported whatever the primary outcome.** Uncertainty (coverage and width) and
   the lab-centred comparison are reported in full whether the FitRec prior helps, fails or
   reverses.

### 13.2 Details the draft left open

- **σ (likelihood noise).** σ is the participant-weighted residual SD of 15-second bins
  around each person's full-window OLS curve, over Málaga **training-fold** participants. It is
  refitted in every outer fold and uses no label.
  - The draft said σ would come from FitRec. FitRec samples arrive every 5-30 s from a
    consumer strap, so a FitRec residual SD is not on the scale of a 15-second Málaga bin of
    about 6 breaths.
  - The FitRec 30-second-bin σ is reported for comparison.
  - σ is shared by every arm, so it does not favour any of them.
- **FitRec bins and run selection.**
  - Runs come from Phase 1's training split, through the same loader as Exp 001-007
    (`load_training_workouts`). Its guard stops the run if a test-split athlete appears.
  - For each athlete, runs are ranked by a hash of (seed, athlete, workout). The first 15 are
    candidates, and the first 5 candidates that qualify are used.
  - **Samples.** Speed is GPS segment speed (Phase 1's `segment_signals`). A sample qualifies
    when:
    - HR is 30-230 bpm (Phase 1's bounds);
    - speed is 6.5-20 km/h;
    - the 60 s lagged grade is within ±2%;
    - it is at least 2 minutes into the run.
  - **Bins.** Bins are 30 seconds, because FitRec sampling is sparser than Málaga's. A bin
    needs at least 2 qualifying samples.
  - **Runs.** A run qualifies with at least 40 bins (20 minutes) and an SD of bin mean speed of
    at least 0.5 km/h, so its slope is estimable. This rule does not depend on τ.
- **Málaga budget windows.**
  - Running time is accumulated as in Exp 009/010: the time since the previous breath, summed
    over breaths at 6.5 km/h or more.
  - A budget window runs up to and including the first breath at which running time reaches
    the budget. Where it stops therefore depends only on breaths inside it. It never includes
    the cutoff breath or anything after it.
  - A window that reaches the cutoff before the budget is "capped".
  - Bins are 15 s, counted from the first running breath. They use running breaths with valid
    HR, and need at least 3 HR values.
  - `curve_flat` is undefined (missing) with fewer than 3 bins, or when the bins' lagged
    speeds span less than 0.2 km/h.
- **Clipping.** a_hat and b_hat are clipped to the 1st-99th percentile of the training-fold
  values of the same arm and budget. This happens inside every outer fold and identically in
  every arm, so one wild OLS fit cannot dominate the ridge mapping.
- **`ridge_DS_budget`.**
  - `hr_start`, `hr_slope` and `protocol_ramp` are Exp 010's definitions on the budget window.
  - The speed feature is the median speed of the window's last 10 breaths.
  - At the full window, the model uses Exp 010's four features exactly, so it reproduces Exp
    010's `ridge_DS`.
- **Intervals.**
  - For every test, 1,000 draws of (a, b) from the arm's posterior go through the same
    features, clipping and ridge mapping. Normal noise with the mapping's residual variance is
    added.
  - The residual variance comes from 4-fold participant-grouped out-of-fold predictions within
    the training folds.
  - `curve_pooled` draws from the prior itself.
  - Coverage is participant-weighted, like the MAE.
- **Dry runs before the commit.**
  - Fitting the FitRec prior uses no Málaga data, so it may be run before the commit to check
    that it works (§3.5).
  - The whole pipeline may be run once with random fake labels.
  - No real label or result is looked at before the commit.
- **What the dry runs showed (no labels, no results).**
  - The FitRec prior fit: 2,855 runs from 648 athletes.
  - The frozen rule picked τ = 120 s, the top of the grid; FitRec residual variance was still
    falling. The grid is **not** extended, because that would be a choice made after seeing a
    value. The report flags it.
  - The label-free domain-shift table already shows FitRec curves far from Málaga's: mean b
    of about 4 against about 11 bpm per km/h. This is the transfer risk in §9.1, now visible
    before the run.
  - The fake-label dry run completed and gave chance-level results for every model.
