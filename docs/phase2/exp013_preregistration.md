# Experiment 013 pre-registration: one-time evaluation on the sealed sets

Status: **run** (2026-11-10). Results are in `reports/experiments/exp013/summary.md`, and the deviations, including an invalid first TCD run and its approved corrected re-run, are in §13. The plan was approved and frozen on 2026-11-10. Four adjustments requested at review are in §12,
and one deviation is in §13.

**Neither sealed set has been opened.** The evaluation code, its tests and the frozen models
(`configs/exp013_frozen_models.json`, SHA-256 in `configs/exp013_frozen_models.sha256`) are
committed. Opening waits for a final go-ahead.

## 1. Purpose

Phase 2's single confirmatory test. Does Exp 010's model, which uses heart rate and speed from
the easy part of a treadmill test plus demographics, estimate **measured VO2 peak** better than
demographics alone in:

- 141 Málaga participants it has never seen;
- a second lab (Trinity College Dublin, TCD)?

Everything here is VO2 peak from gas analysis, not VO2 max (Exp 009: only 55% of Málaga tests
show a clear maximum).

Development (Exp 009-012) and testing stay separate:

- every model, preprocessing step, penalty, imputation value and calibration is fitted on
  Málaga **development** participants only, then frozen and committed before either sealed set
  is opened;
- nothing is refitted, recalibrated or tuned on sealed data;
- each sealed set is opened once.

Exp 011 (2-minute curves) and Exp 012 (Phase 1 transfer) stay **exploratory**. They are not
part of any confirmatory model.

## 2. Frozen models (fitted on Málaga development participants only)

| Model | Inputs | Fitted on | Used for |
| --- | --- | --- | --- |
| `ridge_DS` | D + Exp 010's four breath-level features | All 631 development tests (553 people) | Málaga internal: confirmatory model |
| `ridge_D` | D (age, sex, mass, height) | All 631 development tests | Málaga internal: comparator |
| `ridge_DS_stage_ext` | D + `hr_slope_stage`, `speed_at_cutoff_stage`, `protocol_ramp` (§4.2; **no `hr_start`**, §12.2) | The 572 stage-eligible development tests (501 people), stage-simulated at 1 km/h | TCD: confirmatory model |
| `ridge_D_stage` | D | The same 572 tests | TCD: comparator |
| `acsm_cal` | Exp 010's recalibrated ACSM estimate | All 631 development tests | Málaga internal: secondary, descriptive |

- **Fitting.** Exp 010's settings:
  - median imputation plus missing indicators;
  - standardisation;
  - ridge penalty chosen from 13 values by 4-fold participant-grouped CV on MSE, within
    development data.
- **Why separate TCD fits.** The two TCD models are fitted on the same development tests, so
  the TCD comparison is paired on equal training data.
- **Freeze step, after approval and before opening.** Each model's coefficients, scaler,
  imputation medians and penalty go into `configs/exp013_frozen_models.json`. These are
  aggregate parameters only, with no participant rows. The file's hash is recorded, and it is
  committed. The evaluation code loads only that file, checks the hash, and cannot refit.

## 3. Málaga internal test set

- **Cohort.** Exp 009's sealed participants: **141 people, 170 eligible tests**. The cohort
  rules are frozen; there are no new exclusions.
- **Inputs.** The same code as Exp 010:
  - the causal 85% cutoff;
  - the four features from breaths before it;
  - the gas columns never parsed for features.
- **Labels.** Exp 009's VO2 peak (highest 10-breath mean in the exercise phase), computed
  only at opening, by the same function.
- **Primary.** `ridge_DS` against `ridge_D` on relative VO2 peak (§6).
- **Secondary (descriptive).** `ridge_DS` against `acsm_cal`, and absolute VO2 peak.

## 4. TCD (external)

### 4.1 Cohort and label

- **Cohort.** Exp 009's eligible running tests: **240 tests from 158 people**. The cohort
  rules are frozen:
  - adults only;
  - the 85% HR threshold must be reached at stage level;
  - at least 2 stages below it.
  Participants are reconstructed from (gender, date of birth), and the date of birth is never
  stored.
- **Label.** TCD's own reported VO2 peak, from the summary file's `vo2max` column, which
  Exp 009 deliberately never read. What it represents is verified in §12.1.
  - **Unit rule**, fixed now and blind to performance: if the column's median is between 20
    and 100, it is relative (mL/kg/min). If it is between 1 and 8, it is absolute (L/min) and
    is divided by mass. Otherwise the evaluation stops and the problem is reported.
  - The per-file label sheet (Sheet3) is read only to report agreement with the summary
    column. It is never used as a label.
- **Missing labels.** A test with a missing label is excluded and counted. No other exclusion
  is allowed.

### 4.2 Stage-level features (defined before any TCD label is read)

TCD's protocol (Zenodo 10841412, §2):
- 0% grade, on a PowerJog treadmill (the same make as Málaga);
- after a 15-minute warm-up and 10 minutes of rest, a 3-minute standing rest;
- then 3-minute stages, speed rising by at least 1 km/h each;
- HR is the mean of each stage's final minute.

Exp 009 reads these stage rows and drops speeds outside 4-30 km/h and HR outside 40-230 bpm.

| Feature | TCD definition | Málaga development counterpart (for fitting) |
| --- | --- | --- |
| ~~`hr_start`~~ | **Not used** in the external model (§12.2): TCD's resting HR (seated or standing rest after a warm-up) and Málaga's start-of-test HR are different measurements | — |
| `hr_slope_stage` | Least-squares slope of stage HR on stage speed over the input stages (stages before the first stage at or above 0.85 × (208 − 0.7 × age)); needs at least 2 | The same function on pseudo-stages |
| `speed_at_cutoff_stage` | Speed interpolated linearly between the last input stage and the first stage at or above the threshold, at the threshold HR | The same function |
| `protocol_ramp` | 0 (stepwise protocol) | Exp 010's value |

- **One implementation.** All four come from `src/fitrec/vo2/stages.py`
  (`stage_features`), which is tested and committed.
- **Missing values.** An undefined feature gets the development median plus a missing
  indicator, which is the frozen imputation. No TCD test is dropped for a missing feature.
- **Information beyond the cutoff.** `speed_at_cutoff_stage` uses the HR of the first stage
  at or above the threshold, so it includes one stage past the cutoff. That is the stage-level
  analogue of Exp 010's crossing breath, and the Málaga simulation does the same. It contains
  no gas data.

### 4.3 TCD secondary analyses (descriptive)

- Absolute VO2 peak.
- Mean bias (calibration-in-the-large), calibration slope and Bland-Altman, so systematic
  shift between labs is visible.
- Results by sex: 34% of TCD participants are female, against 12% in Málaga development.
- **No recalibration on TCD is allowed.** If predictions are biased, the bias is reported, not
  removed.

## 5. Metrics and uncertainty

As Exp 010:
- **Primary metric.** Participant-mean MAE: each participant's error is averaged over their
  tests, then averaged over participants.
- **Intervals.** Paired 95% intervals from 2,000 participant bootstrap resamples (seed 13),
  run separately for each dataset.
- **Secondary metrics.** RMSE, R², calibration slope, mean bias, and Bland-Altman limits on
  each participant's first test.

## 6. Decision rules

**One primary test per dataset, on relative VO2 peak.** The difference is d =
MAE(confirmatory model) − MAE(demographics comparator):

- **supported** if the 95% interval of d lies below 0;
- **not supported** if it includes 0;
- **reversed** if it lies above 0.

There is no correction for two tests: each answers a different question (same lab, other
lab), and both are reported whatever they show.

| Málaga internal | TCD | Statement |
| --- | --- | --- |
| supported | supported | The gain from submaximal HR and speed replicates on unseen people and in a second lab |
| supported | not supported or reversed | The gain holds on unseen people from the same lab; transfer to another lab is not shown |
| not supported | supported | Unexpected; reported as such, with no claim that the method works generally |
| not supported | not supported | The development gain did not replicate; Phase 2's main claim is not confirmed |

**Expected precision (stated before opening).**
- **Málaga.** The development gain was −0.55 mL/kg/min with 553 people. With 141 people the
  interval should be about twice as wide (roughly ±0.45), so even a true gain of this size
  could miss the bar.
- **TCD.** The stage simulation shows a gain of −0.42 to −0.55 under TCD-like conditions in
  development data. Domain shift (§7) may shrink it.
- A not-supported result will be reported as "not shown", never as evidence of no effect.

## 7. Domain shift and dataset differences (all reported)

| | Málaga | TCD | Expected effect |
| --- | --- | --- | --- |
| Population | Amateur and professional runners; 12% female (development) | Multi-sport athletes; 34% female | Different label and feature ranges |
| Warm-up | Short walk at 5 km/h, then the test | 15-minute run, 10-minute rest, 3-minute standing rest | `hr_start` means different things: start-of-test HR against true rest |
| Stages | Ramp (about 1.5 km/h per minute) or about 1-minute steps | 3-minute stages of at least 1 km/h | More time per stage, so HR is closer to steady state and higher at a given speed. That could lower `speed_at_cutoff_stage` for the same fitness and bias predictions low |
| HR value | Per breath (ECG) | Mean of each stage's final minute (telemetry) | The simulation averages each pseudo-stage's final third |
| Label | Highest 10-breath VO2 anywhere in exercise | Highest 10-breath VO2 in the final minute of the last stage | TCD labels may sit slightly lower |
| Grade | Not documented; assumed 0% | 0% (documented) | None expected |

Reported after opening:

- **Before any label is read:** distributions of D and the stage features in TCD against
  Málaga development, computed and written first.
- **After the labels are read:**
  - the label distributions;
  - mean bias and calibration slope.

## 8. Stage-format check (done 2026-11-10, Málaga development folds only)

The stage-feature definitions and the check's settings were committed (`1c0530e`) before it
ran. No sealed data was read. The full report is `reports/experiments/exp013/stage_check.md`.

**Simulation.**
- 1 km/h pseudo-stages from the first running speed.
- Stage HR and speed are averaged over the final third of each stage.
- The cutoff is applied at stage level, needing at least 2 input stages: 572 of 631 tests
  qualify.
- The comparison uses 5-fold participant-grouped CV on the same tests.

| Relative VO2 peak, MAE (95% CI) | ridge_D | ridge_DS (breath) | ridge_DS_stage |
| --- | --- | --- | --- |
| Stage-eligible (572 tests, 501 people) | 5.54 (5.17-5.92) | 5.01 (4.68-5.34) | **4.99** (4.66-5.32) |
| Step protocol only (187 tests) | 5.28 (4.67-5.92) | 4.93 (4.34-5.54) | 4.97 (4.36-5.60) |
| *Post hoc*: 2 km/h stages, median 3 input stages as in TCD (438 tests) | 5.39 | 4.95 | 4.97 |

- **Information lost by the stage format:** `ridge_DS_stage` − `ridge_DS` = −0.014 (−0.100 to
  +0.076). With TCD-like stage counts (post hoc), it is +0.025 (−0.094 to +0.148). **No
  measurable loss.**
- **Stage model against demographics:**
  - −0.55 (−0.77 to −0.34) on stage-eligible tests;
  - −0.30 (−0.60 to −0.03) on step-protocol tests only;
  - −0.42 (−0.63 to −0.19) with TCD-like stage counts.
- **Agreement with the breath features.** `speed_at_cutoff_stage` correlates 0.96 with Exp
  010's `speed_at_cutoff`. `hr_slope_stage` correlates 0.70 with `hr_slope`; the slope is the
  noisier feature.
- **What the simulation cannot show.**
  - Málaga's pseudo-stages last about 40-60 s; TCD's last 3 minutes.
  - Resting HR in TCD is a true rest after a warm-up.
  These differences (§7) are tested only by opening TCD.
- The 2 km/h variant was added **after** seeing the 1 km/h result, as an extra check on stage
  count. It does not change the frozen TCD model, which uses 1 km/h as pre-specified.

## 9. Opening procedure (after approval)

1. Write the evaluation code and tests, then commit them:
   - a sealed-set gate;
   - no fitting at evaluation time;
   - the frozen-model hash check;
   - the label unit rule;
   - the TCD feature table written before labels are read.
2. Fit the frozen models on development data and write `configs/exp013_frozen_models.json`
   (§2). Commit it.
3. `--open malaga`: run once. It writes the results and a committed sentinel file, and
   refuses to run again.
4. `--open tcd`: run once, in the same way. The Málaga result cannot change the TCD model,
   which is already frozen.
5. Report both results, positive or negative, with the domain-shift tables, in one summary,
   and update the site.

## 10. Not part of this evaluation

- Exp 011's 2-minute curve result (5.36 against 5.64) and Exp 012's FitRec residual features
  (5.32 without Exp 010's features) are exploratory. They are not tested here.
- No other model, cutoff or feature set is evaluated on the sealed data.

## 11. Points reviewed (resolved in §12)

1. **TCD label source:** the summary `vo2max` column, with the unit rule in §4.1.
2. **`hr_start` in TCD:** resting HR, a true rest after a warm-up, against Málaga's
   start-of-test HR. The alternative is to drop `hr_start` from the TCD model. Recommendation:
   keep it, and report the shift (§7).
3. **Training set for the TCD models:** the 572 stage-eligible development tests, rather than
   all 631.
4. **No multiplicity correction** across the two primary tests (§6).

## 12. Adjustments at approval (2026-11-10)

### 12.1 What TCD's `vo2max` label is

**Sources.** Checked from the dataset's documentation (Zenodo 10841412, §2.1-2.2) and from the
archive's structure. Only file names and column headers were read, with one exception (§13).

**Measurement.**
- VO2 is measured breath by breath (Cosmed).
- The documented peak is "the peak data recorded over any 10 consecutive breaths" during "the
  last minute of the final exercise increment".
- The treadmill is at 0% grade, and the test runs to volitional exhaustion.
- **No plateau or other maximality criterion is applied**, so despite the column name it is a
  **VO2 peak**, in the same sense as Málaga's label.

**Units.**
- The documentation reports VO2 peak "in L.min-1 (absolute) and in mL.kg-1.min-1
  (relative)" but does not say which the summary column holds. The header has no units.
- Each test file's Sheet3 also has a `VO2max` row.
- The pre-registered unit rule (§4.1) decides at opening, and stops if the median fits
  neither unit.
- Sheet3's value is read only to report agreement with the summary column.

**Comparison with Málaga's label.**

| | Málaga (Exp 009) | TCD |
| --- | --- | --- |
| Window | Highest 10-breath rolling mean anywhere in the exercise phase | Highest 10 consecutive breaths in the final minute of the last stage |
| Analyser | CPX MedGraphics | Cosmed |
| Maximality criteria | Recorded, not applied (55% of development tests meet both) | Not applied |
| Body mass for relative values | Málaga's recorded mass | TCD's recorded mass |

**Expected effects.**
- TCD's window is narrower, but the peak normally falls in the final minute anyway, so values
  should be equal or slightly lower.
- Analyser differences of a few percent between labs are common.
- Both effects shift the labels systematically. That is why mean bias and calibration slope
  are reported (§4.3) and nothing is recalibrated.

### 12.2 `hr_start` dropped from the external model

**Why.** TCD's resting HR is the mean of the final minute of a 3-minute rest that follows a
15-minute warm-up and 10 minutes of recovery. Málaga's `hr_start` is the median of the first
10 HR values at the start of the test, during a 5 km/h walk. Mixing two different measurements
under one coefficient would be an untestable assumption.

**Frozen external model.** `ridge_DS_stage_ext` uses D + `hr_slope_stage` +
`speed_at_cutoff_stage` + `protocol_ramp` (0 for TCD). It is fitted, as is `ridge_D_stage`, on
the 572 stage-eligible development tests. The Málaga internal model (`ridge_DS`) keeps
`hr_start`, because there the measurement is the same.

**Cost on development data** (5-fold participant-grouped CV, same 572 tests;
`tables/stage_check_external_no_hr_start.csv`; run after this decision was made and before
freezing):

| Relative VO2 peak | MAE |
| --- | --- |
| `ridge_D` | 5.54 (5.17-5.92) |
| `ridge_DS_stage` (with `hr_start`) | 4.99 (4.66-5.32) |
| `ridge_DS_stage_ext` (without) | **5.03** (4.70-5.35) |

- Dropping `hr_start` costs +0.034 (−0.015 to +0.087). The external model still beats
  demographics by 0.52 (0.30 to 0.74).
- **Tradeoffs:**
  - a little information is lost;
  - the two primary tests use slightly different models, so their effect sizes are not
    directly comparable. They answer different questions anyway (§6, §12.4).
  - In exchange, the external comparison no longer depends on treating resting HR as
    start-of-test HR.

### 12.3 TCD models trained on the 572 stage-eligible development tests

Confirmed as proposed.

### 12.4 Two primary comparisons, no multiplicity correction, separate conclusions

Each is reported with its own verdict and its own statement:

- **Málaga internal:** "on unseen people from the same lab, under the same feature definitions".
- **TCD:** "in a second lab, with stage-level features and a model fitted only in the first lab".

Neither verdict is pooled with the other or used to qualify it. The combined statement (§6)
only juxtaposes them.

### 12.5 Frozen models

`python -m fitrec.vo2.exp013 freeze` fitted 10 models (5 per target) on development data only.

| Model | Penalty (relative / absolute) | Trained on |
| --- | --- | --- |
| `ridge_DS` | 3.16 / 10 | 631 tests, 553 people |
| `ridge_D` | 3.16 / 10 | 631 tests, 553 people |
| `acsm_cal` | — | 631 tests, 553 people |
| `ridge_DS_stage_ext` | 10 / 10 | 572 tests, 501 people |
| `ridge_D_stage` | 10 / 31.6 | 572 tests, 501 people |

- **Parameters.** Coefficients, scalers, imputation medians and indicators are in
  `configs/exp013_frozen_models.json`. It holds no participant rows, and its SHA-256 is
  `15c6992147e12f3122a67016bc16681531032bf4bdfa494157c81ef994436d14`.
- **Exact export.** On the training data, the exported parameters reproduce the fitted
  pipelines exactly (asserted).
- **Missing values in the external model.** No stage-eligible development test lacks an
  external feature, so `ridge_DS_stage_ext` has no missing indicators. A TCD test with a
  missing stage feature gets the development median.

**Dry run.** Development fold 0 stood in for the sealed participants, with models fitted on
folds 1-4 (`summary_malaga_dryrun.md`).
- `ridge_DS` scored 5.04 and `ridge_D` 5.65, matching Exp 010's fold-0 values exactly.
- The label code reproduced Exp 009's labels exactly.
- The TCD path cannot be dry-run without reading TCD labels. It is covered by unit tests on
  synthetic archives.

## 13. Deviation (2026-11-10): one TCD label value seen before opening

While verifying the label (§12.1), I read the first row of Sheet3 in one eligible TCD running
file, expecting a header. It is a data row, `VO2max | 73.9`, so one test's label (1 of 240)
was seen.

- Nothing else was read from TCD's labels.
- No model, feature, rule or threshold depends on TCD data. Every fitted quantity comes from
  Málaga development participants, and the frozen file was written afterwards from
  development data only. The value cannot influence the evaluation.
- It does indicate that Sheet3 holds relative values (73.9 L/min is impossible). The unit rule
  still governs the summary column.
- It is disclosed here and in the final report.

## 13.2 Deviation (2026-11-10, during opening): non-numeric TCD labels

The first `open tcd` run stopped with an error, **before any prediction or metric was
computed**, and without writing the run-once marker. The summary `vo2max` column contains text,
so the unit rule could not take its median.

- **What the column holds.** Among the 240 eligible tests, a count only (no numeric label
  value was looked at) found:
  - 5 empty entries, which the pre-registered missing-label rule (§4.1) already excludes;
  - 1 censored entry, `>40.8`.
- **The change.** Non-numeric entries are converted to missing and fall under the same
  rule: excluded and counted, reported as `of_which_non_numeric`. This adds one exclusion
  beyond the five the rule already covered.
- **What did not change.** Models, frozen file and hash (`15c69921…`), features, metric and
  decision rule are all unchanged.
- **Timing.** The fix was decided and committed before TCD was run again. The Málaga result
  had already been committed (`259483e`).
- **Possible bias.** A censored value is a lower bound, so excluding it could bias the
  result. With 1 test of 234 the effect is negligible, but it is stated here.

## 13.3 Deviation (2026-11-10, during opening): a code error in the TCD prediction step

The second `open tcd` run also stopped **before any prediction or metric was computed**, and
without writing the run-once marker.

- **The error.** The shared prediction helper always added the ACSM input, which needs a
  Málaga-only column. No ACSM model is evaluated on TCD.
- **The fix.** The helper now skips that column when it is absent.
- **The new test.** The test that was missing now runs the whole TCD path after the labels
  are read, using the real frozen models on synthetic data, including a missing stage
  feature.
- **What did not change.** Models, hash, features, metric and decision rule are unchanged.
- **The run was not observed.** At no point was a TCD prediction, error or verdict seen
  before the fixed run.

## 13.4 Deviation (2026-11-10): the first completed TCD run is invalid (height units)

**What happened.** The third `open tcd` run completed and wrote the run-once marker, but its
results are invalid:

- **The cause.** TCD records height in **metres** (median 1.76); Málaga records it in
  **centimetres** (median 176). The evaluation code used TCD's heights unconverted, so every
  TCD participant sat about 23 standard deviations below the training mean on a demographic
  input.
- **The symptom.** Predictions were meaningless. The demographics-only model had a mean error
  of −60.6 mL/kg/min, and the external model −40.4.
- **The verdict.** The recorded verdict ("supported", −20.1) is an artefact of the error.

**How it was missed.** The pre-registered domain-shift table of TCD inputs
(`tables/tcd_inputs_before_labels.csv`) was written before the labels were read, as planned,
and it shows the metre heights. But neither the protocol nor the code checked input units
against the development data before predicting. That check should have been part of the
protocol.

**What was seen.** The invalid run's aggregate outputs (`summary_tcd.md` and its tables, kept
unchanged and marked invalid). Because the height error dominates every prediction, they
reveal almost nothing about how the frozen models perform on correctly scaled inputs, but they
were seen.

**Status.** No rerun has been made. Running a corrected evaluation (converting TCD height to
cm, with an input-unit check for every feature against the development ranges) needs the
investigator's explicit go-ahead. If it is run, it will be reported as a **corrected re-run
after an invalid first opening**, not as a clean one-time evaluation.

The Málaga internal evaluation (§3) was opened once, is valid, and is unaffected.

## 13.5 Deviation (2026-11-10): one corrected TCD re-run, approved by the investigator

The investigator approved a single corrected re-run after reviewing deviation 13.4. Changes,
committed before it ran:

1. **Height conversion.** TCD height is converted to centimetres (× 100 when its median is
   below 3).
2. **Units check, before any label is read.** Every continuous model input's TCD median must
   lie within a factor of 3 of the development training median, and binary inputs must be
   0/1. If not, the run stops. The check table is saved with the results. This check should
   have been in the original protocol.
3. **A separate one-time gate.** The run needs `--corrected-rerun`. It runs only after the
   Málaga run and the invalid first TCD run, writes `opened_tcd_corrected.json`, and refuses to
   run again.

Models, the frozen file and its hash, features, metric and decision rule are unchanged. The
result is reported as a **corrected re-run after an invalid first opening**. The invalid run's
outputs stay in the repository, marked invalid.
