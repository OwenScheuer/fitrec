# FitRec research handoff

Status as of 2026-11-08. Branch `research-split-v2`. Commits: `fc3ad09` (data pipeline,
frozen filters v2, research split), `7ea7cc5` (Experiments 001 and 002), `37d0c48`
(Experiments 003 and 004, reviewed and reproduced: Exp 003 bit-identical on rerun),
`fa2fd3e` (Experiment 005, reviewed; a negative result, §9), `e1500c8` (Experiment 006:
information, not architecture, §10), `395b4ed` (Experiment 007, pre-registered in `bd7fe40`;
the model for the test set, §11), and Experiment 008 (pre-registered in `0fea89e`; the
one-time held-out test evaluation, §12). A plain-English version of
this document is in [`research_summary_plain.md`](research_summary_plain.md).

Phase 1 closed on 2026-11-09 (`f23137d`); reviewer summary and frozen-artifact hashes in
[`phase1_summary.md`](phase1_summary.md). Phase 2 (measured VO2 peak, Exp 009-014) has since
been completed; see [`phase2/proposal.md`](phase2/proposal.md) and
[Exp 013](../reports/experiments/exp013/summary.md). This document covers Phase 1 only.

Throughout, **established** means measured in cross-validation on the training split, with
uncertainty intervals; **hypothesis** means a proposed explanation that has not been tested;
**speculation** is labelled as such. Only Exp 008 (§12) has been evaluated on the held-out
test set, once; everything else is training-split CV. Nothing here measures aerobic fitness.

---

## 1. Goal and why we started with heart rate

**Long-term goal.** Estimate aerobic capacity, eventually absolute VO2 max, from ordinary
endurance workouts recorded by consumer devices, without laboratory testing.

**Why HR-response modelling first.** At a given running speed and grade, a fitter person
generally needs a smaller fraction of their capacity, and HR tracks that relative effort.
The relationship between external load (speed, grade, time) and HR is therefore the most
plausible route to fitness information in this dataset. But:

- The dataset has **no laboratory VO2 max, body mass, age, or maximum HR**, so no fitness
  estimate can be validated with it.
- HR at a given speed also depends on heat, humidity, wind, surface, fatigue, illness,
  hydration, caffeine, medication, sensor type and fit, and effort choice. A change in HR
  versus speed **does not imply** a change in VO2 max.

So the current stage asks a narrower, testable question: **how well can an individual's
HR response to running load be predicted, and what information about the athlete makes
that prediction better?** A model that predicts an athlete's HR response well is a
*necessary* building block for a fitness estimate, not evidence of one.

## 2. Dataset

FitRec / Endomondo (Ni, Muhlstein, McAuley, WWW 2019). Academic use only; no
redistribution. Raw files in `data/raw/` (moved from the repository root on 2026-11-08;
bytes unchanged), ignored by Git:

| File | Contents | SHA-256 (verified unchanged) |
| --- | --- | --- |
| `endomondoHR.json.gz` | 253,020 workouts with sequences, 1,104 athletes | `31a49f8e...46681b9` |
| `endomondoMeta.json.gz` | 962,190 metadata records, 1,364 athletes | `fb6956c5...c475b6f` |

Characteristics established in the data-quality report (`reports/data_quality_report.md`):

- Sequences are **capped** at 500 samples (73.7% have exactly 500), so the sampling interval
  grows with workout length: about duration/500, median 6 s on comparable runs. **No fixed
  interval is ever assumed**; all smoothing uses actual timestamps.
- The device `speed` field exists for only 19.6% of workouts; speed is derived from GPS.
  Where both exist they agree (ratio 1.01), so speed is km/h.
- The HR `timestamp` is not true UTC: it equals the metadata clock read as US Pacific local
  time. The metadata clock is used as the time axis.
- Weather is mostly missing (temperature absent in 82%); nothing is imputed.
- Altitude units are undocumented; metres are assumed. Grade would be 3.28 times too steep
  for a device recording feet; this can't be detected.
- Sport labels are user-entered; devices are not recorded.

Funnel: 253,020 HR workouts → 117,902 labelled `run` → **100,371 usable runs** (843 athletes)
→ **45,715 primary-tier comparable runs** (777) → **35,065 eligible prediction points**
(520 athletes).

## 3. Processing, quality filters, and decisions

Code: `src/fitrec/` (`ingest.py`, `parsing.py`, `join.py`, `sequences.py`, `quality.py`,
`coverage.py`, `recordings.py`, `splits.py`, `pipeline.py`, `report.py`), thresholds in
`config.py`. Full definitions and rationale: `docs/filters.md`; assumptions:
`docs/assumptions.md`; columns: `docs/data_dictionary.md`.

- **Raw data is preserved.** Sequences are stored losslessly as Parquet; every excluded
  workout keeps a `qf_*` flag per failed rule (`exclusions.parquet`). The pipeline hashes
  the raw files before and after each run.
- **Filters are frozen at v2 (2026-11-07).** `tests/test_frozen.py` hashes the configuration;
  changing any threshold fails the test until the version is bumped and documented.
- **Comparable tiers** (loose, primary, strict) mean structurally similar runs within an
  athlete (duration 20-90 min, speed 6-20 km/h, metadata ascent ≤15 m/km, speed CV ≤0.30,
  pauses ≤10%, HR invalid ≤5% for primary). They do **not** mean equal effort.
- **Ascent provenance.** Metadata ascent and altitude-trace ascent are stored separately.
  The trace reads about 1.8 times higher; that ratio is not validated, so neither is
  rescaled. Main tiers require metadata ascent; sensitivity tiers use the others.
- **Causal eligibility.** A run is a prediction point if ≥10 earlier primary-tier runs
  *ended* in the previous 182.625 days, the latest within 60 days. Later workouts never
  change eligibility (tested). Six-month cohorts use whole histories and are descriptive only.
- **Data-dependent choices are disclosed.** Thresholds were set after inspecting the whole
  dataset, including what became the test set (no outcome was used). Five rule corrections
  after the first audit are listed in `docs/assumptions.md`.

## 4. Splits and leakage protection

- **Linked accounts.** Accounts sharing identical workout content, or with ≥5 workouts
  starting within 300 s and 250 m of each other, are linked transitively (32 multi-account
  groups, 87 accounts, largest 10).
- **Split.** Whole link groups go to a 15% **final test set** (154 groups, 78 eligible
  athletes, 5,149 eligible workouts) or to training, which is divided into **5 grouped CV
  folds** balanced on eligible athletes (88-89 per fold). Training: 442 eligible athletes,
  29,916 eligible targets, 39,018 comparable runs, 18.5 million samples.
- **Recording audit.** Every cross-account pair with a co-located start or identical
  content/HR/track is compared sample by sample. No identical or near-identical pair crosses
  the test boundary or a fold; the pipeline stops if one would.
- **The test set was loaded by exactly one run: Exp 008 (§12).** Every other experiment
  reads through `load_training_workouts` (`src/fitrec/hr/experiment.py`), which filters on
  `split == "train"` and raises `HeldOutTestAccess` if any test row or athlete appears.
  Exp 008's `load_with_test` is the only reader of the test split; it refuses to run unless
  its pre-registration is committed unchanged and no earlier test run exists.
- **Feature causality.** Target-workout inputs at sample i use samples 0..i of that workout
  and never its HR. History uses only the athlete's own comparable runs that **ended before
  the target started**. Athlete ID, link group, split, fold, and cohort labels are never
  inputs. Population models and all tuning use training-fold athletes only.
- **Known residual risks** (`docs/filters.md` §7-8): linkage needs overlap in time and place;
  unlinked people who ran together share route and weather across folds (9 test-crossing
  "together" pairs); duplicate removal uses the whole file; the population models are
  fitted on other athletes' workouts from any date, including after the target.

## 5. Common evaluation protocol (Experiments 001-005)

- **Task:** predict HR at every sample of an eligible target workout.
- **Metric:** time-weighted MAE in bpm within a workout (weights from actual intervals;
  invalid-HR samples excluded), averaged over an athlete's targets, then over athletes
  (**athlete-mean MAE**), so prolific athletes don't dominate.
- **Uncertainty:** 95% percentile intervals from 2,000 bootstrap resamples of link groups;
  model differences are paired on the same athletes.
- **Folds:** outer fold f is evaluated; models are fitted on the others. Tuning never uses
  fold f's targets (inner CV in Exp 002; validation fold v = (f+1) mod 5 in Exp 003-004).
- Same 29,916 targets (442 athletes) for every model in Exp 001-004. Exp 005 uses its own
  early-history cohort (7,982 targets, 580 athletes; §9), the same for every model within it.

## 6. Experiments 001-003

### Exp 001: baselines (commit `7ea7cc5`; `reports/experiments/exp001/summary.md`)

Population weighted ridge on 10 causal target-workout inputs (elapsed time and its
square; GPS speed smoothed over 30/120/600 s and squared; grade over 60/300 s;
two interactions), fitted on other athletes. Personalization adds the athlete's mean
residual over prior workouts, shrunk by an empirically estimated k ≈ 0.57 workouts.

| Model | Athlete-mean MAE (95% CI) |
| --- | --- |
| Constant (training mean HR) | 14.2 (13.7-14.6) |
| Population ridge | 12.5 (11.9-13.0) |
| Recent HR, last 5 priors | 11.1 (10.8-11.4) |
| **Population + shrunk offset (static)** | **8.64 (8.40-8.89)** |

**Established:** most error is a per-athlete HR level that pace, grade, and time do not
explain; one prior workout already gives 9.51, and gains flatten after about 10 priors.
The population model underpredicts late-run drift and the first minutes.

### Exp 002: temporal adaptation (commit `7ea7cc5`; `reports/experiments/exp002/summary.md`)

Static, recent-5, time-decayed, and trend offsets, tuned by nested CV, with a
temporal-shuffling control and confounding analysis.

- Time-decayed (τ = 60 d, chosen in every fold): 8.54, **−0.094 bpm (−0.131 to −0.059)**
  against static. Trend: −0.085. Recent-5 alone is worse (+0.058).
- Each method beats its shuffled control, so order matters.
- **The gain concentrates where the target resembles recent runs**: same start −0.168,
  different start −0.031 (CI includes 0); similar pace −0.162; pace differing ≥1.5 km/h
  +0.109 (worse). An offset from other-route priors is 0.52 bpm worse than from all priors.
- **Interpretation (hypothesis):** recency mostly captures repeated conditions (route, pace,
  device), with some slow drift; it is not evidence of changing fitness.

### Exp 003: neural HR response models (`reports/experiments/exp003/summary.md`)

PyTorch on CPU, deterministic (`torch.use_deterministic_algorithms`, fixed seeds, 5
threads). Networks train on three folds and early-stop on the fourth.

| Model | MAE (95% CI) |
| --- | --- |
| Population ridge | 12.45 |
| A: population MLP | 12.41 |
| C0: history network with history masked (capacity control) | 12.41 |
| Static offset | 8.64 |
| Time-decayed offset | 8.54 |
| B: MLP + static offset | 8.52 |
| D: route/pace-aware personal linear (ridge correction in speed, grade, elapsed; 60-day decay; same-start weight) | 7.87 (7.63-8.13) |
| **C: history-conditioned network** | **7.10 (6.89-7.34)** |
| C, history removed at test | 12.48 |
| C, another athlete's history | 16.80 |
| C, history HR replaced by predicted HR | 11.69 |

C reads up to 32 prior workouts as 17-number tokens (mean, early, late HR; HR and time
share in four speed bands; speed, grade, duration; age, start distance, same-start flag)
and pools them with attention plus a learned null token; it has no athlete-ID embedding.

**Established:** capacity without history adds nothing (MLP ≈ linear ≈ ridge); C beats D
by 0.77 bpm (0.67-0.87), for 81% of athletes, in every fold; seed SD 0.08 on one fold. The
gain needs the athlete's own measured HR (wrong-athlete and predicted-HR controls).
**Not established in Exp 003:** whether a neural network was necessary; Exp 004 tests that.

## 7. Experiment 004: is neural representation learning necessary? (`reports/experiments/exp004/summary.md`)

**Question.** Given about the same workout-history information as Exp 003's network, can
conventional models match it?

**Models** (all predict the population ridge's residual; all see the same priors, the 32
most recent comparable runs that ended before the target):

- **A: speed-band history.** Each prior workout becomes a profile of time share and mean
  residual in 23 speed cells of 0.5 km/h. Workouts are weighted by recency, smoothed across
  speed, and each cell is shrunk toward the athlete's time-decayed offset. Code: `matching.py`.
- **B: kernel history matching.** Same idea in 12 speed × 5 grade × 7 elapsed-time cells,
  with a same-start weight, which makes it binned Nadaraya-Watson regression. Six settings
  are tuned on the validation fold.
- **Gradient-boosted trees** (scikit-learn `HistGradientBoostingRegressor`, absolute-error
  loss; `boosting.py`). These train on the NN's three training folds with the NN's
  history-dropout augmentation, and the validation fold chooses leaves and tree count:
  - **GBM_ctx:** history without any HR (workload, routes, timing).
  - **GBM_tok:** summaries of the NN's own tokens, HR included. This is the
    information-matched comparison.
  - **GBM:** GBM_tok plus A's and B's estimates at the sample. These use per-sample
    residuals of prior workouts, so they carry more information than the tokens.
- **NN:** Exp 003's model C, loaded rather than retrained. Exp 004 reproduces every
  Exp 003 per-target number exactly (max difference 0.0 bpm).

**Results** (athlete-mean MAE, 95% CI; Δ = model minus NN, paired):

| Model | MAE (95% CI) | Δ vs NN (95% CI) | Athletes better than NN |
| --- | --- | --- | --- |
| Population ridge | 12.45 (11.95-12.98) | +5.35 | 2% |
| Static offset | 8.64 (8.37-8.90) | +1.54 (1.42-1.65) | 7% |
| Time-decayed offset | 8.54 (8.28-8.80) | +1.44 (1.32-1.56) | 8% |
| D (Exp 003) | 7.87 (7.61-8.13) | +0.77 (0.67-0.87) | 19% |
| A: speed-band | 7.60 (7.36-7.84) | +0.50 (0.42-0.57) | 19% |
| B: kernel matching | 7.40 (7.16-7.63) | +0.30 (0.21-0.38) | 28% |
| GBM_ctx (no history HR) | 11.54 (11.04-12.08) | +4.44 | 3% |
| GBM_tok (NN-matched information) | 7.25 (7.02-7.49) | **+0.15 (0.09-0.21)** | 40% |
| **GBM (tokens + A/B features)** | **6.99 (6.76-7.22)** | **−0.11 (−0.18 to −0.05)** | **64%** |
| NN (Exp 003 C) | 7.10 (6.88-7.34) | 0 | |

By the per-fold logged workout-mean MAE, GBM beat the NN in all 5 folds. GBM_tok and B
were worse than the NN in all 5.

**Other established findings:**

- **Condition matching beats speed-only matching.** B minus A is −0.20 (−0.24 to −0.16),
  and route weighting helps B by −0.09 (−0.12 to −0.05). The tuned route weight was 10 in
  4 of 5 folds and 3 in the other.
- **Personal HR history is the active ingredient.** Given another athlete's history, every
  model is worse than the population ridge: NN 16.79, GBM 16.20, A 15.49, B 15.63.
  GBM_ctx (no HR history) beats the ridge by only 0.91.
- **GBM leans on the matching features.** Taking only the A/B features from another
  athlete raises GBM to 13.26. Swapping the token HR summaries raises it to 7.56, and the
  workload context to 8.22. A swap shows how far the model trusts a feature group when it
  contradicts the rest, which is not the same as importance.
- **Priors beyond the 32 most recent add nothing:** D_32 − D = −0.002, A_all − A = +0.002,
  B_all − B = +0.001 bpm.
- **History amount.** These bins come from truncating long histories, with the same cut
  for every model.

  | Most recent priors visible | NN | GBM − NN (95% CI) | GBM_tok − NN | B − NN |
  | --- | --- | --- | --- | --- |
  | 1 | 8.04 | +0.04 (−0.14 to 0.22) | +0.22 (0.01-0.43) | +0.77 (0.40-1.10) |
  | 2-5 | 7.28 | −0.09 (−0.26 to 0.08) | +0.32 (0.12-0.51) | +0.24 (−0.03 to 0.48) |
  | 6-10 | 7.10 | −0.12 (−0.35 to 0.11) | +0.12 (−0.05 to 0.30) | +0.17 (−0.20 to 0.51) |
  | all (10-32) | 7.11 | −0.17 (−0.40 to 0.06) | +0.04 (−0.13 to 0.21) | +0.16 (−0.20 to 0.48) |

- **Unfamiliar conditions.** The matching models degrade where their cells have no
  support; the NN and the trees mostly do not:

  | Condition | B − NN | GBM_tok − NN | GBM − NN |
  | --- | --- | --- | --- |
  | New route | +1.05 (0.84-1.28) | +0.14 (−0.00 to 0.28) | −0.11 (−0.26 to 0.02) |
  | Workout faster than usual | +0.97 (0.75-1.21) | +0.17 (0.06-0.29) | −0.17 (−0.30 to −0.04) |
  | Samples above the athlete's usual speed | +1.04 (0.74-1.33) | +0.16 (0.00-0.34) | −0.33 (−0.51 to −0.16) |
  | Samples below the athlete's usual speed | +0.17 (−0.11 to 0.45) | −0.20 (−0.38 to −0.04) | −0.48 (−0.67 to −0.30) |
  | Target speed ≥ 13 km/h | +1.50 (0.83-2.16) | −0.11 (−0.44 to 0.16) | −0.37 (−0.77 to −0.06) |

  Samples below the athlete's usual speed are hard for every model: the NN's MAE is 11.8
  there, against 6.4 above the usual speed. These are probably warm-ups, stops and
  walking, where HR lags behind pace.
- **Failure cases.** GBM and the NN disagree by more than 5 bpm on few targets: 248 where
  GBM is worse and 261 where the NN is worse, out of 29,916. Both groups have more new
  routes (21-24% against 13%) and unusual speeds (45-52% against 28%) than average. For
  targets with error above 25 bpm, the counts are GBM 301, NN 339, B 341.
- **Cost.** The NN predicts all 14.3 million samples in 6 s and trained in about
  2.5 minutes over 5 folds (147 s of epochs, Exp 003 logs). The three GBM variants took about 5.8 hours of training and
  tuning over 5 folds, and B's tuning about 39 minutes. Those times are inflated for folds
  2-4, which ran at background priority. At full speed (folds 0-1), training the trees still
  took roughly 25-40 times as long as training the NN. Size: the NN has 8,244 weights; GBM has about 17,000 leaves.

**Interpretation.**

- **Established.** With the same information, the NN keeps a small edge (0.15 bpm).
  A conventional model with richer handcrafted history information beats it by a small
  margin (0.11 bpm). So neural representation learning was **not necessary** to reach
  this accuracy, but the NN is not beaten on equal information.
- **Established.** The better model is mostly a matter of which history detail is
  exposed (GBM minus GBM_tok is −0.26 bpm), more than which model class reads it.
- **Hypotheses, not tested:**
  - The NN's same-information edge comes from reading tokens jointly, through attention,
    rather than as pre-averaged summaries. Test: trees on the unaggregated newest tokens,
    and an NN with mean pooling.
  - GBM's win is information, not architecture. Test: give the NN the A/B estimates as
    inputs.
  - The NN's one-prior advantage reflects a population prior learned from many athletes.
    Test: Exp 005.

**Disclosed decisions.**

- **Grid widening after the fold-0 debug run.** That run hit grid edges (κ = 0.25, B's
  bandwidths, 500/500 trees), so the grids were widened before the full run, after fold 0's
  outer results had been seen. This is recorded in the report and in `configs/exp004.json`.
- **Shrinkage still at the edge.** After widening, A's and B's chosen κ was still the
  smallest value (0.0625) in every fold. They may be slightly under-tuned, which would make
  them weaker baselines, not stronger. GBM_tok used 980 of 1,000 trees in one fold.
- **The NN was not retuned or retrained.** This favours the conventional models.
- **Background priority.** The run was moved to background priority partway through
  fold 2 to reduce heat and fan noise. That changes only the wall-clock times. Total
  runtime was 7.6 hours, against about 2.5 hours at full speed.

## 8. Lessons, unknowns, decisions, and outstanding questions

### What we have learned (established, training-split CV only)

- **Personalization dominates.** The athlete's own measured HR history takes MAE from
  12.5 to about 7 bpm. Pace, grade, elapsed time, model capacity and workload history
  without HR each add little:
  - MLP ≈ ridge;
  - GBM_ctx 11.5;
  - predicted-HR history 11.7.
  Wrong-athlete history is worse than no personalization at all.
- **Recency matters a little, and mainly through similar conditions.** A 60-day decay
  gains 0.09 bpm over a static offset. That gain sits on same-route, similar-pace targets
  (Exp 002), and priors beyond the 32 most recent add nothing (Exp 004).
- **Route and condition similarity matter.**
  - Same-start weighting helps (Exp 002, 003 D, 004 B).
  - Speed × grade × elapsed matching beats speed-only matching by 0.20 bpm.
  - Every model is worst on new routes and on unusually slow samples.
- **Representation learning is helpful but not necessary.**
  - The attention network beats every handcrafted model given the same information
    (+0.15 to +0.77 bpm), and it is the cheapest to train.
  - A tree model with richer matching features is slightly better still (−0.11 bpm).
  - The NN's relative advantage is largest with very little history (one prior workout).
  - All short-history results in Exp 003-004 come from truncated long histories.
- **What matters is the per-sample, speed-matched history estimate (Exp 006).** Given
  the trees' five matching inputs, the network beats the trees (−0.06 bpm), and a plain
  MLP on the trees' exact features beats them by 0.15 bpm. The trees' advantage in Exp
  004-005 was information, not architecture.
- **Tuning barely matters now (Exp 007).** Across 22 pre-registered candidates the
  validation scores of the best networks lie within 0.03 bpm of each other; seed
  ensembles help by about 0.02-0.05 bpm; the tree grid moves GBM by under 0.04 bpm. The
  chosen model is Exp 006's MLP_feat as a 3-seed ensemble.

### What remains unknown about VO2 max

- Whether any of these personal response descriptors relates to VO2 max at all. There is
  no laboratory VO2 max, body mass, age, sex, or maximum HR in the data, so it **cannot
  be tested here**.
- Whether a slower or faster HR response over months reflects fitness, or instead heat,
  fatigue, route, device or effort. Exp 002's recency gain is explained at least partly by
  repeated conditions.
- How to separate an athlete's HR *level* (partly maximum HR, which varies with age and
  genetics independently of fitness) from their HR *response to load*. Absolute VO2 max
  would also need body mass, which the data lacks.
- Whether results hold for genuinely new users. Exp 005's earliest recorded *comparable*
  runs mostly follow dozens of earlier runs in the metadata. Exp 008's test athletes include
  early-history targets, but under the same definition.

### Key decisions and why

| Decision | Reason |
| --- | --- |
| Predict HR, not fitness | No fitness labels; HR response is a testable prerequisite |
| Freeze filters at v2 before modelling | Stop outcome-driven filter changes; guarded by a hash test |
| Link-group splits with recording audit | Linked and duplicate accounts would leak an athlete's HR across folds |
| Athlete-mean MAE, link-group bootstrap, paired | Prolific athletes can't dominate; intervals respect the dependence |
| Test set loaded once, by the pre-registered Exp 008 | Keep one honest final evaluation |
| Tune on a separate validation fold | Outer folds stay untouched by tuning |
| Capacity, wrong-athlete and predicted-HR controls | Separate capacity, personalization, and route/pace context |
| Information-matched GBM in Exp 004 | Separate architecture from information |
| Grid widening disclosed (Exp 003 D, Exp 004) | Edge optima suggest under-tuned baselines; outer results had been seen |
| Separate evaluation eligibility e5-v1 for Exp 005 | v2's 10-prior rule excludes every few-shot target; v2 itself stays frozen |
| Pre-registered Exp 005 target; post-hoc runs labelled | Keep the confirmatory test separate from exploration |
| Exp 007 choice on validation scores only, simplicity margin 0.02 bpm | Keep the test-set model choice free of outer-fold and test results |

### Known weaknesses

- Filter thresholds were set with the whole dataset in view (no outcomes were used).
- The population models use other athletes' workouts from any date.
- People who ran together without linked accounts can share conditions across folds.
- The NN was tuned on one fold, with seed variability measured on one fold only.
- The Exp 004 matching shrinkage sits at the edge of its grid.
- Altitude units and device types are unknown, and weather is mostly missing.

### Outstanding questions for review

1. Settled by Exp 007: MLP_feat, hidden 64, short training, 3-seed ensemble
   (`MLP_feat_h64_short_ens`). It sat 0.0199 bpm from the best validation score against a
   0.02 margin, so the simplicity rule decided it; the alternatives within the margin
   score within 0.03 bpm of it on the outer folds.
2. Settled by Exp 008: the CV result replicated on the held-out test athletes (§12).
3. Is there an approved route to data with laboratory VO2 max or a validated proxy? None
   of the current work can move past HR prediction without one.

### Next recommended action

The HR-prediction line of work is complete through a one-time test evaluation (§12). The
test set is now spent: any further model choice needs new held-out data. Options:
- **Fitness ground truth.** Find an approved dataset with laboratory VO2 max, or a validated
  proxy, to test whether the personal response descriptors carry fitness information. This
  is the only route past HR prediction.
- **External validation.** Test the frozen Exp 008 model on another HR dataset (other
  devices, years, populations), pre-registered the same way.
- **Write-up.** The pipeline, the negative Exp 005 result and Exp 006-008 are a complete
  methods story as they stand.

## 9. Experiment 005: few-shot personalization from the earliest recorded runs (`fa2fd3e`; `reports/experiments/exp005/summary.md`)

**Question.** Can a neural network learn an unfamiliar athlete's HR response from 1-5
recorded runs better than strong conventional methods, and how does accuracy grow with
history?

**Why a new cohort was needed.** Every earlier target required at least 10 prior
comparable runs (frozen v2 eligibility), which excludes every genuine few-shot target. All
earlier "short history" results came from truncating long histories. Exp 005 adds a
separate, versioned **evaluation eligibility e5-v1** (`configs/exp005.json`). The frozen
v2 rule, the filters, the folds and the test split are unchanged.

**Cohort definition (e5-v1).**
- A target is a primary-tier comparable run of a training-split athlete.
- It needs k ≥ 1 prior comparable runs in the 182.6-day window, the newest within 60 days.
- If k ≤ 10, all of the athlete's earlier recorded comparable runs must be among the k.
  So these are their first k recorded comparable runs.
- If k > 10, up to 10 random targets are taken per athlete (seed 5).

| Bin (prior runs) | Targets | Athletes | Later long-term users | No other earlier run in metadata |
| --- | --- | --- | --- | --- |
| 1 | 515 | 515 | 76% | 2.7% (median 46 earlier runs) |
| 2-3 | 943 | 503 | 80% | 1.5% |
| 4-5 | 837 | 441 | 88% | 1.1% |
| 6-10 | 1,733 | 384 | 93% | 0.4% |
| >10 (sampled) | 3,954 | 429 | 100% | 0% |
| **1-3 (primary)** | **1,458** | **556** | 75% | 1.9% |

The exclusion funnel is in `tables/selection.csv`. For example, 4,202 runs had 1-10
visible priors but older comparable runs outside the window, so they were excluded as
not genuinely early.

**Important.** "First recorded comparable run" is not "new user". Nearly every athlete had
dozens of earlier runs in the metadata, without HR or outside the comparable tier, and
the HR dataset itself is a sample of their Endomondo use.

**Pre-registered target** (in the config before any Exp 005 result):
- FS must beat the strongest conventional model by at least 0.3 bpm on the 1-3 cohort.
- FS's score is its 3-seed mean per-target MAE.
- The strongest conventional model is the lowest-MAE one on the same targets, a choice
  that favours the baseline.
- The paired 95% link-group bootstrap interval must lie below 0.

**Models** (fold f evaluated; fitted on other folds; validation fold f+1):
- **Conventional.** Each one is new or comes from an earlier experiment:
  - population ridge;
  - static offset (Exp 001);
  - decayed offset (Exp 002);
  - D (Exp 003);
  - A and B (Exp 004 settings);
  - **B_fs** (new): B retuned on validation targets with 1-5 priors;
  - **GBM_tok and GBM**: Exp 004's trees, retrained, which reproduce Exp 004 per target
    with a difference of 0.0 in all 5 folds;
  - **GBM_fs** (new): trees trained with few-shot history augmentation (60% truncated to
    1-10 priors) and selected on 1-5-prior validation targets.
- **Neural:**
  - **NN**: Exp 003's network, loaded.
  - **NN_fs**: the same architecture with the few-shot augmentation, early-stopped on
    1-5-prior validation targets.
  - **FS**, a new compact architecture with about 6.8k weights. It combines a population
    MLP with a personal offset and slopes in speed, grade and elapsed time, read from
    attention-pooled history tokens. These are shrunk by n/(n+κ) with κ learned
    (empirical-Bayes shrinkage), so the correction is zero without history.
  - Seeds 51, 52 and 53 for NN_fs and FS.
- **Gating.** Before training the new networks, a stage-1 run of the existing models only
  confirmed the gating rule: Exp 003's NN was +0.14 bpm behind the best conventional model.
- **Post hoc** (decided after fold 0's overall means; not part of the test):
  NN_fs_long and FS_long, the same networks with early-stopping patience 10 instead of 4.

**Results** (athlete-mean MAE, bpm; Δ = model minus strongest conventional, paired 95% CI):

| Model | 1 prior | 2-3 | 4-5 | 6-10 | >10 | **1-3** | Δ on 1-3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Population ridge (no history) | 12.55 | 12.77 | 12.36 | 12.40 | 12.43 | 12.82 | +5.37 |
| Static offset | 9.27 | 8.90 | 8.42 | 8.44 | 8.62 | 9.11 | +1.66 |
| B retuned (B_fs) | 8.80 | 8.01 | 7.62 | 7.48 | 7.39 | 8.35 | +0.90 |
| GBM (Exp 004) | **7.59** | 7.35 | **7.04** | **7.00** | **6.95** | 7.47 | +0.01 (−0.06 to 0.09) |
| **GBM_fs** | 7.61 | **7.32** | 7.04 | 7.07 | 6.98 | **7.45** | strongest |
| NN (Exp 003) | 7.80 | 7.40 | 7.18 | 7.15 | 7.10 | 7.59 | +0.14 (0.03 to 0.23) |
| NN_fs | 7.80 | 7.44 | 7.18 | 7.22 | 7.18 | 7.62 | +0.17 (0.07 to 0.26) |
| **FS (primary)** | 7.79 | 7.35 | 7.13 | 7.19 | 7.14 | 7.56 | **+0.11 (0.00 to 0.21)** |
| FS, 3-seed ensemble | | | | | | | +0.07 (−0.04 to 0.17) |
| NN_fs_long (post hoc) | 7.66 | 7.32 | 7.10 | 7.14 | 7.10 | 7.50 | +0.05 (−0.05 to 0.15) |
| FS_long (post hoc) | 7.73 | 7.33 | 7.10 | 7.16 | 7.10 | 7.53 | +0.08 (−0.03 to 0.18) |

**Established (training-split CV):**

- **The pre-registered target is not met.** FS is 0.11 bpm *worse* than the best tree
  model on the 1-3 cohort, which was the trees in all 5 folds (fold differences +0.01 to
  +0.19). No neural variant beats the strongest conventional model with an interval
  excluding zero in any history bin, including the post-hoc longer training. The best
  neural point estimate is −0.01 bpm (2-3 runs), a statistical tie.
- **Learning curve.**
  - Error falls from 12.5-12.8 bpm with no history to 7.6 with one prior recorded run,
    for the best model.
  - It reaches about 7.0 by 4-5 runs and barely changes after that (6.95 above 10).
  - So most of the personal information comes from the first few comparable runs.
- **Personal HR history is what matters.** Given another athlete's history with the same
  number of priors, every model is worse than no personalization on the 1-3 cohort:
  - FS 17.3, GBM 16.0, static 14.1, against the ridge's 12.8.
  - Without history, FS is 13.5 and GBM 12.8.
- **The neural models lose most where the athlete's history doesn't cover the conditions.**
  - On samples below the usual speed range, FS is +0.43 (0.14 to 0.73) and NN +0.44.
  - Above that range, FS is +0.36 (0.08 to 0.66).
  - For athletes who never become long-term users, NN is +0.27 (0.06 to 0.51).
  - On new routes they tie (FS −0.01).
- **Truncated long histories are a reasonable but imperfect stand-in for genuine early
  history.** With one prior run, the NN errs 7.80 on genuine second runs against 8.03 on
  long histories cut to one. Those are different athletes and targets, so this compares
  levels, not a causal effect.
- **Cost.**
  - Trees: about 37-38 minutes each to train and tune over 5 folds (GBM_fs 35).
  - Networks: 6-12 minutes per three-seed model over 5 folds.
  - Prediction for all models: about 50 s.

**Interpretation.**
- *Established:* with these inputs and this data, neither Exp 003's network nor two
  few-shot-adapted networks learn a new athlete's HR response from 1-3 runs better than
  gradient-boosted trees with handcrafted matching features. The 0.3 bpm target is far
  outside every interval.
- *Hypothesis at the time:* the trees' advantage comes from the per-sample matching
  features (A/B), which give a direct speed-specific estimate of the athlete's residual.
  The networks only see workout-level token summaries. **Exp 006 (§10) tested this and
  confirmed it.**

**Not established about fitness.** Nothing in Exp 005 measures aerobic fitness. A model
that learns someone's HR response faster is still predicting HR, which also depends on heat,
fatigue, route, device and effort, and there are no VO2 max labels to validate against.

**Limitations.**
- One target per athlete per k makes the small bins noisy.
- The bins differ in who is in them, so compare models within a bin.
- There was one architecture and one training recipe per new network, with no architecture
  search.
- The post-hoc training change was decided after seeing fold-0 overall means.
- Training costs are approximate, because two jobs sometimes shared the machine.
- No test-set evaluation.

**Resources.** Every trained model is cached in `data/experiments/exp005/cache/`. That
covers the trees for each fold and the networks for each fold and seed, which are
git-ignored. A rerun with the same settings only evaluates, in about 8 minutes.

## 10. Experiment 006: is the trees' advantage information or architecture? (`reports/experiments/exp006/summary.md`)

**Question.** Exp 004's trees beat Exp 003's network by 0.11 bpm, and Exp 005's few-shot
networks never caught them. The trees see five per-sample inputs the network does not:
the time-decayed personal offset and Models A's and B's matching estimates and support at
the sample's cell. Is the gap that information, or the learner?

**Design** (pre-registered in `configs/exp006.json` before any result; frozen v2 targets
of Exp 004 primary, Exp 005's e5-v1 cohort secondary):
- **NN_fixed**: Exp 003's network retrained on the trees' training workouts with the
  trees' own fixed history-augmentation draw (Exp 004's random stream).
- **NN_res**: NN_fixed plus the five inputs, standardized on the training folds. The two
  differ only in those inputs.
- **MLP_feat**: a plain MLP on the trees' exact feature matrix, samples and weights, so
  it differs from GBM only in the learner.
- Three seeds each (61-63), early stopping on validation fold f+1.
- Trees loaded from Exp 005's cache and NN from Exp 003's weights; every reused model
  matched its source per target with a difference of 0.0 in all five folds.
- H1 (information helps the network): NN_res − NN_fixed interval below 0. H2 (the gap is
  information): H1 and NN_res − GBM interval includes or lies below 0.

**Results** (29,916 targets, 442 athletes; paired athlete-mean bpm, 95% link-group CI):

| Comparison | Difference [95% CI] | Athletes better |
| --- | --- | --- |
| H1: NN_res − NN_fixed | **−0.170 [−0.217, −0.125]** | 77% |
| H2: NN_res − GBM | **−0.062 [−0.104, −0.022]** | 62% |
| MLP_feat − GBM (same inputs and samples) | −0.150 [−0.190, −0.112] | 75% |
| NN_fixed − NN (training regime only) | −0.005 [−0.028, +0.018] | 50% |
| NN − GBM (Exp 004's gap, reproduced) | +0.113 [+0.049, +0.180] | 36% |
| MLP_feat 3-seed ensemble − GBM | −0.168 [−0.210, −0.130] | 77% |

Athlete-mean MAE: GBM 6.99, NN_res 6.92, MLP_feat 6.84 (ensemble 6.82), NN 7.10.

**Established (training-split CV):**
- **Both pre-registered hypotheses hold.** The five matching inputs improve the network by
  0.17 bpm, and with them it beats the trees by 0.06 bpm. H1, H2, MLP_feat − GBM and
  Exp 004's gap kept their direction in all five folds, and every seed's point estimate
  for NN_res and MLP_feat is below GBM (one NN_res seed's interval includes 0).
- **The trees' advantage was information, not architecture.** Retraining the network the
  trees' way without the inputs changes nothing (−0.005), and a plain MLP given the trees'
  exact inputs beats the trees by 0.15 bpm.
- **The gain is personal and speed-specific.** Swapping only the five inputs for another
  athlete's raises NN_res from 6.92 to 11.91 bpm. On samples below the athlete's usual speed
  range, where Exp 004-005 found the network weakest, NN goes from +0.62 behind the trees
  to NN_res −0.03 (tie) and MLP_feat −0.11 [−0.19, −0.04].
- **Early-history cohort (secondary, 1-3 prior runs):** NN_res ties the strongest
  conventional model (GBM_fs; −0.012 [−0.106, +0.073]); MLP_feat beats it by 0.16
  [0.08, 0.25]. This is not Exp 005's pre-registered test, and it still falls short of
  Exp 005's 0.3 bpm target.

**Interpretation.** Exp 004-005's "trees beat networks" was a statement about inputs: the
networks' workout-level token summaries do not carry the per-sample, speed-matched
estimate that matching provides, and the attention encoder did not learn an equivalent
from tokens. *Hypothesis, untested:* richer per-sample history inputs (finer cells,
uncertainty, route context) may help further; the MLP's edge over NN_res suggests the
handcrafted history summaries are at least as useful as the learned token encoding.

**Not established about fitness.** Nothing here measures aerobic fitness or VO2 max; this
is HR prediction only.

**Limitations.**
- One architecture per role and no architecture search; three seeds per network.
- NN_fixed and NN_res use one fixed augmentation draw, not Exp 003's per-epoch draw.
- The five inputs are themselves fitted models (tuned on validation folds), though causal.
- Fold 0's networks were trained in a debug run of the same code and loaded in the
  reported run, so the cost table omits their training time (about 10 minutes).
- No test-set evaluation.

**Cost.** About 39 minutes for the full run (networks 8-10 minutes each per three-seed
model over five folds, prediction about 10 minutes). Networks cached in
`data/experiments/exp006/cache/`.

## 11. Experiment 007: choosing the model for the test set (`reports/experiments/exp007/summary.md`)

**Question.** Which single model goes to the held-out test set? Chosen on validation
folds only, by a rule written down first.

**Design** (pre-registered in `configs/exp007.json`, committed in `bd7fe40` before the run;
frozen v2 targets):
- 22 candidates:
  - GBM on Exp 004's features: leaves {15, 31, 63} × min_samples_leaf {400, 100};
  - MLP_feat and NN_res (Exp 006): hidden width {64, 256} × training length
    {short, long} (patience and epoch cap doubled for long);
  - each network as a single seed (mean of seeds 61-63) and as a 3-seed ensemble.
- Inside each split, trees and epochs early-stop on validation fold f+1, as in Exp 004-006.
- **Rule:** lowest athlete-mean MAE on the v2 validation targets pooled over the five splits;
  among candidates within 0.02 bpm of it (the seed-to-seed spread in Exp 006), the
  simplest: single before ensemble; GBM, MLP_feat, NN_res; smaller capacity; more
  regularized or shorter training. Outer-fold scores are reported but not used.
- Hidden 64 / short is exactly Exp 006's recipe and seeds and was loaded from its cache;
  it matched Exp 006 per target with difference 0.0 in all folds.

**Result.**
- **Chosen: `MLP_feat_h64_short_ens`** (validation 6.801 bpm). The lowest was
  `NN_res_h256_long_ens` at 6.781; six candidates, all ensembles, were within the margin.
- The chosen model sits **0.0199 bpm** from the lowest, just inside the 0.02 margin. With a
  margin a hair smaller the rule picks `MLP_feat_h64_long_ens` (outer 6.813 against 6.818),
  essentially the same model.
- Outer folds (reported only): chosen 6.818 bpm against Exp 004's GBM 6.987, difference
  **−0.168 [−0.210, −0.130]**, below 0 in every fold (−0.15 to −0.20).
- The per-split procedure (choose on that split's validation fold only, score on its outer
  fold), which has no selection overlap: 6.821 against 6.987, −0.166 [−0.210, −0.124].
  It picked a different network ensemble in each split, all MLP_feat or NN_res.
- Early-history cohort (e5-v1), chosen − GBM: 1-3 prior runs −0.203 [−0.283, −0.124]; one
  prior run −0.146 [−0.277, −0.014].
- Outside the usual speed range: below −0.107 [−0.188, −0.033]; above −0.045
  [−0.137, +0.060] (tie).
- Early stopping of the chosen recipe: 7-11 epochs per split (median 8 of a cap of 30).

**Established (training-split CV):**
- Within this grid, extra capacity or longer training buys at most 0.02-0.03 bpm, and the
  best network recipes are indistinguishable at the precision of seed noise.
- Seed ensembles are the most reliable small gain (every ensemble beats its single-seed
  version by 0.02-0.05 bpm on validation).
- Re-tuning the trees does not close the gap: the best GBM setting is 0.17 bpm behind the
  best network ensemble on validation.

**Disclosed issues.**
- The grid's 31-leaf / min_samples_leaf 100 trees are Exp 004's setting but train on a
  float32-rounded target (Exp 004: float64). They match Exp 004 to about 1e-6 bpm in
  splits 0 and 3, but in splits 1 and 4 the rounding moved early stopping on a flat
  validation curve (600 trees against 480, and 460 against 700), giving per-target
  differences up to 2.8 bpm. Every comparison's reference is Exp 004's own saved trees, so
  the choice is unaffected.
- The fold-0 debug run (costs and stopping points only, no scores logged) trained fold 0's
  models, which the full run loaded from cache.
- The chosen model's outer-fold score has a small selection optimism, since every athlete's
  outer targets were validation targets in another split; the per-split procedure above
  avoids it and gives the same answer.

**Cost.** 249 minutes for the full run, plus 56 minutes for the fold-0 debug run whose
models it loaded. Over folds 1-4: trees about 80 minutes, networks about 2.4 hours,
prediction about 19 minutes. Caches in `data/experiments/exp007/cache/`.

## 12. Experiment 008: the held-out test set (`reports/experiments/exp008/summary.md`)

**Question.** Does Exp 007's choice beat the trees on athletes no experiment had seen?

**Design** (pre-registered in `configs/exp008.json`, committed in `0fea89e` before the test
split was loaded):
- The 78 eligible test athletes become evaluation fold 5. Training keeps the validated CV
  recipe with one more fold: networks and trees train on folds 0, 2, 3, 4 and early-stop on
  fold 1; the population ridge (population and static baselines) uses all five folds.
- Models: `MLP_feat_h64_short_ens` (seeds 61-63), GBM with Exp 004's exact recipe, the
  static offset, and the population ridge. Matching settings: per parameter, the most
  common of Exp 004's five tuned settings.
- **Primary rule:** chosen − GBM on the test athletes' v2 targets (paired athlete-mean,
  2,000 link-group resamples). Replicated if the interval lies below 0, tie if it includes
  0, reversed if it lies above 0.
- The run refuses to open the test set unless the pre-registration and code are committed
  unchanged, and refuses a second run. A dry run on training data (fold 0 standing in for
  the test athletes) reproduced Exp 007's fold 0 closely before the test set was opened
  (chosen 6.710 against 6.702, GBM 6.848 against 6.850; the small gap is the modal matching
  settings).
- *Change from the plan in §8 of the previous version:* that sketch fixed the epoch count
  at 8 and trained on all five folds. Before pre-registering, this was changed to keep the
  exact early-stopping recipe that CV validated (one more training fold). No test data had
  been read.

**Result** (5,149 targets, 78 athletes):

| Model | Athlete-mean MAE [95% CI] | minus GBM [95% CI] |
| --- | --- | --- |
| Population ridge | 14.05 [12.36, 15.75] | +6.62 [+5.27, +8.03] |
| Static personal offset | 9.07 [8.39, 9.73] | +1.64 [+1.15, +2.07] |
| GBM (Exp 004's recipe) | 7.44 [6.77, 8.20] | 0 |
| **Chosen (Exp 007)** | **7.14 [6.55, 7.77]** | **−0.299 [−0.626, −0.085]** |

- **Replicated.** The chosen model beats the trees with the interval below 0; 74% of test
  athletes are better with it. All three seeds alone also beat GBM (−0.26 to −0.31).
- The test difference (−0.30) is larger than the CV estimate (−0.168 [−0.210, −0.130]),
  but its interval is about eight times wider and overlaps the CV interval. The honest
  summary is "about 0.2-0.3 bpm better", not "0.3 bpm better".
- Removing the 34 targets co-recorded with a training workout: −0.300 [−0.627, −0.086].
- Early-history targets of test athletes (e5-v1 rule): 1-3 prior runs −0.47 [−0.98, −0.14];
  one prior run −0.53 [−0.99, −0.19].
- Outside the usual speed range: above −0.25 [−0.48, −0.05]; below +0.02 [−0.14, +0.17]
  (tie, unlike CV's −0.11).
- Test athletes are harder for every model (population ridge 14.05 against 12.45 in CV,
  chosen 7.14 against 6.82). *Hypothesis:* a different, harder sample of 78 people; the
  ranking of models and the size of the personal gain are unchanged.

**Established (held-out test, one evaluation):** personalization from the athlete's own
history (12.5-14 → about 7 bpm) and the chosen network's edge over the trees both hold on
unseen athletes. **Not established:** anything about fitness or VO2 max; anything about
other devices, years or populations.

**Cost.** 15 minutes (dry run 11 minutes). After `--render-only` the seed column was
formatted as integers and the figure labels were moved; no number changed.

## 13. Reproducing and continuing

Environment: Python 3.12, `.venv`, `requirements.txt` (numpy 2.5.4, pandas 3.1.0,
pyarrow 26.0.0, torch 2.15.0, scikit-learn 1.9.1, matplotlib 3.11.2, pytest 9.2.0),
MacBook Pro M3 Pro, 18 GB RAM.

```bash
.venv/bin/pip install -r requirements.txt && .venv/bin/pip install -e .
.venv/bin/pytest -q                                            # all tests
.venv/bin/python -m fitrec.cli run --workers 9                 # data pipeline, ~4 min
.venv/bin/python -m fitrec.hr.experiment                       # Exp 001, ~40 s
.venv/bin/python -m fitrec.hr.exp002                           # Exp 002, ~3 min
.venv/bin/python -m fitrec.hr.exp003 --config configs/exp003.json   # Exp 003, ~10 min
.venv/bin/python -m fitrec.hr.exp004 --config configs/exp004.json   # Exp 004, ~2.5 h (7.6 h at background priority)
.venv/bin/python -m fitrec.hr.exp004 --folds 0                 # debug: one fold, no report
.venv/bin/python -m fitrec.hr.exp003 --render-only             # rebuild a report from saved tables
.venv/bin/python -m fitrec.hr.exp004 --render-only
.venv/bin/python -m fitrec.hr.exp005 --stage1 --config configs/exp005.json  # Exp 005 existing models (gating check)
.venv/bin/python -m fitrec.hr.exp005 --config configs/exp005.json           # Exp 005, ~2.5 h cold, ~8 min with cached models
.venv/bin/python -m fitrec.hr.exp005 --render-only
.venv/bin/python -m fitrec.hr.exp006 --folds 0                 # debug: one fold, no report (~10 min)
.venv/bin/python -m fitrec.hr.exp006 --config configs/exp006.json           # Exp 006, ~40 min (trees and NN loaded from Exp 005 and 003)
.venv/bin/python -m fitrec.hr.exp006 --render-only
.venv/bin/python -m fitrec.hr.exp007 --folds 0                 # debug: one fold, costs and stopping points only (~1 h)
.venv/bin/python -m fitrec.hr.exp007 --config configs/exp007.json           # Exp 007, ~4 h cold
.venv/bin/python -m fitrec.hr.exp007 --render-only
.venv/bin/python -m fitrec.hr.exp008 --dry-run                 # Exp 008 code on training data only (~11 min)
.venv/bin/python -m fitrec.hr.exp008 --open-test-set           # the one-time test evaluation: already done, refuses to rerun
.venv/bin/python -m fitrec.hr.exp008 --render-only
```

| What | Where |
| --- | --- |
| Pipeline code and thresholds | `src/fitrec/*.py`, `src/fitrec/config.py` |
| HR experiment code | `src/fitrec/hr/` (`experiment.py` Exp 001; `exp002.py`, `temporal.py` Exp 002; `exp003.py`, `nets.py`, `history.py`, `conventional.py` Exp 003; `exp004.py`, `matching.py`, `boosting.py` Exp 004; `exp005.py` Exp 005; `exp006.py` Exp 006; `exp007.py` Exp 007; `exp008.py` Exp 008, the only test-split reader) |
| Configurations | `configs/exp003.json`, `configs/exp004.json` (both record their grid-widening decisions), `configs/exp005.json` (pre-registration and post-hoc note), `configs/exp006.json`, `configs/exp007.json`, `configs/exp008.json` (pre-registrations) |
| Tests | `tests/` (`test_frozen.py` guards the filters; `test_hr_*` cover causality, leakage, determinism) |
| Reports (aggregate, committable) | `reports/data_quality_report.md`, `reports/experiments/exp00N/{summary.md, tables/, figures/}` |
| Athlete-level outputs (never commit) | `data/` (git-ignored): `processed/`, `interim/`, `experiments/exp00N/{target_metrics.parquet, manifest.json, models_fold*.pt}`, `experiments/exp005/cache/`, `experiments/exp006/{target_metrics_v2,target_metrics_e5}.parquet`, `experiments/exp006/cache/`, `experiments/exp007/{target_metrics_val,target_metrics_v2,target_metrics_e5}.parquet`, `experiments/exp007/cache/`, `experiments/exp008/` and `experiments/exp008_dryrun/` |
| Raw data (never commit) | `data/raw/endomondoHR.json.gz`, `data/raw/endomondoMeta.json.gz` (the pipeline's default `--raw-dir`) |
| Run logs (never commit) | `data/logs/` |

Determinism: Exp 003 training is bit-reproducible on the same machine, PyTorch version,
and thread count. Exp 004 loads Exp 003's saved weights and checks every NN, D, static,
decayed, and ridge per-target result against Exp 003 (all differences 0.0 bpm). A full
rerun of Exp 003 on 2026-11-08 reproduced every per-target metric, weight, and table
exactly. Exp 004 fold 0 reran identically, and Exp 005 retrains Exp 004's trees and
matches them per target in all five folds. Exp 006 loads those trees and Exp 003's network
and reproduces their Exp 004 and Exp 005 per-target results exactly (difference 0.0). Exp 007
loads Exp 006's networks and reproduces them exactly; its own 31-leaf trees differ from
Exp 004's by float32 rounding (§11).
