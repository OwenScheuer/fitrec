# Phase 2 proposal: estimating measured aerobic capacity from wearable-type signals

Status: **Phase 2's first study complete; Exp 009-013 done** (2026-11-10), plus the exploratory
Exp 014 (`reports/experiments/exp014/summary.md`). The final sealed evaluation is in
`reports/experiments/exp013/summary.md`. Data rules, labels and splits are frozen
(`reports/experiments/exp009/summary.md`); the approach A baselines are in
`reports/experiments/exp010/summary.md`. Both sealed sets were opened in
Exp 013 (TCD twice: an invalid run, then one corrected re-run) and are now spent. Every claim
below is labelled as one of:
- **Established**: shown in Phase 1 or documented by a dataset or paper.
- **Hypothesis**: to be tested.
- **Unknown**: needs data or expert input.

## 1. Central research question

Using only signals an ordinary wearable records during **submaximal** running (heart rate,
speed, time) plus age, sex and body mass:
1. How accurately can **laboratory-measured** VO2 peak be estimated for people the model has
   never seen?
2. How much does this beat equations that use demographics or standard physiology alone?
3. Does the result hold in an independent laboratory?

Long-term goal, which Phase 2 does not claim to reach: the same estimate from a few everyday
outdoor workouts.

## 2. Scientific motivation

- VO2 max is a strong marker of cardiorespiratory fitness. Measuring it requires a maximal test
  with gas analysis, which is expensive and exhausting.
- Watches report VO2 max estimates, but their algorithms are closed, and external validation
  studies are small.
- An open, leakage-controlled benchmark that asks how much of measured VO2 max is recoverable
  from wearable-type submaximal signals, and how quickly that information accumulates, is
  useful on its own. It is also the right first step before any field claims.

## 3. Evidence from Phase 1

| Status | Statement |
| --- | --- |
| Established | A person's own earlier workouts reduce HR prediction error from about 14 to about 7 bpm on unseen athletes (Exp 008). |
| Established | Most of that gain arrives with the first earlier workout (Exp 005, Exp 008). |
| Established | The informative content is person-specific: another person's history hurts (Exp 003). |
| Established | Speed-matched HR summaries (what HR this person had at this speed before) carry the information; architecture matters less (Exp 006). |
| Hypothesis | The person-specific HR-speed relationship Phase 1 learns to exploit is related to aerobic capacity. |
| Unknown | Whether any Phase 1 representation carries information about VO2 max beyond simple HR-at-speed features. |
| Unknown | How FitRec's outdoor GPS and HR data relate to lab treadmill data. |

Phase 1 is evidence that HR-speed summaries can be estimated **stably from few workouts**. It
is not evidence that they measure fitness (`docs/phase1_summary.md`).

## 4. Datasets

Full comparison: `docs/phase2/datasets.md`. In short:

- **Development**: Málaga treadmill tests (PhysioNet; 992 tests, 857 people). Breath-by-breath
  measured VO2, HR, speed, age, sex and mass; open under a research-use licence.
- **External validation**: TCD graded tests (Zenodo 10841412; 284 running tests). Measured VO2
  peak with stage-level HR and speed; CC BY 4.0. Stage values only, no breath-level files; 179
  people by (gender, date of birth) (Exp 009).
- **Unlabelled field data**: FitRec (Phase 1). No VO2; used only for approach C's prior.
- **Gap**: no open dataset pairs measured VO2 max with several everyday workouts from the same
  person.

## 5. Three approaches

### A. Baselines: physiology equations and simple ML

- **Hypothesis.** Submaximal HR-speed features estimate measured VO2 peak better than
  demographics alone.
- **Models, simplest first.**
  1. Training mean.
  2. Demographic regression (age, sex, mass, height).
  3. Classical submaximal extrapolation. Convert treadmill speed to VO2 with the ACSM running
     equation, fit HR against it over submaximal stages, and extrapolate to age-predicted
     maximum HR.
  4. Ridge regression and gradient-boosted trees on HR-at-fixed-speed, HR-speed slope and
     demographics.
- **Data.** Málaga for development; TCD for external validation.
- **Validation.**
  - Participant-level split. Development uses 5-fold CV; a sealed internal test set holds
    about 20% of participants; TCD is a sealed external set.
  - Each sealed set is opened once, under a pre-registered rule, as in Exp 008.
- **Leakage risks.**
  - The label and the inputs come from the same test.
  - Peak speed and test duration are near-proxies of the label.
  - Repeat tests by the same person must not cross splits.
- **Meaningful progress.** Model 4 beats both model 2 and model 3 on relative VO2 peak, with
  the paired 95% interval below zero on the internal test, and the ordering holds on TCD.

### B. Transfer from the Phase 1 network

- **Hypothesis.** Hidden activations of the frozen Exp 007/008 network add information about
  VO2 peak beyond the raw HR-speed features they are computed from.
- **Method.**
  - Present each Málaga test's early submaximal stages to the frozen network in Phase 1's
    format: earlier stages act as "history" for a later stage.
  - Extract the 64-unit hidden layer. Compare ridge regression on (raw features) against
    ridge on (raw features + embedding).
  - Control: the same network with random weights, to separate learned structure from a
    random projection.
- **Data.** Málaga only; the Phase 1 weights stay frozen and are not retrained.
- **Validation.** Same splits as A. The embedding comparison is pre-registered as one paired
  test.
- **Leakage risks.**
  - Low: the network never saw Málaga or VO2.
  - Main risk: tuning how stages are fed to the network on the test data. Fix the format
    before looking at outcomes.
- **Meaningful progress.** The embedding beats both the raw-feature model and the random-weight
  control, with intervals below zero. **Prior expectation: likely a null result.**
  - Treadmill data has no grade and a different speed range from FitRec.
  - The network was trained to predict HR, not capacity.
  - A clean null still answers the transfer question.

### C. New direction: a population prior from field data for few-observation estimates

- **Hypothesis.** A hierarchical model of the individual HR-speed curve (intercept, slope,
  response time) does two things:
  - With a prior learned from about 1,000 FitRec runners, it estimates those parameters from
    very little data (a few minutes of submaximal running) better than per-person fitting.
  - Mapped to VO2 peak, it gives calibrated uncertainty: wide when data are scarce, narrowing
    as data accumulate.
- **Method.**
  1. Fit the prior on FitRec (no labels).
  2. On Málaga, compute each person's parameter estimates from truncated data budgets (the
     first 3, 5 and 8 minutes of submaximal running, or HR below 70% and 80% of age-predicted
     maximum).
  3. Map them to VO2 peak with a simple regression.
  4. Compare with a flat prior (per-person least squares) at each budget.
- **Data.** FitRec (unlabelled) and Málaga; TCD for external checks where stage data allow.
- **Validation.**
  - Learning curve of VO2 error against data budget, the counterpart of Phase 1's curve.
  - Coverage of the 80% and 95% predictive intervals on held-out participants.
- **Leakage risks.**
  - None from FitRec to the labels.
  - Domain shift between outdoor and treadmill is the main threat. The prior could be wrong
    for the lab and make estimates worse; that is a testable outcome, not an assumption.
- **Meaningful progress.**
  - At small budgets, the FitRec prior lowers VO2 error versus the flat prior (paired interval
    below zero).
  - Interval coverage on held-out participants is within 5 points of nominal.
  - If the prior helps only at the smallest budgets, that is the expected and still useful
    shape.
- **Why it fits the goal.** "Very limited workout history" is exactly the low-budget regime.
  The method also extends naturally to combining several workouts: each one updates the same
  person's posterior. Field validation of that extension needs paired data (§9).
- **Novelty.** Hierarchical HR-speed models and submaximal extrapolation both exist in some
  form. Whether this combination with a field-learned prior is new must be established by a
  literature review with an expert. **No novelty is claimed here.**

## 6. Recommended strategy

**A as the backbone, C as the main hypothesis, B as one cheap pre-registered secondary test.**

- **A first.** Every other result is meaningless without honest baselines. It is small enough
  to build and pre-register within a few weeks, and it produces a leakage-controlled benchmark
  across two labs. Published work on the Málaga data used respiratory variables a wearable
  cannot measure (Rosoł et al. 2024) or features later flagged for leakage (Hong and Sun 2024).
  A clean, wearable-restricted, externally validated benchmark is a fair contribution, though
  a modest one.
- **C as the main scientific bet.** It connects Phase 1's main finding (information arrives in
  the first few workouts) to the end goal. It uses FitRec for what FitRec is actually good for
  (many people, no labels). It produces uncertainty, which matters more than point accuracy
  when data are scarce. Its success and failure conditions are both informative.
- **B kept small.** It answers the question we must not assume away, cheaply. It should not
  shape the project.
- **Why this suits remote mentorship.**
  - The data are small (under 15 MB in total) and open, so a mentor can rerun everything.
  - Each step is a pre-registered experiment with a one-page report.
  - The decisions that need expert judgement are few and specific (§10).

Proposed sequence; each step waits for review before the next:

| Exp | Content | Opens sealed data? |
| --- | --- | --- |
| 009 | Download Málaga and TCD; verify the unverified items; write and freeze filters, label rule and splits. No modelling. | No |
| 010 | Approach A on Málaga development folds | No |
| 011 | Approach C learning curve on development folds | No |
| 012 | Approach B, one pre-registered comparison | No |
| 013 | Pre-registered one-time evaluation on the Málaga internal test set and TCD | Yes, once |

## 6a. What Exp 009 established (2026-11-09)

- **Cohorts.**
  - Málaga: 801 eligible adult tests from 694 people.
    - Development: 631 tests, 553 people.
    - Sealed internal test: 170 tests, 141 people.
  - TCD: 240 tests from 158 people, sealed.
- **The label is mostly VO2 peak, not VO2 max.**
  - Only 63% of development tests reach RER ≥ 1.10 at the peak, 84% reach 95% of
    age-predicted HR maximum, and 55% reach both.
  - The term "VO2 max" should be avoided.
- **Input cutoff changed before freezing.** An 80% cutoff excluded a quarter of tests for
  having too little input, which would have selected on HR response. It was frozen at 85%
  instead (documented in the pre-registration).
- **TCD inputs are thin.**
  - The median eligible TCD test has 3 submaximal stages, one HR value each.
  - Features for external validation must be simple stage-level summaries, such as HR at
    fixed speeds or HR-speed slope.
  - Approach C's per-breath dynamics cannot be checked on TCD.
- **Extreme values kept.** Development labels range from 28 to 85 mL/kg/min, and peak RER
  from 0.80 to 1.74. Extremes are kept, as the frozen rule says; whether to trim them is a
  question for the reviewers.

## 6b. What Exp 010 established (2026-11-09, development folds only)

- **Primary hypothesis supported.** Submaximal HR-speed features (85% cutoff) added to
  demographics lower relative VO2 peak error from 5.64 to 5.09 mL/kg/min. The difference is
  −0.55, with a 95% participant-bootstrap interval of −0.77 to −0.34. R² rises from 0.27 to
  0.40.
- **Robust within Málaga.** The gain holds:
  - at the 80% and 75% cutoffs (−0.42 and −0.39);
  - on maximal tests only;
  - on the first test per person;
  - in each protocol;
  - for absolute VO2 peak.
- **Textbook ACSM extrapolation** does worse than the mean (8.9 mL/kg/min, biased +4.5).
  Recalibrated, it reaches 6.2.
- **Boosting is worse than ridge** on the same inputs (5.50).
- **Carried to Exp 013: `ridge_DS`.** Its stage-level feature counterparts for TCD must be
  defined in Exp 013's pre-registration.
- **Individual error is still large.** Limits of agreement are about ±13 mL/kg/min, with
  clear regression to the mean.

## 6c. What Exp 011 established (2026-11-09, development folds only)

- **Approach C's primary hypothesis was not supported.** At 2 minutes of running, a FitRec
  prior on the HR-speed curve equals per-person fitting: +0.002 mL/kg/min (−0.045 to
  +0.051). A lab-centred prior is no different.
  - Málaga ramps give well-determined curves even at 2 minutes, and the FitRec prior is wide
    and centred far from lab curves (slope 4 against 11 bpm per km/h).
- **Two minutes of running still adds information.** Curve features cut error from 5.64 to
  5.36 (−0.28, from −0.43 to −0.13), about half of Exp 010's full-window gain.
- **More running helps the observed-pace features, not the curve.** At the full window, Exp
  010's features beat the curve by 0.21.
- **Intervals are calibrated but wide** (80% intervals about 18 mL/kg/min across) and do not
  narrow with more data.
- **Implication.** A fair test of the field prior needs field-like inputs, which no open
  dataset with measured VO2 provides. Exp 013 is unchanged.

## 6d. What Exp 012 established (2026-11-09, development folds only)

- **Compatibility.** Phase 1's chosen network needs earlier workouts, which Málaga lacks, so
  it was not forced. The population network (Exp 003 Model A) transfers as an HR predictor:
  11.5 bpm on Málaga, against 11.9 for the same network trained in the lab.
- **Primary hypothesis not supported.** With Exp 010's features, FitRec-referenced residuals
  equal lab-referenced ones (−0.006, −0.032 to +0.021) and add nothing to `ridge_DS` (+0.003).
- **Without Exp 010's features**, FitRec residuals beat demographics by 0.32 and the lab
  reference by 0.056 (0.013 to 0.098). Their information is already in Exp 010's features.
- **Phase 1's personal machinery cannot be tested** without workout histories paired with
  measured VO2.

## 6e. What Exp 013 established (2026-11-10, the sealed evaluation)

- **Within laboratory** (Málaga, 141 unseen people): `ridge_DS` against demographics gave
  −0.37 mL/kg/min (−0.77 to +0.04), **not supported**. The direction matches development
  (−0.55), but 141 people were too few to confirm it.
- **External laboratory** (TCD, 157 people, corrected re-run after an invalid first opening):
  −5.22 (−5.65 to −4.77), **supported**.
  - Most of this gain is a level shift: TCD athletes average 63.7 against 47.7 mL/kg/min, and
    pace captures that while demographics cannot. Both models under-predict (−8.3 and −13.7).
  - Post hoc, after removing each model's offset, the stage model still predicts individuals
    better: −0.75 (−1.09 to −0.41).
- **Not ready for a new population without recalibration.**

## 6f. What Exp 014 explored (2026-11-10, development folds only, exploratory)

Motivated by Exp 013's under-prediction of TCD's fitter athletes; **not an independent
confirmation**. Three fixed approaches were compared against ridge on Málaga development data.
- **Overall:** the five development folds.
- **High fitness:** trained on the 80% least fit, tested on the fittest 20%.

- **No approach succeeded** (better for the fittest *and* overall MAE within +0.25).
  - **Calibration-aware objective:** fittest −1.77 (−2.04 to −1.51), overall +0.44 (+0.25 to
    +0.62). A tradeoff.
  - **Fitness weighting:** −0.46 and +0.84. A tradeoff.
  - **Degree-2 polynomial ridge:** +0.37 on the fittest and −0.02 overall. No help.
- **A smooth tradeoff curve.** Each 1 mL/kg/min less under-prediction of the fittest costs about
  0.2-0.4 of overall MAE.
- **The baseline is calibrated in the usual direction** (slope 0.98) but under-predicts people
  who really are fit (error slope −0.58). With R² about 0.4 a model cannot be calibrated both
  ways.
- **The limit is the information in the inputs, not the model.** For a new population,
  recalibration with a few local lab tests is the realistic route. That is untested.

## 7. Evaluation protocol

- **Label.** Relative VO2 peak (mL/kg/min) as the primary label; absolute (L/min) as
  secondary.
  - Rule to fix before modelling: highest rolling mean over a fixed window; maximality flags
    (VO2 plateau, respiratory exchange ratio, HR near predicted maximum) recorded but not used
    to drop tests; tests missing VO2 excluded.
  - Call it "VO2 peak" throughout unless maximality is established.
- **Inputs.** Only data before a submaximal cutoff defined **without VO2**: either HR below a
  fraction of age-predicted maximum, or the first N minutes after warm-up. Excluded inputs:
  - VO2, VCO2, VE, respiratory rate, lactate and body fat (not wearable);
  - peak speed, test duration and anything after the cutoff.
- **Splits.** By participant, stratified by sex and protocol type, fixed by seed and committed
  before the label distribution is examined beyond counts.
- **Metrics.** Participant-level MAE (primary); RMSE, R², calibration slope, and Bland-Altman
  bias with limits of agreement (the field's convention); interval coverage for C.
- **Comparisons.** Paired differences with participant-level bootstrap intervals.
  Pre-registered decision rules, including the "replicated / tie / reversed" wording from
  Exp 008.
- **Subgroups (descriptive only).** Sex, age band, protocol type, and fitness tertile, to check
  for regression to the mean.
- **External validation.** TCD stage-level inputs require building Málaga features at the same
  stage resolution. The feature definition must be fixed before TCD is opened.

## 8. Major threats to validity

1. **Label shares the test with the inputs.** Mitigated by the VO2-free submaximal cutoff and
   by excluding peak-derived variables. Residual risk: in athletes, submaximal HR at a given
   speed may track training status through mechanisms other than VO2 max.
2. **Relative VO2 divides by body mass**, which is also an input. Report absolute VO2 too, and
   the share of performance explained by mass alone.
3. **Population.**
   - Málaga is athletes, about 85% of tests from men, and includes minors; TCD is athletes.
   - Results may not transfer to the general population, women, or older adults. Consider
     restricting to adults (a question for the reviewers).
4. **Lab versus field.**
   - ECG-grade HR on a level treadmill is not optical wrist HR outdoors. Plan a sensitivity
     analysis that adds realistic optical-HR noise.
   - No Phase 2 result licenses claims about everyday workouts.
5. **Protocol heterogeneity.** Ramp versus step protocols change the HR lag at a given speed.
   Use protocol as a stratifier and report results per protocol.
6. **Small external set.** 240 eligible TCD tests from 158 people (Exp 009) gives wide
   intervals.
7. **Prior work.** R² of about 0.5 is the reported level with richer inputs (Rosoł et al.
   2024). Expectations should be modest, and a ceiling result is still a result.
8. **Researcher degrees of freedom.** Cutoff, window and features are fixed by pre-registration
   before each run, as in Phase 1.

## 9. What Phase 2 cannot answer

- Whether VO2 max can be estimated from a few **everyday outdoor** workouts. That requires the
  same people to have a lab test and free-living wearable data.
- Candidate routes, all via collaboration: Fenland/UK Biobank (on request; mostly predicted
  labels with a smaller measured cohort), authors of small lab-plus-watch studies, or a new
  data collection with ethics approval.

## 10. Questions for professors

1. Label: VO2 max or VO2 peak, which averaging window, and should non-maximal tests be kept
   (with a flag) or excluded?
2. Is a VO2-free submaximal cutoff based on HR below a fraction of age-predicted maximum
   defensible, or is a fixed time or stage cutoff better?
3. What error is practically meaningful? 3.5 mL/kg/min (one MET) is a common reference; is it
   the right bar here?
4. Should minors be excluded from the Málaga analysis?
5. Is simulated optical-HR noise a credible bridge to wearables, or does it invite more
   criticism than it answers?
6. Is approach C new? Which prior work on hierarchical HR-speed models should we read?
7. Is there access to paired lab VO2 and free-living wearable data (Fenland, departmental CPET
   archives, or a small new study)? What would ethics approval involve?
8. Which venue suits a wearable-restricted, externally validated benchmark: sports science
   (for example *MSSE*, *J Appl Physiol*) or digital health and ML?

## Sources

- Mongin D, García Romero J, Alvero Cruz JR. Treadmill Maximal Exercise Tests from the
  Exercise Physiology and Human Performance Lab of the University of Malaga (v1.0.1).
  PhysioNet, 2021. <https://physionet.org/content/treadmill-exercise-cardioresp/1.0.1/>
- Donne B, Fleming N, Campbell G, Ward T, Crampton D, Mahony N. Graded Incremental Test Data
  (Cycling, Running, Kayaking, Rowing) v2. Zenodo, 2024. <https://zenodo.org/records/10841412>
- Chabert C et al. Cardiorespiratory measurement from graded cycloergometer exercise testing.
  PhysioNet, 2022. <https://physionet.org/content/actes-cycloergometer-exercise/>
- Wearable device dataset from induced stress and structured exercise sessions. PhysioNet.
  <https://physionet.org/content/wearable-device-dataset/>
- Rosoł M et al. Prediction of peak oxygen consumption using cardiorespiratory parameters
  from warmup and submaximal stage of treadmill CPET. *PLOS ONE* 19(1): e0291706, 2024.
  <https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10781163/>
- Hong D, Sun S. Machine Learning Regressors to Estimate Continuous Oxygen Uptakes.
  *Applied Sciences* 14(17): 7888, 2024. <https://www.mdpi.com/2076-3417/14/17/7888>
- Spathis D et al. Longitudinal cardio-respiratory fitness prediction through wearables in
  free-living environments. *npj Digital Medicine*, 2022. <https://github.com/sdimi/cardiofitness>
- UDAMA (noisy Fenland labels as silver standard). <https://arxiv.org/pdf/2307.16651>
- Fenland cardiorespiratory fitness assessment (submaximal treadmill estimation).
  <https://medrxiv.org/content/10.1101/2022.03.01.22271683v1.full.pdf>
