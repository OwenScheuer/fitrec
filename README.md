# FitRec research: personalized heart-rate prediction and lab-measured VO2 peak

> **About this copy.** This is the public version of a private working repository, published
> so the code, rules and results can be read and checked. No data is included: the datasets
> have their own terms and must be obtained from their owners. Try the heart-rate model
> on your own Garmin runs at [owenscheuer.com/projects/fitrec/demo](https://www.owenscheuer.com/projects/fitrec/demo).
> Commit hashes and `research-paper/` or `research-report/` paths cited in the reports and papers
> refer to the private repository.
> Code © Owen Scheuer, all rights reserved (see `LICENSE`).

A research codebase with two separate questions. Phase 1: how well can a runner's heart rate
(HR) during a run be predicted, and how much do their own earlier workouts help? Phase 2: do HR
and speed at submaximal effort say anything about laboratory-measured VO2 peak beyond age, sex,
height and weight?

**Status: all fourteen experiments are complete (December 2026).**

- **Phase 1, HR prediction (Exp 001-008).** On 78 held-out athletes, error was 14.05 bpm with no
  personal history, 9.07 with a simple personal offset and 7.14 with the final model, which beat
  gradient-boosted trees by 0.30 bpm (95% CI 0.09 to 0.63).
- **Phase 2, measured VO2 peak (Exp 009-014).** Adding submaximal HR and speed to demographics
  cut error from 5.64 to 5.09 mL/kg/min in development. On sealed data from the same lab the
  gain was **not confirmed** (−0.37, CI −0.77 to +0.04). In a second lab it was supported
  (−5.22, CI −5.65 to −4.77), but mostly reflects a fitness difference between the two groups,
  and both models under-predicted badly there.

![Heart-rate error on 78 held-out athletes: 14.1 bpm with no personal history, 9.1 with a simple personal offset, 7.1 with the final model](reports/figures/hr_headline.png)

Nothing here is a validated fitness or VO2 max estimate, and nothing in this repository is
medical advice. The work is not peer reviewed.

- Phase 1 summary for reviewers: `docs/phase1_summary.md`
- Phase 2 sealed evaluation: `reports/experiments/exp013/summary.md`
- Phase 2 dataset survey and proposal: `docs/phase2/datasets.md`, `docs/phase2/proposal.md`

## Papers

- [Research brief](papers/Scheuer-heart-rate-research-brief.pdf) (2 pages)
- [Technical report](papers/Scheuer-heart-rate-technical-report.pdf) (10 pages)

## Research question

The long-term motivation is estimating aerobic fitness from ordinary endurance workouts
without lab testing. At a given speed and grade a fitter runner generally works at a lower
fraction of capacity, and HR tracks that relative effort, so the HR response to load is
the most plausible route to fitness information in this data. But HR also depends on heat,
fatigue, hydration, terrain, device and effort, so a change in HR at a given speed **does
not imply** a change in fitness.

Phase 1 therefore asked a narrower, testable question:

> How accurately can an athlete's HR during a run be predicted from speed, grade and
> elapsed time, and how much do the athlete's own earlier workouts improve that
> prediction?

Accurate HR prediction is not evidence of a fitness estimate. Phase 2 tested fitness
separately, on lab data with measured oxygen uptake:

> Do HR and speed from the submaximal part of a treadmill test add information about measured
> VO2 peak beyond age, sex, height and weight, and does that hold on sealed data?

## Datasets

**Phase 1** uses the Endomondo data released by the FitRec project:

- Jianmo Ni, Larry Muhlstein, Julian McAuley. *Modeling heart rate and activity data for
  personalized fitness recommendation.* WWW 2019.
- Dataset page: <https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/FitRec-Project.html>

| File | Contents |
| --- | --- |
| `endomondoHR.json.gz` | 253,020 workouts with sequences, 1,104 athletes |
| `endomondoMeta.json.gz` | 962,190 metadata records, 1,364 athletes |

The dataset page states the data is for academic use only and must not be redistributed or
used commercially. Download both files from the dataset page into `data/raw/`.

**Phase 2** uses two public sets of laboratory exercise tests:

| Dataset | Used for | Terms |
| --- | --- | --- |
| [University of Málaga treadmill tests](https://doi.org/10.13026/7ezk-j442) (PhysioNet, 1.0.1): 992 tests, 857 people | Development and sealed internal test | PhysioNet Contributor Review Health Data License and data use agreement |
| [Trinity College Dublin graded tests](https://doi.org/10.5281/zenodo.10841412) (TCD; Zenodo, version 2): 284 running tests, 179 people | Sealed external test | CC BY 4.0 |

**This repository does not contain or redistribute any of these datasets**, and claims no
ownership of them. Everything under `data/` is excluded from Git, as are any figures of
individual workouts; only code, configuration, documentation and aggregate results are
tracked.

## Methodology

Phase 1:

- **Preprocessing** (`src/fitrec/`). Raw files are streamed into lossless Parquet, joined
  to metadata, and checked against published counts. Quality filters are fixed a priori
  and frozen at version v2, with a test that fails if any threshold changes. Every
  excluded workout keeps a flag per failed rule. Raw files are hashed before and after
  every run.
- **No fixed sampling interval.** Sequences are capped at 500 samples, so the interval
  grows with workout length. All smoothing and features use actual timestamps.
- **Comparable runs.** Predictions target structurally similar runs (20-90 min, 6-20 km/h,
  low climbing, steady pace). Comparable does not mean equal effort.
- **Causal features only.** Personal history uses only workouts that ended before the
  target workout started.
- **Splits.** Accounts that appear to belong to the same person are linked into groups.
  The groups are split into a held-out test set (loaded once, by the pre-registered
  Exp 008) and five
  cross-validation folds. Hyperparameters are tuned on a separate validation fold.
- **Evaluation.** Time-weighted mean absolute error in bpm, averaged per athlete, with
  paired 95% bootstrap intervals that resample linked-account groups.
- **Controls.** Wrong-athlete and no-history ablations separate personal information from
  model capacity; route-familiarity and unusual-speed strata check where gains come from.

Phase 2 (rules frozen in Exp 009, before any modelling):

- **Label.** Measured VO2 peak: the highest mean of 10 consecutive breaths, per kg of body mass.
  It is not called VO2 max because only 55% of development tests meet both maximality criteria. Missing them does not show
  that a person fell short of their physiological maximum.
- **Inputs.** Only HR, speed and time up to the point where HR reaches 85% of its age-predicted
  maximum, plus age, sex, height and mass. Gas measurements are never inputs.
- **Splits.** By participant: 553 Málaga participants for development, 141 sealed. TCD (157
  evaluated) was sealed as the external test. Models were frozen before either was opened.

**Pre-registration.** Exp 007-013 had their protocol committed before their results. Exp 005-006
say they were written in advance, but were committed together with their results, so that can't
be verified from git. Exp 001-004 were exploratory, and Exp 014 was designed after seeing
Exp 013.

Full Phase 1 detail: [`docs/research_handoff.md`](docs/research_handoff.md). A plain-English
version: [`docs/research_summary_plain.md`](docs/research_summary_plain.md). Data quality:
[`reports/data_quality_report.md`](reports/data_quality_report.md); frozen filters and
splits: [`docs/filters.md`](docs/filters.md); assumptions:
[`docs/assumptions.md`](docs/assumptions.md); columns:
[`docs/data_dictionary.md`](docs/data_dictionary.md).

## Experiments

### Phase 1: heart rate during outdoor runs

Experiments 001-007 are 5-fold cross-validation on the training split; Exp 008 is the one
held-out test evaluation.

| # | Question | Main finding | Report |
| --- | --- | --- | --- |
| 001 | How much does a personal offset improve on a population model? | An offset from the athlete's earlier comparable runs cuts error from 12.5 to 8.6 bpm (−3.8, 95% CI −4.3 to −3.3); 82% of athletes improve. | [summary](reports/experiments/exp001/summary.md) |
| 002 | Does weighting recent workouts more help? | Small but consistent: time decay improves on the static offset by 0.09 bpm (CI −0.13 to −0.06), about 1%. | [summary](reports/experiments/exp002/summary.md) |
| 003 | Can a neural network that reads workout history do better? | Yes: 0.77 bpm better than the best conventional offset model (CI −0.87 to −0.67). Without history the network is no better than a ridge, so the gain comes from the athlete's history. | [summary](reports/experiments/exp003/summary.md) |
| 004 | Do stronger conventional models close the gap? | Gradient-boosted trees with speed-matched history estimates beat the network by 0.11 bpm (CI −0.18 to −0.05); given only the network's own history summaries they are 0.15 bpm worse. | [summary](reports/experiments/exp004/summary.md) |
| 005 | Can a network learn a new athlete from 1-5 runs better than conventional models? | **Negative result.** The target set for it (0.3 bpm better on 1-3 prior runs) was not met; the few-shot network was 0.11 bpm worse (95% CI 0.00 to 0.21) than the trees. One prior run cuts error from about 12.6 to 7.6 bpm. | [summary](reports/experiments/exp005/summary.md) |
| 006 | Is the trees' advantage information or architecture? | **Information.** Given the trees' five per-sample matching inputs, the network improves by 0.17 bpm and beats the trees by 0.06 bpm (CI −0.10 to −0.02); a plain MLP on the trees' exact features beats them by 0.15 bpm. | [summary](reports/experiments/exp006/summary.md) |
| 007 | Which single model goes to the held-out test set? | Pre-registered choice on validation folds only, among 22 trees and network candidates: a plain MLP on the trees' features, 3-seed ensemble. Out of sample in CV it beats the trees by 0.17 bpm (CI −0.21 to −0.13); extra capacity or longer training changed little. | [summary](reports/experiments/exp007/summary.md) |
| 008 | Does the chosen model hold up on athletes no experiment had seen? | **Replicated**, pre-registered, one evaluation on 78 held-out athletes: 7.14 bpm against 7.44 for the trees, difference −0.30 (CI −0.63 to −0.09); the CV estimate was −0.17. Personal history still takes the error from 14 to about 7 bpm. | [summary](reports/experiments/exp008/summary.md) |

### Phase 2: laboratory-measured VO2 peak

Errors are in mL/kg/min. Experiments 010-012 and 014 are 5-fold cross-validation on the 553
Málaga development participants; Exp 013 is the one-time sealed evaluation.

| # | Question | Main finding | Report |
| --- | --- | --- | --- |
| 009 | Which tests, labels and splits? | No model. Froze the cohorts, the VO2 peak label, the submaximal input window and the sealed sets. | [summary](reports/experiments/exp009/summary.md) |
| 010 | Do submaximal HR and speed add to demographics? | Yes, in development: error falls from 5.64 to 5.09 (−0.55, CI −0.77 to −0.34). Individual errors stay large. | [summary](reports/experiments/exp010/summary.md) |
| 011 | Does a prior learned from FitRec runs help when only 2 minutes of running are available? | **No**: +0.002 (CI −0.045 to +0.051). | [summary](reports/experiments/exp011/summary.md) |
| 012 | Does a Phase 1 network transfer? | **No**: −0.006 (CI −0.032 to +0.021). | [summary](reports/experiments/exp012/summary.md) |
| 013 | Does Exp 010's gain hold on sealed data? | **Mixed.** Same lab, 141 people: 5.26 against 5.62, −0.37 (CI −0.77 to +0.04), not supported. Second lab, 157 people: 8.93 against 14.15, −5.22 (CI −5.65 to −4.77), supported, but mostly a fitness difference between the groups. The second-lab result is a corrected re-run after a height-unit error made the first run invalid; both are kept. | [summary](reports/experiments/exp013/summary.md) |
| 014 | Can under-prediction of the fittest be fixed? (exploratory) | **No approach met the goal.** Recalibration cut error in the fittest 20% by 1.77 but raised overall error by 0.43. | [summary](reports/experiments/exp014/summary.md) |

None of these models is a new algorithm: they are standard methods (ridge regression,
shrinkage estimators, gradient-boosted trees, small attention-pooling networks) applied
with careful leakage control. "First recorded comparable run" in Exp 005 is not a new
user: almost every athlete had many earlier workouts without usable HR.

## Reproducing

Python 3.12, CPU only. Exact package versions are pinned in `requirements.txt`.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .
.venv/bin/pytest                                     # synthetic fixtures only, no real data

# with data/raw/endomondoHR.json.gz and data/raw/endomondoMeta.json.gz in place:
.venv/bin/python -m fitrec.cli run --workers 9       # preprocessing, ~4 min, ~5 GB RAM
.venv/bin/python -m fitrec.hr.experiment             # Exp 001, ~40 s
.venv/bin/python -m fitrec.hr.exp002                 # Exp 002, ~3 min
.venv/bin/python -m fitrec.hr.exp003 --config configs/exp003.json   # ~10 min
.venv/bin/python -m fitrec.hr.exp004 --config configs/exp004.json   # ~2.5 h
.venv/bin/python -m fitrec.hr.exp005 --config configs/exp005.json   # ~2.5 h
.venv/bin/python -m fitrec.hr.exp006 --config configs/exp006.json   # ~40 min, reuses Exp 003-005 models
.venv/bin/python -m fitrec.hr.exp007 --config configs/exp007.json   # ~5 h, reuses Exp 004-006 models
.venv/bin/python -m fitrec.hr.exp008 --dry-run                      # Exp 008's code on training data only
.venv/bin/python -m fitrec.hr.exp008 --open-test-set                # the one-time test evaluation (refuses to rerun)
# Phase 2: put PhysioNet treadmill-exercise-cardioresp 1.0.1 in data/raw/phase2/malaga/ and
# Zenodo 10841412 data_v2.zip in data/raw/phase2/tcd/ (hash-checked on load)
.venv/bin/python -m fitrec.vo2.exp009                                # Exp 009: cohorts, labels, splits (~15 s)
.venv/bin/python -m fitrec.vo2.exp010                                # Exp 010: approach A baselines (~1 min)
.venv/bin/python -m fitrec.vo2.exp011                                # Exp 011: FitRec prior, short budgets (~1 min)
.venv/bin/python -m fitrec.vo2.exp012                                # Exp 012: Phase 1 network transfer (~2.5 min)
.venv/bin/python -m fitrec.vo2.exp013 freeze                         # Exp 013: fit and freeze models (dev only); opening is one-time
.venv/bin/python -m fitrec.vo2.exp014                                # Exp 014: calibration for the highly fit, exploratory (~1 min)
```

Each experiment can rebuild its report from saved tables with `--render-only`. Neural
training is deterministic on the same machine, PyTorch version and thread count; a full
rerun of Exp 003 reproduced every weight and metric exactly. `scripts/verify_raw.sh`
checks the raw files against their recorded hashes, and `scripts/audit_repo.sh` checks
that no restricted file has ever been tracked.

## Repository layout

```
configs/                experiment configurations, including pre-registrations
data/                   git-ignored: raw/, interim/, processed/, experiments/, logs/
docs/                   research handoff, Phase 1 summary, filters, assumptions, data dictionary
docs/phase2/            Phase 2 dataset survey, proposal and pre-registrations
demo/                   local research dashboard; demo/web/ is the browser demo
papers/                 research brief and technical report (PDF)
reports/                data-quality report and per-experiment aggregate results
scripts/                repository audit and raw-data checks
src/fitrec/             preprocessing pipeline
src/fitrec/hr/          Phase 1: HR-prediction experiments and models (Exp 001-008)
src/fitrec/vo2/         Phase 2: data rules, baselines, transfer, sealed evaluation, calibration (Exp 009-014)
tests/                  unit tests on synthetic fixtures
```

## Limitations

- Phase 1 has no fitness ground truth; HR prediction is not a fitness measure.
- Endomondo data from 2007-2016, one consumer app, unknown devices, user-entered sport
  labels, and mostly missing weather.
- Sequences are downsampled to 500 points, so long runs have coarse sampling.
- Altitude units are undocumented; metres are assumed.
- All three sealed sets (Exp 008 and 013) are spent: any further model choice needs new held-out data.
- 78 test athletes give wide intervals; the test result says "about 0.2-0.3 bpm better", not a precise figure.
- Phase 2 predicts VO2 peak, not a verified maximum, from lab HR (12-lead ECG in Málaga, chest telemetry in Dublin) and treadmill speed. It
  says nothing about wrist HR or everyday runs.
- Phase 2 models are not accurate in a new population without recalibration, which was not tested.
- Málaga participants are mostly male athletes (12% of development tests are from women).
- One TCD label value was seen before the models were frozen, and the invalid first TCD run was
  seen before the corrected one.
- Participants in all three datasets are not a random sample of runners.

## Future work

- External validation of the frozen Exp 008 model on another HR dataset.
- A dataset pairing a lab test with weeks of wearable runs from the same people. I have not
  identified a suitable public one, so estimating fitness from everyday runs is still untested.
- Whether a few local lab tests can recalibrate the VO2 peak model for a new population.
- Sensitivity to wrist-sensor HR noise, and test-retest reliability of the VO2 peak label.

## AI-assisted development

AI tools, including Claude Code (Anthropic) and ChatGPT (OpenAI), gave substantial help with this
project. Claude Code wrote most of the code, tests, protocol drafts and experiment reports under
Owen Scheuer's direction. Owen set the research questions, reviewed and approved every Phase 2
protocol before it ran, checked the results and takes responsibility for the content. The
technical report has the full account.

## Citation

If you use this code with the FitRec data, cite the dataset paper above. For the
Phase 2 data, cite the PhysioNet and Zenodo records linked under Datasets.
