# FitRec research: personalized heart-rate response from running workouts

> **About this copy.** This is the public version of a private working repository, published
> so the code, rules and results can be read and checked. No data is included: the datasets are
> licensed for research use only and must be obtained from their owners. Try the heart-rate model
> on your own Garmin runs at [owenscheuer.com/projects/fitrec/demo](https://owenscheuer.com/projects/fitrec/demo).
> Code © Owen Scheuer, all rights reserved (see `LICENSE`).

A research codebase studying how well an individual runner's heart-rate (HR) response to
running load can be predicted from consumer workout recordings, and what information about
the athlete makes that prediction better.

**Status: Phase 1 (HR prediction) closed 2026-11-09; Phase 2 (measured VO2 peak) in progress:
Exp 010-012 used development folds only. Exp 013, the one-time sealed evaluation, found a within-lab gain
not confirmed (−0.37, CI −0.77 to +0.04) and an external-lab gain supported but dominated by a
population level shift; see `reports/experiments/exp013/summary.md`. Exp 014 (exploratory,
development folds only) found no way to reduce under-prediction of the fittest without losing
overall accuracy; see `reports/experiments/exp014/summary.md`.
No VO2 max estimate has been built.** The
FitRec dataset contains no laboratory VO2 max measurements, so nothing here can validate a
fitness estimate. Experiments 001-007 are cross-validated on a training split; Exp 008
evaluated the final model once on a held-out test set of athletes. Nothing in this
repository is medical advice.

- Phase 1 summary for reviewers: `docs/phase1_summary.md`
- Phase 2 dataset survey and proposal: `docs/phase2/datasets.md`, `docs/phase2/proposal.md`


## Papers

- [Research brief](papers/Scheuer-heart-rate-research-brief.pdf) (2 pages)
- [Technical report](papers/Scheuer-heart-rate-technical-report.pdf) (10 pages)

Not peer-reviewed. Try the model on your own runs at [owenscheuer.com/projects/fitrec/demo](https://www.owenscheuer.com/projects/fitrec/demo).

## Research question

The long-term motivation is estimating aerobic fitness from ordinary endurance workouts
without lab testing. At a given speed and grade a fitter runner generally works at a lower
fraction of capacity, and HR tracks that relative effort, so the HR response to load is
the most plausible route to fitness information in this data. But HR also depends on heat,
fatigue, hydration, terrain, device and effort, so a change in HR at a given speed **does
not imply** a change in fitness.

The current, testable question is therefore narrower:

> How accurately can an athlete's HR during a run be predicted from speed, grade and
> elapsed time, and how much do the athlete's own earlier workouts improve that
> prediction?

Accurate HR-response modelling is a necessary building block for any later fitness
estimate, not evidence of one.

## Dataset

This project uses the Endomondo data released by the FitRec project:

- Jianmo Ni, Larry Muhlstein, Julian McAuley. *Modeling heart rate and activity data for
  personalized fitness recommendation.* WWW 2019.
- Dataset page: <https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/FitRec-Project.html>

| File | Contents |
| --- | --- |
| `endomondoHR.json.gz` | 253,020 workouts with sequences, 1,104 athletes |
| `endomondoMeta.json.gz` | 962,190 metadata records, 1,364 athletes |

**This repository does not contain or redistribute any FitRec data**, and claims no
ownership of it. The dataset page states the data is for academic use only and must not be
redistributed or used commercially. Download both files from the dataset page into
`data/raw/`. Everything under `data/` is excluded from Git, as are any figures of
individual workouts; only code, configuration, documentation and aggregate results are
tracked.

## Methodology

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

Full detail: [`docs/research_handoff.md`](docs/research_handoff.md). A plain-English
version: [`docs/research_summary_plain.md`](docs/research_summary_plain.md). Data quality:
[`reports/data_quality_report.md`](reports/data_quality_report.md); frozen filters and
splits: [`docs/filters.md`](docs/filters.md); assumptions:
[`docs/assumptions.md`](docs/assumptions.md); columns:
[`docs/data_dictionary.md`](docs/data_dictionary.md).

## Experiments

Experiments 001-007 are 5-fold cross-validation on the training split; Exp 008 is the one
held-out test evaluation.

| # | Question | Main finding | Report |
| --- | --- | --- | --- |
| 001 | How much does a personal offset improve on a population model? | An offset from the athlete's earlier comparable runs cuts error from 12.5 to 8.6 bpm (−3.8, 95% CI −4.3 to −3.3); 82% of athletes improve. | [summary](reports/experiments/exp001/summary.md) |
| 002 | Does weighting recent workouts more help? | Small but consistent: time decay improves on the static offset by 0.09 bpm (CI −0.13 to −0.06), about 1%. | [summary](reports/experiments/exp002/summary.md) |
| 003 | Can a neural network that reads workout history do better? | Yes: 0.77 bpm better than the best conventional offset model (CI −0.87 to −0.67). Without history the network is no better than a ridge, so the gain comes from the athlete's history. | [summary](reports/experiments/exp003/summary.md) |
| 004 | Do stronger conventional models close the gap? | Gradient-boosted trees with speed-matched history estimates beat the network by 0.11 bpm (CI −0.18 to −0.05); given only the network's own history summaries they are 0.15 bpm worse. | [summary](reports/experiments/exp004/summary.md) |
| 005 | Can a network learn a new athlete from 1-5 runs better than conventional models? | **Negative result.** The pre-registered target (0.3 bpm better on 1-3 prior runs) was not met; the few-shot network was 0.11 bpm worse (95% CI 0.00 to 0.21) than the trees. One prior run cuts error from about 12.6 to 7.6 bpm. | [summary](reports/experiments/exp005/summary.md) |
| 006 | Is the trees' advantage information or architecture? | **Information.** Pre-registered: given the trees' five per-sample matching inputs, the network improves by 0.17 bpm and beats the trees by 0.06 bpm (CI −0.10 to −0.02); a plain MLP on the trees' exact features beats them by 0.15 bpm. | [summary](reports/experiments/exp006/summary.md) |
| 007 | Which single model goes to the held-out test set? | Pre-registered choice on validation folds only, among 22 trees and network candidates: a plain MLP on the trees' features, 3-seed ensemble. Out of sample in CV it beats the trees by 0.17 bpm (CI −0.21 to −0.13); extra capacity or longer training changed little. | [summary](reports/experiments/exp007/summary.md) |
| 008 | Does the chosen model hold up on athletes no experiment had seen? | **Replicated**, pre-registered, one evaluation on 78 held-out athletes: 7.14 bpm against 7.44 for the trees, difference −0.30 (CI −0.63 to −0.09); the CV estimate was −0.17. Personal history still takes the error from 14 to about 7 bpm. | [summary](reports/experiments/exp008/summary.md) |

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
docs/phase2/            Phase 2 dataset survey and proposal
src/fitrec/vo2/         Phase 2 data rules (Exp 009), baselines (Exp 010), HR-speed curves (Exp 011), Phase 1 transfer (Exp 012),
                        sealed evaluation (Exp 013), calibration for the highly fit (Exp 014)
reports/                data-quality report and per-experiment aggregate results
scripts/                repository audit and raw-data checks
src/fitrec/             preprocessing pipeline
src/fitrec/hr/          HR-prediction experiments and models
tests/                  unit tests on synthetic fixtures
```

## Limitations

- No lab VO2 max or other fitness ground truth; HR prediction is not a fitness measure.
- Endomondo data from 2007-2016, one consumer app, unknown devices, user-entered sport
  labels, and mostly missing weather.
- Sequences are downsampled to 500 points, so long runs have coarse sampling.
- Altitude units are undocumented; metres are assumed.
- The test set has now been used once (Exp 008) and is spent: any further model choice needs new held-out data.
- 78 test athletes give wide intervals; the test result says "about 0.2-0.3 bpm better", not a precise figure.
- Athletes in the dataset are not a random sample of runners.

## Future work

- External validation of the frozen Exp 008 model on another HR dataset.
- Phase 2: estimate laboratory-measured VO2 peak from wearable-type signals using open
  lab datasets (Málaga treadmill tests, TCD graded tests); see `docs/phase2/proposal.md`.
  Predicted or watch-reported VO2 max values are not accepted as ground truth.

## Citation

If you use this code with the FitRec data, cite the dataset paper above.
