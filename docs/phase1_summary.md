# Phase 1 summary: personalised heart-rate prediction from workout history

Status: **closed** (2026-11-09). Code: branch `research-split-v2`, final commit `f23137d`.
Data: the public FitRec/Endomondo dataset (Ni, Muhlstein and McAuley, WWW 2019), academic use
only and not redistributed. Full technical record: `docs/research_handoff.md`; plain-language
version: `docs/research_summary_plain.md`.

## Question

Given a runner's speed, grade and time into the run, how well can a model predict their heart
rate (HR), and how much do that runner's own earlier workouts help? The target is HR.
**Nothing in Phase 1 measures fitness or VO2 max.**

## Design

- Data: 253,020 workouts from 1,104 athletes; the cleaning filters (v2) were written and frozen
  before any modelling, guarded by a test that fails if a threshold changes.
- Split by athlete: a training set used for five-fold cross-validation (580 runners with
  evaluable targets) and a held-out test set that only Exp 008 could read, once.
- Prediction is causal: a target workout is predicted only from that athlete's earlier workouts.
- Metric: HR mean absolute error (MAE) averaged per athlete, then across athletes; paired
  comparisons with 95% intervals from a bootstrap that resamples linked groups of athletes.
- Experiments 007-008 were pre-registered (configuration and decision rule committed before the
  run). Experiments 005-006 say their targets were written in advance, but they were committed
  together with the results, so git can't verify it. Negative results are reported in full.

## Established findings

| Exp | Question | Result |
| --- | --- | --- |
| 001 | Does a personal offset from earlier runs help? | Error 12.5 → 8.6 bpm against a population model with no history. |
| 002 | Should recent runs count more? | Yes, but only by about 1%. |
| 003 | Can a network that reads workout history do better? | 7.1 bpm. Given another runner's history instead, it does worse than no history: the gain is personal. |
| 004 | Do gradient-boosted trees on hand-built speed-matched features compete? | Trees beat the network by 0.11 bpm. |
| 005 | Pre-registered: can a network beat the trees by ≥ 0.3 bpm with only 1-3 earlier runs? | **No**: 0.11 bpm worse. Target missed, reported as such. |
| 006 | Was the trees' edge information or architecture? | Information: a plain network on the trees' inputs beats them by 0.15 bpm. |
| 007 | Pre-registered selection of one model for the test set (22 candidates, 0.02 bpm simplicity margin) | Chose a 3-seed ensemble of a small MLP on the trees' features; CV estimate −0.17 [−0.21, −0.13] bpm vs trees. The choice sat 0.0199 bpm from the best, just inside the margin; disclosed. |
| 008 | Pre-registered one-time test (78 unseen athletes, 5,149 targets) | MAE: population 14.05, personal offset 9.07, trees 7.44, chosen 7.14. Chosen − trees **−0.30 [−0.63, −0.09] bpm**: replicated. |

Supporting observations (descriptive, not separately pre-registered):

- Most of the benefit of personal history arrives with the first earlier run.
- With 1-3 earlier runs on the test set the chosen model is 0.47 bpm better than the trees.
- At speeds below a runner's usual range, the advantage seen in CV became a tie on the test set.
- Test athletes were harder for every model (about 0.3-1.6 bpm higher error than in CV), but
  the ranking did not change.

The honest size of the main result is "about 0.2-0.3 bpm better than the trees". The
practically large effect in Phase 1 is personal history itself (about 14 → 7 bpm), not the
choice between the two best models.

## Why accurate HR prediction is not VO2 max estimation

1. **Different target.** Phase 1 predicts HR given speed. VO2 max is the maximal rate of oxygen
   uptake, measured with gas analysis during a maximal test. FitRec contains no oxygen
   measurement, so no Phase 1 model was ever compared with VO2 max.
2. **HR at a given speed depends on more than fitness**: heat, hydration, fatigue, terrain,
   running economy, sensor error, and the individual's maximal and resting HR. Two runners with
   the same VO2 max can have very different HR-speed curves.
3. **A model can predict HR well by memorising a person's offset** without representing
   anything physiological. Exp 003's cross-history test shows the information is
   person-specific; it does not show the information is aerobic capacity.
4. **Speed is not oxygen cost.** Outdoor GPS speed ignores wind and surface, and running economy
   (oxygen cost per unit speed) differs between runners, so the same speed is a different
   metabolic load for different people.
5. **No ground truth means no validity claim.** Any statement that Phase 1 representations
   carry information about aerobic capacity is a hypothesis for Phase 2 to test.

What Phase 1 does provide: a validated, leakage-checked method for summarising a person's
HR-speed relationship from few workouts, and evidence of how quickly that summary stabilises.

## Reproducibility and frozen record

- Environment and commands: `docs/research_handoff.md` §13; `requirements.txt` pins versions.
- 214 tests pass; `scripts/audit_repo.sh` passes; `scripts/verify_raw.sh` confirms the raw
  files match their recorded hashes (checked 2026-11-09).
- The test set is **spent**. `python -m fitrec.hr.exp008 --open-test-set` refuses to rerun
  (checked 2026-11-09). No later work may select, tune or compare models on it.
- Pre-registration commits: Exp 007 `bd7fe40`, Exp 008 `0fea89e`; results `395b4ed`, `f23137d`.
- Exp 008 outputs (git-ignored, athlete-level; never commit), SHA-256:

| File | SHA-256 |
| --- | --- |
| `data/experiments/exp008/cache/nets_fold5.pt` (the three tested networks) | `f277f8e10c350966d203fd1128f5aa38f2167a39d3bf587c85200e4f15b5c9b9` |
| `data/experiments/exp008/target_metrics_v2.parquet` | `cf214145fd04684279415aed518a62b60b16ac030119953c666b46634712c7e8` |
| `data/experiments/exp008/target_metrics_e5.parquet` | `2f728b418066a83164ed9afc62fee6dc53caaef5d8584080fd960be672a2198c` |
| `data/experiments/exp008/manifest.json` | `27511f30e7ad31e4e77aa25c760f36785d7d138cc4655461be59d012e1160042` |

Known gap: Exp 008 trained its comparison trees in memory and did not save them. They can be
retrained from the training folds alone (no test data is needed), but bit-identical
reproduction has not been checked. The tested networks are saved.

## Limitations

- One dataset, one app (Endomondo), one era; no external validation.
- 78 test athletes, so intervals are wide.
- Athlete-reported sport labels and consumer chest-strap or optical HR of unknown quality.
- HR only; no physiological ground truth.
