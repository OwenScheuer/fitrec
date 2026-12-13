# Experiment 012 pre-registration: does the Phase 1 network transfer to VO2 peak?

Status: **pre-registered and run** (2026-11-09). Committed before any Exp 012 feature was computed
on Málaga or any model was fitted. Run at commit `4c05648` with no deviations; results are in
`reports/experiments/exp012/summary.md`. The direction was approved in advance, with instructions to
check compatibility first, to use a fair control, to keep the experiment small, and to leave
Exp 013 unchanged. Frozen together with `configs/exp012.json`.

## 1. Question

Phase 1 trained networks to predict a runner's heart rate from pace on 100,000 outdoor runs.
Has any of that learning become useful for estimating lab-measured VO2 peak? This is
approach B of the Phase 2 proposal, kept to one pre-registered comparison. The proposal's
prior expectation was a null result. A clean null still answers the transfer question.

## 2. Compatibility check (done first, from code and saved weights only)

The check used Phase 1's code, Phase 1's saved weights and Exp 003's recorded values. It did
not use any Málaga breath, feature or label.

| Phase 1 network | What it needs about the person | Usable on Málaga? |
| --- | --- | --- |
| `MLP_feat` (chosen in Exp 007, tested in Exp 008) | 29 features summarising the athlete's **earlier workouts** (recency-weighted HR, speed-band HR, matched offsets); trained only on workouts with at least one earlier workout | **No.** Málaga has one session per person and no earlier workouts. Building "earlier workouts" from the same test's first minutes would put inputs such as "days since the last run" at zero and summarise a 2-minute treadmill fragment as if it were a 30-60 minute outdoor run, far outside what the network saw. Per instruction, not forced. |
| Exp 003 Model C (history-conditioned) | An encoding of earlier-workout tokens | **No**, for the same reason. Without history its representation is a learned "no history" token, identical for everyone, so it carries no personal information. |
| Exp 003 Model A (population network) | Nothing: only the sample's own 10 inputs (elapsed time, speed lagged 30/120/600 s, grade) | **Yes.** Málaga provides time and speed. Grade is 0 on the level treadmill (Exp 010 §13.2), well inside FitRec's range. |

**Reproducibility.**
- Model A's five fold models (one per Phase 1 fold, each trained on Phase 1 training-split
  athletes only) are loaded from Exp 003's saved weights.
- Their input standardisers were not saved. They were rebuilt with Phase 1's own code from
  the same Phase 1 training samples.
- All five reproduce Exp 003's recorded prediction at 10 km/h to within 0.001 bpm. The run
  re-checks this and stops if it fails.

**So the transfer that can be tested honestly is narrow.** Model A has learned what heart rate
a typical FitRec runner shows for a given speed history: lag, drift with elapsed time, and the
shape of the speed response. The question is whether measuring a person's heart rate
*relative to that learned expectation* says more about VO2 peak than measuring it relative to
an equally flexible expectation learned in the lab itself.

Phase 1's personal machinery (learning from a runner's earlier workouts) is what made Phase 1
work, and it **cannot be transferred** with these data. This is a finding in its own right
(§8).

## 3. Data and sealing

- Data: Málaga development folds 0-4 (631 tests, 553 adults) only, with Exp 009 labels, read
  through Exp 010's loader (sealed tests dropped as the breath file is parsed, gas columns
  never parsed, TCD never opened).
- FitRec: Phase 1 training-split samples, used only to rebuild Model A's standardisers.
- The Málaga internal test set, TCD and Phase 1's test athletes are not used.

## 4. Inputs: residual features

For every test, use the running breaths (at least 6.5 km/h) with valid HR **strictly before**
Exp 010's 85% cutoff breath, which is Exp 010's input window.

1. Compute Phase 1's 10 inputs per breath. Speeds are lagged causally from the first breath of
   the test, as Phase 1 lags speed from the start of a run, and grade is 0.
2. A reference network gives an expected HR per breath.
3. With residual r = observed HR − expected HR:
   - `res_mean`: the mean of r over the window's running breaths;
   - `res_slope`: the least-squares slope of r on treadmill speed. It is missing with fewer
     than 10 breaths or one distinct speed, and is then handled by Exp 010's missing rule.

**References** (each gives its own two features):

| Name | Expected HR from | Role |
| --- | --- | --- |
| `fitrec` | Phase 1 Model A, mean of its five fold models | **Transfer** |
| `inhouse` | Model A's architecture (10 → 64 → 64 → 1, GELU, dropout 0.1), trained on Málaga training-fold breaths (HR only, never the label) inside each outer fold | **Fair control**: same inputs, same capacity, same loss and optimiser, but learned in the lab instead of on FitRec |
| `random` | Model A's architecture with random weights (seed 12), using FitRec's standardiser and HR scale | Floor: an untrained network |

**`inhouse` details.**
- Phase 1's loss (L1) and optimiser are used: AdamW, learning rate 1e-3, weight decay 1e-4.
- Training runs for a fixed 40 epochs at batch size 1,024, with no early stopping (nothing is
  tuned), seed 12.
- Standardiser and HR scale come from the training breaths.
- The features of training-fold tests are **cross-fitted**: 4-fold, grouped by participant
  inside the training folds. No participant's features come from a network trained on that
  participant's own breaths. Otherwise the training rows would look better fitted than the
  held-out rows.
- Held-out tests use the network trained on all training folds.

## 5. Models

Ridge regression with Exp 010's settings throughout (median imputation plus missing
indicator, standardisation, 13 penalties, 4-fold participant-grouped inner CV on MSE).

| Model | Inputs |
| --- | --- |
| `ridge_D` | D (age, sex, mass, height) |
| `ridge_DS` | D + Exp 010's four S features (the existing baseline; Exp 013's chosen model) |
| `ridge_DS_fitrec` | D + S + `fitrec` residual features |
| `ridge_DS_inhouse` | D + S + `inhouse` residual features |
| `ridge_DS_random` | D + S + `random` residual features |
| `ridge_D_fitrec` | D + `fitrec` residual features |
| `ridge_D_inhouse` | D + `inhouse` residual features |

There is no model search and no boosting; the comparison is fixed here.

## 6. Hypotheses and decision rules

**Primary (one test, relative VO2 peak).** `ridge_DS_fitrec` has lower participant-mean MAE
than `ridge_DS_inhouse`. The difference is d = MAE(`ridge_DS_fitrec`) −
MAE(`ridge_DS_inhouse`):

- **supported** if the 95% participant-bootstrap interval of d lies below 0;
- **not supported** if it includes 0;
- **reversed** if it lies above 0.

**Secondary (descriptive, with intervals).**

1. `ridge_DS_fitrec` against `ridge_DS`: does the transferred reference add anything to the
   existing baseline?
2. `ridge_DS_fitrec` against `ridge_DS_random`: is any effect due to learning, not network
   form?
3. `ridge_D_fitrec` against `ridge_D_inhouse`: the same contrast without Exp 010's features.
4. `ridge_DS_inhouse` against `ridge_DS`.
5. All of the above for absolute VO2 peak.

**Success criterion.** Transfer counts as useful only if the primary result is supported
**and** secondary 1 has its interval below 0. A supported primary result without secondary 1
would mean only that the FitRec reference beats a weaker lab reference, not that it improves
on the baseline.

**Also reported.**
- Model A's error as an HR predictor on Málaga windows (MAE in bpm), against `inhouse`'s
  cross-fitted error. This shows the domain gap directly.
- The ridge coefficients.

## 7. Validation and metrics

As Exp 010:
- Exp 009's 5 participant-disjoint folds;
- participant-mean MAE;
- 2,000 participant bootstrap resamples (seed 12);
- RMSE, R² and calibration slope.

Every fitted quantity is fitted inside the training folds, including the `inhouse` networks.

## 8. Limitations

1. **Only the population part of Phase 1 transfers.** Phase 1's gains came from each runner's
   history, and Málaga has none. A null result here does not show that Phase 1's personal
   models would not help in a dataset with real workout histories.
2. **Domain gap.** The networks learned from outdoor runs, GPS speed and consumer chest straps;
   Málaga is a level treadmill with ECG. This gap is the thing being tested, not a nuisance,
   and Model A's HR error on Málaga is reported.
3. **Model A was not the model Phase 1 selected.** It is the compatible one. `MLP_feat`, the
   selected model, is incompatible (§2).
4. The residual features are deliberately simple. A richer read-out (hidden-layer embeddings)
   is not used. Without personal inputs, the embedding is a function of speed and time only,
   which S and the window already contain.

## 9. Exp 013 is unchanged

Exp 013's model (`ridge_DS`, Exp 010) and its evaluation plan are not affected by any result
here. Both sealed sets stay closed.

## 10. What is committed before the run

1. This document and `configs/exp012.json`, first.
2. The code and its tests, before the run, including:
   - a causality test (breaths at or after the cutoff do not change the features);
   - a check that `fitrec` features use no Málaga training;
   - the cross-fitting check;
   - the Model A reproducibility gate.
   The run refuses to start unless everything is committed unchanged.
3. Any later change is recorded as a dated deviation here.

## 11. Before the run (2026-11-09)

- The code and tests were committed after this plan, unchanged from it.
- One dry run with random fake labels completed; every model was at chance.
- Label-free numbers seen in that dry run: as HR predictors on the Málaga windows, the FitRec
  Model A ensemble and the lab-trained `inhouse` network have similar errors (about 11.5 and
  11.9 bpm, participant mean). No real label or result was looked at before the run.
