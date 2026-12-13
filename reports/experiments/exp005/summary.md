# Experiment 005: few-shot personalization from the earliest recorded runs

Training split only, grouped 5-fold CV (frozen filters v2 (2026-11-07), early-history
evaluation eligibility **e5-v1**, base commit `37d0c4887c10c9b735d61ed73d1e3ec9ba384714` plus uncommitted
Exp 005 code). **The held-out test set was not loaded.** The target is heart rate; nothing
here estimates VO2 max, and better HR prediction is not evidence of a fitness estimate.

## Question and pre-registered target

Can a neural network learn an unfamiliar athlete's HR response from 1-5 recorded runs
better than strong conventional methods? Fixed before any Exp 005 result was seen:

- **Primary comparison:** FS (the compact few-shot network; per-target MAE averaged over
  its 3 seeds) against the **strongest conventional model on the same cohort**, chosen as
  the conventional model with the lowest athlete-mean MAE there (this choice favours the
  baseline).
- **Cohort:** targets with 1-3 prior recorded comparable runs.
- **Target:** an improvement of at least 0.3 bpm with the paired 95% link-group
  bootstrap interval below zero. NN_fs and the seed ensembles are secondary.

## Early-history cohort (e5-v1)

Every earlier experiment required at least 10 prior comparable runs in the window
(frozen v2 eligibility), which excludes every genuinely few-shot target by construction.
This experiment adds a separate, versioned evaluation rule and leaves v2 and the split unchanged:

- a primary-tier comparable run of a training-split athlete with k >= 1 prior comparable
  runs in the 182.6-day window, the newest within 60 days (as v2);
- if k <= 10: every comparable run the athlete recorded before it must be among
  the k, so these are the athlete's **first k recorded comparable runs**. "First recorded"
  means in this dataset (itself a sample of the athletes' Endomondo use), not first
  ever; `recorded_runs_prior_n` (earlier runs of any quality in the metadata) is reported;
- if k > 10: up to 10 random targets per athlete (seed 5).

| step | runs | athletes |
| --- | --- | --- |
| comparable runs (training split) | 39,018 | 661 |
| no prior comparable run in the window (first run, or none in 182.6 days) | 943 | 661 |
| newest prior more than 60 days earlier | 824 | 395 |
| 1-10 visible priors but earlier comparable runs fall outside the window | 4,202 | 395 |
| selected, 1-10 priors (genuine earliest recorded) | 4,028 | 556 |
| over 10 priors, eligible for the long bin | 29,021 | 429 |
| selected, over 10 priors (sampled) | 3,954 | 429 |
| frozen v2 eligible (Exp 001-004 targets) | 29,916 | 442 |

| bin | targets | athletes | link groups | targets fold0 | targets fold1 | targets fold2 | targets fold3 | targets fold4 | share athletes later v2 eligible | share targets v2 eligible | share new route | share unusual pace | median days since last prior | share no other earlier recorded run | median recorded runs prior |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 515 | 515 | 487 | 107 | 101 | 101 | 102 | 104 | 0.757 | 0 | 0.379 | 0.15 | 5.93 | 0.0272 | 46 |
| 2-3 | 943 | 503 | 475 | 201 | 182 | 185 | 173 | 202 | 0.801 | 0 | 0.292 | 0.131 | 4.97 | 0.0148 | 59 |
| 4-5 | 837 | 441 | 417 | 180 | 166 | 160 | 155 | 176 | 0.875 | 0 | 0.219 | 0.118 | 4.96 | 0.0108 | 71 |
| 6-10 | 1,733 | 384 | 364 | 362 | 334 | 345 | 325 | 367 | 0.927 | 0.182 | 0.181 | 0.111 | 4.1 | 0.00404 | 83 |
| >10 | 3,954 | 429 | 402 | 776 | 796 | 754 | 807 | 821 | 1 | 1 | 0.159 | 0.114 | 3.97 | 0 | 230 |
| 1-3 | 1,458 | 556 | 524 | 308 | 283 | 286 | 275 | 306 | 0.752 | 0 | 0.322 | 0.138 | 5.07 | 0.0192 | 55 |
| all | 7,982 | 580 | 546 | 1,626 | 1,579 | 1,545 | 1,562 | 1,670 | 0.762 | 0.535 | 0.2 | 0.118 | 4.24 | 0.00551 | 136 |

Athletes contribute at most one target per k in the genuine bins. Folds are the frozen
link-group folds; each fold's models were fitted on the other folds only.

## Results

1-3 prior runs (athlete-mean MAE, bpm; differences paired, 95% link-group bootstrap):

| model | athlete mean mae | ci low | ci high | diff vs best conv | best ci low | best ci high | diff vs NN | nn ci low | nn ci high | share athletes better than best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Population ridge (no history) | 12.8 | 12.3 | 13.4 | 5.37 | 4.87 | 5.92 | 5.24 | 4.72 | 5.79 | 0.169 |
| Static offset (Exp 001) | 9.11 | 8.74 | 9.48 | 1.66 | 1.45 | 1.87 | 1.53 | 1.3 | 1.74 | 0.232 |
| Time-decayed offset (Exp 002) | 9.3 | 8.93 | 9.66 | 1.84 | 1.61 | 2.06 | 1.71 | 1.47 | 1.94 | 0.227 |
| D: personal linear (Exp 003) | 8.66 | 8.28 | 9.04 | 1.21 | 1.01 | 1.41 | 1.07 | 0.863 | 1.28 | 0.299 |
| A: speed-band matching (Exp 004) | 8.45 | 8.09 | 8.81 | 0.998 | 0.816 | 1.18 | 0.863 | 0.661 | 1.06 | 0.3 |
| B: kernel matching (Exp 004) | 8.38 | 8.02 | 8.75 | 0.933 | 0.753 | 1.12 | 0.798 | 0.594 | 1 | 0.304 |
| B retuned for few shots | 8.35 | 8 | 8.71 | 0.9 | 0.721 | 1.08 | 0.765 | 0.569 | 0.955 | 0.311 |
| GBM, NN-matched tokens (Exp 004) | 7.8 | 7.47 | 8.16 | 0.346 | 0.237 | 0.459 | 0.211 | 0.0803 | 0.35 | 0.381 |
| GBM, tokens + A/B (Exp 004) | 7.47 | 7.16 | 7.81 | 0.0146 | -0.057 | 0.0881 | -0.121 | -0.226 | -0.0101 | 0.498 |
| GBM trained for few shots | 7.45 | 7.13 | 7.8 | 0 | 0 | 0 | -0.135 | -0.234 | -0.031 | 0 |
| NN (Exp 003, loaded) | 7.59 | 7.28 | 7.95 | 0.135 | 0.031 | 0.234 | 0 | 0 | 0 | 0.426 |
| NN trained for few shots (3 seeds) | 7.62 | 7.3 | 7.98 | 0.169 | 0.0669 | 0.258 | 0.0341 | -0.0212 | 0.0903 | 0.428 |
| FS: compact few-shot NN (3 seeds) | 7.56 | 7.26 | 7.92 | 0.111 | 0.00414 | 0.212 | -0.0243 | -0.104 | 0.0497 | 0.459 |
| NN_fs, 3-seed ensemble | 7.56 | 7.24 | 7.93 | 0.113 | 0.0101 | 0.202 | -0.0226 | -0.0777 | 0.0333 | 0.45 |
| FS, 3-seed ensemble | 7.52 | 7.22 | 7.88 | 0.0667 | -0.0407 | 0.167 | -0.0684 | -0.148 | 0.00547 | 0.477 |
| NN_fs, patience 10 (post hoc) | 7.5 | 7.19 | 7.86 | 0.0506 | -0.0502 | 0.148 | -0.0845 | -0.154 | -0.0112 | 0.486 |
| FS, patience 10 (post hoc) | 7.53 | 7.23 | 7.89 | 0.0771 | -0.0291 | 0.176 | -0.058 | -0.137 | 0.0202 | 0.471 |

Pre-registered test:

| model | cohort | best conventional | difference | ci low | ci high | meets target | primary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FS | 1-3 | GBM_fs | 0.111 | 0.00414 | 0.212 | 0 | 1 |
| NN_fs | 1-3 | GBM_fs | 0.169 | 0.0669 | 0.258 | 0 | 0 |
| NN | 1-3 | GBM_fs | 0.135 | 0.031 | 0.234 | 0 | 0 |
| FS_ens | 1-3 | GBM_fs | 0.0667 | -0.0407 | 0.167 | 0 | 0 |
| NN_fs_ens | 1-3 | GBM_fs | 0.113 | 0.0101 | 0.202 | 0 | 0 |
| NN_fs_long | 1-3 | GBM_fs | 0.0506 | -0.0502 | 0.148 | 0 | 0 |
| FS_long | 1-3 | GBM_fs | 0.0771 | -0.0291 | 0.176 | 0 | 0 |

Athlete-mean MAE by number of prior recorded runs:

| model | 1 | 2-3 | 4-5 | 6-10 | >10 | 1-3 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Population ridge (no history) | 12.6 | 12.8 | 12.4 | 12.4 | 12.4 | 12.8 | 12.6 |
| Static offset (Exp 001) | 9.27 | 8.9 | 8.42 | 8.44 | 8.62 | 9.11 | 8.79 |
| Time-decayed offset (Exp 002) | 9.46 | 9.02 | 8.49 | 8.44 | 8.53 | 9.3 | 8.84 |
| D: personal linear (Exp 003) | 8.94 | 8.39 | 8.01 | 7.89 | 7.83 | 8.66 | 8.18 |
| A: speed-band matching (Exp 004) | 8.73 | 8.19 | 7.69 | 7.61 | 7.56 | 8.45 | 7.93 |
| B: kernel matching (Exp 004) | 8.75 | 8.09 | 7.64 | 7.51 | 7.34 | 8.38 | 7.79 |
| B retuned for few shots | 8.8 | 8.01 | 7.62 | 7.48 | 7.39 | 8.35 | 7.8 |
| GBM, NN-matched tokens (Exp 004) | 8.05 | 7.6 | 7.21 | 7.24 | 7.23 | 7.8 | 7.48 |
| GBM, tokens + A/B (Exp 004) | 7.59 | 7.35 | 7.04 | 7 | 6.95 | 7.47 | 7.2 |
| GBM trained for few shots | 7.61 | 7.32 | 7.04 | 7.07 | 6.98 | 7.45 | 7.2 |
| NN (Exp 003, loaded) | 7.8 | 7.4 | 7.18 | 7.15 | 7.1 | 7.59 | 7.34 |
| NN trained for few shots (3 seeds) | 7.8 | 7.44 | 7.18 | 7.22 | 7.18 | 7.62 | 7.41 |
| FS: compact few-shot NN (3 seeds) | 7.79 | 7.35 | 7.13 | 7.19 | 7.14 | 7.56 | 7.34 |
| NN_fs, 3-seed ensemble | 7.74 | 7.38 | 7.14 | 7.18 | 7.14 | 7.56 | 7.36 |
| FS, 3-seed ensemble | 7.74 | 7.31 | 7.08 | 7.15 | 7.1 | 7.52 | 7.3 |
| NN_fs, patience 10 (post hoc) | 7.66 | 7.32 | 7.1 | 7.14 | 7.1 | 7.5 | 7.32 |
| FS, patience 10 (post hoc) | 7.73 | 7.33 | 7.1 | 7.16 | 7.1 | 7.53 | 7.31 |

![Learning curve](figures/learning_curve.png)

Strongest conventional model per bin, and differences from it (model minus strongest
conventional, with 95% intervals):

| bin | best conventional |
| --- | --- |
| 1 | GBM |
| 2-3 | GBM_fs |
| 4-5 | GBM |
| 6-10 | GBM |
| >10 | GBM |
| 1-3 | GBM_fs |
| all | GBM |

| model | 1 | 2-3 | 4-5 | 6-10 | >10 | 1-3 | all |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FS | +0.19 [+0.02, +0.36] | +0.03 [-0.07, +0.15] | +0.09 [-0.06, +0.22] | +0.19 [+0.04, +0.38] | +0.19 [+0.11, +0.26] | +0.11 [+0.00, +0.21] | +0.14 [+0.07, +0.21] |
| GBM_fs | +0.02 [-0.10, +0.14] | +0.00 [+0.00, +0.00] | +0.00 [-0.06, +0.06] | +0.07 [+0.01, +0.14] | +0.02 [-0.01, +0.05] | +0.00 [+0.00, +0.00] | +0.00 [-0.04, +0.04] |
| NN | +0.21 [+0.04, +0.38] | +0.08 [-0.05, +0.21] | +0.14 [-0.02, +0.29] | +0.15 [+0.01, +0.32] | +0.14 [+0.07, +0.21] | +0.14 [+0.03, +0.23] | +0.14 [+0.06, +0.21] |
| NN_fs | +0.21 [+0.05, +0.37] | +0.12 [+0.01, +0.23] | +0.14 [-0.00, +0.29] | +0.23 [+0.07, +0.40] | +0.23 [+0.16, +0.30] | +0.17 [+0.07, +0.26] | +0.21 [+0.14, +0.27] |

![Against conventional](figures/vs_best_conventional.png)

By fold (1-3 prior runs, athlete-mean MAE; the strongest conventional model chosen per fold):

| fold | athletes | best conventional | population ridge | static | decay60 | D | A | B | B fs | GBM tok | GBM | GBM fs | NN | NN fs | FS | NN fs ens | FS ens | NN fs long | FS long | NN minus best | NN fs minus best | FS minus best |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 118 | GBM | 12.6 | 8.91 | 9.01 | 8.66 | 8.38 | 8.42 | 8.34 | 7.73 | 7.34 | 7.36 | 7.36 | 7.55 | 7.35 | 7.48 | 7.3 | 7.47 | 7.35 | 0.0248 | 0.212 | 0.0102 |
| 1 | 111 | GBM_fs | 13.6 | 9.57 | 9.81 | 8.95 | 8.8 | 8.64 | 8.68 | 7.87 | 7.81 | 7.78 | 7.94 | 7.88 | 7.9 | 7.84 | 7.85 | 7.9 | 7.87 | 0.161 | 0.104 | 0.124 |
| 2 | 107 | GBM_fs | 12 | 8.81 | 9.02 | 8.46 | 8.24 | 8.31 | 8.25 | 7.27 | 6.9 | 6.88 | 7.06 | 7.05 | 7.04 | 6.99 | 7.01 | 6.84 | 6.97 | 0.185 | 0.173 | 0.169 |
| 3 | 108 | GBM_fs | 12.9 | 9.16 | 9.37 | 8.65 | 8.33 | 8.22 | 8.19 | 7.94 | 7.47 | 7.37 | 7.52 | 7.56 | 7.57 | 7.51 | 7.52 | 7.36 | 7.53 | 0.15 | 0.191 | 0.194 |
| 4 | 112 | GBM | 13 | 9.12 | 9.28 | 8.57 | 8.48 | 8.32 | 8.29 | 8.15 | 7.79 | 7.86 | 8.04 | 8.04 | 7.94 | 7.98 | 7.9 | 7.9 | 7.9 | 0.246 | 0.247 | 0.151 |

Seeds:

| bin | model | seed index | athlete mean mae |
| --- | --- | --- | --- |
| 1 | NN_fs | 0 | 7.93 |
| 1 | NN_fs | 1 | 7.73 |
| 1 | NN_fs | 2 | 7.75 |
| 1 | FS | 0 | 7.8 |
| 1 | FS | 1 | 7.82 |
| 1 | FS | 2 | 7.74 |
| 1 | NN_fs_long | 0 | 7.71 |
| 1 | NN_fs_long | 1 | 7.55 |
| 1 | NN_fs_long | 2 | 7.73 |
| 1 | FS_long | 0 | 7.74 |
| 1 | FS_long | 1 | 7.76 |
| 1 | FS_long | 2 | 7.67 |
| 2-3 | NN_fs | 0 | 7.5 |
| 2-3 | NN_fs | 1 | 7.44 |
| 2-3 | NN_fs | 2 | 7.38 |
| 2-3 | FS | 0 | 7.34 |
| 2-3 | FS | 1 | 7.36 |
| 2-3 | FS | 2 | 7.36 |
| 2-3 | NN_fs_long | 0 | 7.28 |
| 2-3 | NN_fs_long | 1 | 7.35 |
| 2-3 | NN_fs_long | 2 | 7.35 |
| 2-3 | FS_long | 0 | 7.29 |
| 2-3 | FS_long | 1 | 7.34 |
| 2-3 | FS_long | 2 | 7.35 |
| 4-5 | NN_fs | 0 | 7.22 |
| 4-5 | NN_fs | 1 | 7.18 |
| 4-5 | NN_fs | 2 | 7.15 |
| 4-5 | FS | 0 | 7.12 |
| 4-5 | FS | 1 | 7.14 |
| 4-5 | FS | 2 | 7.12 |
| 4-5 | NN_fs_long | 0 | 7.09 |
| 4-5 | NN_fs_long | 1 | 7.12 |
| 4-5 | NN_fs_long | 2 | 7.09 |
| 4-5 | FS_long | 0 | 7.11 |
| 4-5 | FS_long | 1 | 7.12 |
| 4-5 | FS_long | 2 | 7.07 |
| 6-10 | NN_fs | 0 | 7.28 |
| 6-10 | NN_fs | 1 | 7.21 |
| 6-10 | NN_fs | 2 | 7.19 |
| 6-10 | FS | 0 | 7.21 |
| 6-10 | FS | 1 | 7.17 |
| 6-10 | FS | 2 | 7.2 |
| 6-10 | NN_fs_long | 0 | 7.14 |
| 6-10 | NN_fs_long | 1 | 7.14 |
| 6-10 | NN_fs_long | 2 | 7.13 |
| 6-10 | FS_long | 0 | 7.18 |
| 6-10 | FS_long | 1 | 7.16 |
| 6-10 | FS_long | 2 | 7.15 |
| >10 | NN_fs | 0 | 7.22 |
| >10 | NN_fs | 1 | 7.17 |
| >10 | NN_fs | 2 | 7.15 |
| >10 | FS | 0 | 7.13 |
| >10 | FS | 1 | 7.14 |
| >10 | FS | 2 | 7.15 |
| >10 | NN_fs_long | 0 | 7.12 |
| >10 | NN_fs_long | 1 | 7.08 |
| >10 | NN_fs_long | 2 | 7.09 |
| >10 | FS_long | 0 | 7.1 |
| >10 | FS_long | 1 | 7.09 |
| >10 | FS_long | 2 | 7.1 |
| 1-3 | NN_fs | 0 | 7.7 |
| 1-3 | NN_fs | 1 | 7.59 |
| 1-3 | NN_fs | 2 | 7.57 |
| 1-3 | FS | 0 | 7.55 |
| 1-3 | FS | 1 | 7.58 |
| 1-3 | FS | 2 | 7.56 |
| 1-3 | NN_fs_long | 0 | 7.5 |
| 1-3 | NN_fs_long | 1 | 7.47 |
| 1-3 | NN_fs_long | 2 | 7.54 |
| 1-3 | FS_long | 0 | 7.51 |
| 1-3 | FS_long | 1 | 7.55 |
| 1-3 | FS_long | 2 | 7.52 |
| all | NN_fs | 0 | 7.46 |
| all | NN_fs | 1 | 7.39 |
| all | NN_fs | 2 | 7.37 |
| all | FS | 0 | 7.33 |
| all | FS | 1 | 7.34 |
| all | FS | 2 | 7.36 |
| all | NN_fs_long | 0 | 7.33 |
| all | NN_fs_long | 1 | 7.3 |
| all | NN_fs_long | 2 | 7.32 |
| all | FS_long | 0 | 7.3 |
| all | FS_long | 1 | 7.32 |
| all | FS_long | 2 | 7.31 |

## What the results say

**Pre-registered target **not met**.** On targets with 1-3 prior recorded runs, FS minus the
strongest conventional model (GBM trained for few shots) is +0.11 bpm
[+0.00, +0.21]; the target was at most -0.3 with the interval below 0.
NN_fs: +0.17 [+0.07, +0.26]; Exp 003's NN: +0.14 [+0.03, +0.23].
Post hoc, with early-stopping patience 10 (not pre-registered): NN_fs_long +0.05 [-0.05, +0.15], FS_long +0.08 [-0.03, +0.18].

**Learning curve.** The population ridge has no history: 12.55 bpm (1 prior) to
12.43 (>10). One prior run already brings the best model to 7.59; by 6-10
it is 7.00 and with more than 10 6.95. FS minus the strongest conventional by bin:
1 +0.19 [+0.02, +0.36], 2-3 +0.03 [-0.07, +0.15], 4-5 +0.09 [-0.06, +0.22], 6-10 +0.19 [+0.04, +0.38], >10 +0.19 [+0.11, +0.26].

**Personalization, not context.** With another athlete's history (same number of priors),
on 1-3 priors: FS 17.33, GBM 15.98, static 14.06, against
the ridge's 12.82 and FS's own 7.56. Without history FS gives 13.46.

**Why a new architecture was trained.** The pre-declared rule was to add a few-shot model only if
the existing network did not already meet the target. Stage 1 (existing models only) gave
Exp 003's NN +0.14 [+0.03, +0.23] against the strongest conventional model on 1-3 priors, so FS and NN_fs were trained.

**Consistency across folds.** FS minus the strongest conventional model, per fold (1-3 priors):
+0.01, +0.12, +0.17, +0.19, +0.15. The trees were ahead in 5 of 5 folds.

**Where the neural models fall behind (1-3 priors).** On samples below the athlete's usual speed range, FS +0.43 [+0.14, +0.73] and NN +0.44 [+0.12, +0.73]; above it, FS +0.36 [+0.08, +0.66]. On new routes they tie (FS -0.01 [-0.23, +0.22]). For athletes who never become long-term users, NN +0.27 [+0.06, +0.51] and FS +0.20 [-0.01, +0.44]; for those who do, FS +0.08 [-0.03, +0.19].

**Truncation is not the same as genuine early history.** With one prior run, the NN's error is
7.80 on genuine second runs and 8.03 on long histories cut to one prior (different
targets and athletes; see the table).

**"First recorded" is not "new user".** Only 2.7% of the one-prior targets have no other
earlier run in the metadata; the median is 46 earlier runs of any quality, without HR or
outside the comparable tier. This cohort is "few usable HR runs", not "first week on the platform".
76% of its athletes later become v2-eligible long-term users.

Everything here is HR prediction on the training split. It establishes nothing about VO2 max.


## Models

| Model | History it reads | Fitted or tuned on (outer fold f) |
| --- | --- | --- |
| Population ridge | none | four other folds |
| Static offset (Exp 001) | prior workouts' mean residual, shrunk by k | k from four other folds |
| Time-decayed offset (Exp 002) | as static, 60-day decay | fixed |
| D (Exp 003) | personal linear correction from prior workouts | Exp 003's tuned settings |
| A, B (Exp 004) | per-sample residuals of priors matched by speed (A) or speed, grade, elapsed time (B) | Exp 004's tuned settings |
| B_fs | as B | retuned on validation-fold targets with 1-5 priors |
| GBM_tok, GBM (Exp 004) | token summaries (GBM_tok), plus A/B estimates (GBM) | retrained exactly as Exp 004 (reproduction below) |
| GBM_fs | as GBM | few-shot augmentation (truncate p=0.6, 1-10 priors) and tree count chosen on 1-5-prior validation targets |
| NN (Exp 003) | 32 history tokens, attention pooling | Exp 003's weights |
| NN_fs | as NN | same architecture, few-shot augmentation, early stopping on 1-5-prior validation targets; seeds [51, 52, 53] |
| FS | as NN | population MLP plus offset and slopes in ['speed_120s', 'grade_60s', 'elapsed_min', 'speed_600s'], read from attention-pooled tokens and shrunk by n/(n+kappa); trained as NN_fs |
| NN_fs_long, FS_long (post hoc) | as NN | as NN_fs and FS with early-stopping patience 10 instead of 4; added after fold 0's overall means were seen, because some fold-0 NN_fs seeds stopped after about 20 s on the small early-history validation set; a training-budget sensitivity, not part of the pre-registered test |

Every model sees the same priors (the 32 most recent comparable runs that ended before the
target started; static, decayed and D use all window priors, which differs only for k > 32).
No model sees the target's HR, any later workout, athlete IDs, or held-out athletes.

| model | parameters | note |
| --- | --- | --- |
| NN | 8,244 |  |
| NN_fs | 8,244 |  |
| FS | 6,798 |  |
| GBM_tok | 624 | mean trees per fold (leaves 31 or 127 each) |
| GBM | 404 | mean trees per fold (leaves 31 or 127 each) |
| GBM_fs | 296 | mean trees per fold (leaves 31 or 127 each) |

## Controls: personalization or something else?

"_wrong": another athlete's history **with the same number of priors** (k; >10 pooled),
the same donor for every model. "_null": history removed.

| model | athlete mean mae | ci low | ci high | diff vs population ridge | diff ci low | diff ci high | bin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| population_ridge | 12.8 | 12.3 | 13.4 | 0 | 0 | 0 | 1-3 |
| static | 9.11 | 8.74 | 9.48 | -3.71 | -4.2 | -3.23 | 1-3 |
| static_wrong | 14.1 | 13.5 | 14.6 | 1.24 | 0.796 | 1.66 | 1-3 |
| B | 8.38 | 8.02 | 8.75 | -4.44 | -5.03 | -3.9 | 1-3 |
| B_wrong | 15.2 | 14.7 | 15.8 | 2.4 | 1.88 | 2.9 | 1-3 |
| B_fs | 8.35 | 8 | 8.71 | -4.47 | -5.06 | -3.94 | 1-3 |
| B_fs_wrong | 15.2 | 14.7 | 15.8 | 2.38 | 1.86 | 2.88 | 1-3 |
| GBM | 7.47 | 7.16 | 7.81 | -5.36 | -5.9 | -4.85 | 1-3 |
| GBM_wrong | 16 | 15.3 | 16.6 | 3.15 | 2.58 | 3.73 | 1-3 |
| GBM_fs | 7.45 | 7.13 | 7.8 | -5.37 | -5.92 | -4.87 | 1-3 |
| GBM_fs_wrong | 16 | 15.3 | 16.6 | 3.13 | 2.56 | 3.7 | 1-3 |
| NN | 7.59 | 7.28 | 7.95 | -5.24 | -5.79 | -4.72 | 1-3 |
| NN_wrong | 16.7 | 16.1 | 17.4 | 3.91 | 3.26 | 4.53 | 1-3 |
| NN_fs | 7.62 | 7.3 | 7.98 | -5.2 | -5.74 | -4.69 | 1-3 |
| NN_fs_wrong | 16.6 | 16 | 17.3 | 3.83 | 3.19 | 4.45 | 1-3 |
| FS | 7.56 | 7.26 | 7.92 | -5.26 | -5.8 | -4.76 | 1-3 |
| FS_wrong | 17.3 | 16.6 | 18.1 | 4.51 | 3.8 | 5.22 | 1-3 |
| GBM_null | 12.8 | 12.2 | 13.4 | -0.0455 | -0.125 | 0.0399 | 1-3 |
| GBM_fs_null | 12.8 | 12.2 | 13.4 | -0.0265 | -0.106 | 0.0546 | 1-3 |
| NN_null | 12.9 | 12.4 | 13.5 | 0.123 | 0.0267 | 0.224 | 1-3 |
| NN_fs_null | 12.9 | 12.4 | 13.5 | 0.101 | 0.0195 | 0.189 | 1-3 |
| FS_null | 13.5 | 12.9 | 14.1 | 0.633 | 0.465 | 0.809 | 1-3 |
| population_ridge | 12.4 | 11.8 | 12.9 | 0 | 0 | 0 | 4-10 |
| static | 8.48 | 8.16 | 8.81 | -3.88 | -4.42 | -3.37 | 4-10 |
| static_wrong | 14.6 | 14 | 15.1 | 2.2 | 1.8 | 2.57 | 4-10 |
| B | 7.61 | 7.3 | 7.93 | -4.76 | -5.33 | -4.23 | 4-10 |
| B_wrong | 15.4 | 14.9 | 16 | 3.08 | 2.66 | 3.5 | 4-10 |
| B_fs | 7.58 | 7.28 | 7.9 | -4.79 | -5.36 | -4.25 | 4-10 |
| B_fs_wrong | 15.4 | 14.9 | 15.9 | 3.06 | 2.65 | 3.47 | 4-10 |
| GBM | 7.08 | 6.78 | 7.42 | -5.29 | -5.82 | -4.78 | 4-10 |
| GBM_wrong | 16 | 15.4 | 16.5 | 3.6 | 3.12 | 4.05 | 4-10 |
| GBM_fs | 7.12 | 6.81 | 7.44 | -5.25 | -5.78 | -4.75 | 4-10 |
| GBM_fs_wrong | 16 | 15.5 | 16.6 | 3.65 | 3.17 | 4.11 | 4-10 |
| NN | 7.25 | 6.91 | 7.62 | -5.12 | -5.66 | -4.61 | 4-10 |
| NN_wrong | 16.8 | 16.2 | 17.5 | 4.45 | 3.92 | 4.97 | 4-10 |
| NN_fs | 7.27 | 6.95 | 7.65 | -5.1 | -5.62 | -4.58 | 4-10 |
| NN_fs_wrong | 16.7 | 16 | 17.3 | 4.28 | 3.76 | 4.8 | 4-10 |
| FS | 7.22 | 6.9 | 7.6 | -5.15 | -5.67 | -4.64 | 4-10 |
| FS_wrong | 17.6 | 16.9 | 18.4 | 5.26 | 4.63 | 5.88 | 4-10 |
| GBM_null | 12.4 | 11.8 | 13 | 0.00241 | -0.0749 | 0.0825 | 4-10 |
| GBM_fs_null | 12.4 | 11.8 | 12.9 | -0.0125 | -0.0841 | 0.0646 | 4-10 |
| NN_null | 12.5 | 11.9 | 13.1 | 0.102 | 0.0124 | 0.198 | 4-10 |
| NN_fs_null | 12.5 | 11.9 | 13.1 | 0.107 | 0.0241 | 0.193 | 4-10 |
| FS_null | 13 | 12.4 | 13.6 | 0.585 | 0.41 | 0.775 | 4-10 |
| population_ridge | 12.4 | 11.9 | 13 | 0 | 0 | 0 | >10 |
| static | 8.62 | 8.36 | 8.92 | -3.82 | -4.33 | -3.32 | >10 |
| static_wrong | 15 | 14.6 | 15.5 | 2.59 | 2.3 | 2.9 | >10 |
| B | 7.34 | 7.09 | 7.62 | -5.09 | -5.61 | -4.59 | >10 |
| B_wrong | 15.8 | 15.3 | 16.3 | 3.32 | 3.01 | 3.65 | >10 |
| B_fs | 7.39 | 7.15 | 7.68 | -5.04 | -5.55 | -4.54 | >10 |
| B_fs_wrong | 15.7 | 15.3 | 16.3 | 3.32 | 3.02 | 3.64 | >10 |
| GBM | 6.95 | 6.72 | 7.22 | -5.48 | -5.98 | -4.99 | >10 |
| GBM_wrong | 16.3 | 15.8 | 16.9 | 3.89 | 3.55 | 4.27 | >10 |
| GBM_fs | 6.98 | 6.74 | 7.24 | -5.46 | -5.95 | -4.97 | >10 |
| GBM_fs_wrong | 16.2 | 15.7 | 16.8 | 3.78 | 3.43 | 4.16 | >10 |
| NN | 7.1 | 6.86 | 7.38 | -5.34 | -5.84 | -4.85 | >10 |
| NN_wrong | 16.9 | 16.4 | 17.5 | 4.48 | 4.1 | 4.9 | >10 |
| NN_fs | 7.18 | 6.94 | 7.46 | -5.25 | -5.74 | -4.76 | >10 |
| NN_fs_wrong | 16.6 | 16.1 | 17.2 | 4.21 | 3.85 | 4.62 | >10 |
| FS | 7.14 | 6.9 | 7.42 | -5.29 | -5.79 | -4.82 | >10 |
| FS_wrong | 17.4 | 16.8 | 18 | 4.94 | 4.54 | 5.39 | >10 |
| GBM_null | 12.4 | 11.9 | 12.9 | -0.0165 | -0.0876 | 0.0517 | >10 |
| GBM_fs_null | 12.4 | 11.9 | 12.9 | -0.0446 | -0.116 | 0.0252 | >10 |
| NN_null | 12.5 | 11.9 | 13 | 0.0209 | -0.0689 | 0.112 | >10 |
| NN_fs_null | 12.5 | 12 | 13 | 0.0363 | -0.0447 | 0.119 | >10 |
| FS_null | 12.8 | 12.3 | 13.3 | 0.348 | 0.179 | 0.517 | >10 |

## Genuine early history against long histories cut short

The same caps for every model, drawn within each bin, on the sampled long-history targets
(Exp 004's protocol), against the genuine-early-history targets with the same number of priors:

| model | athlete mean mae | ci low | ci high | diff vs best conv | diff ci low | diff ci high | history | kind | best conventional | athletes | targets |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static | 9.27 | 8.83 | 9.75 | 1.67 | 1.35 | 2.01 | 1 | genuine early history | GBM | 515 | 515 |
| D | 8.94 | 8.44 | 9.47 | 1.35 | 1.03 | 1.68 | 1 | genuine early history | GBM | 515 | 515 |
| B | 8.75 | 8.26 | 9.25 | 1.15 | 0.843 | 1.46 | 1 | genuine early history | GBM | 515 | 515 |
| B_fs | 8.8 | 8.31 | 9.3 | 1.2 | 0.9 | 1.51 | 1 | genuine early history | GBM | 515 | 515 |
| GBM_tok | 8.05 | 7.64 | 8.46 | 0.455 | 0.291 | 0.614 | 1 | genuine early history | GBM | 515 | 515 |
| GBM | 7.59 | 7.21 | 8 | 0 | 0 | 0 | 1 | genuine early history | GBM | 515 | 515 |
| GBM_fs | 7.61 | 7.22 | 8.01 | 0.0153 | -0.0999 | 0.139 | 1 | genuine early history | GBM | 515 | 515 |
| NN | 7.8 | 7.42 | 8.21 | 0.207 | 0.0374 | 0.379 | 1 | genuine early history | GBM | 515 | 515 |
| NN_fs | 7.8 | 7.42 | 8.21 | 0.209 | 0.0535 | 0.37 | 1 | genuine early history | GBM | 515 | 515 |
| FS | 7.79 | 7.41 | 8.2 | 0.191 | 0.0192 | 0.359 | 1 | genuine early history | GBM | 515 | 515 |
| static | 9.54 | 9.24 | 9.85 | 1.57 | 1.42 | 1.73 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| D | 9.21 | 8.89 | 9.53 | 1.24 | 1.08 | 1.41 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| B | 9.02 | 8.72 | 9.34 | 1.06 | 0.904 | 1.23 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| B_fs | 9.01 | 8.7 | 9.33 | 1.04 | 0.883 | 1.21 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_tok | 8.19 | 7.92 | 8.47 | 0.226 | 0.154 | 0.302 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM | 8.06 | 7.79 | 8.35 | 0.102 | 0.044 | 0.167 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_fs | 7.96 | 7.7 | 8.25 | 0 | 0 | 0 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| NN | 8.03 | 7.76 | 8.32 | 0.07 | -0.00628 | 0.147 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| NN_fs | 8.03 | 7.77 | 8.31 | 0.0693 | 0.000648 | 0.136 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| FS | 8.09 | 7.82 | 8.37 | 0.125 | 0.0477 | 0.206 | 1 | truncated long history | GBM_fs | 429 | 3,954 |
| static | 8.9 | 8.51 | 9.33 | 1.58 | 1.35 | 1.79 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| D | 8.39 | 8.01 | 8.83 | 1.07 | 0.87 | 1.27 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| B | 8.09 | 7.7 | 8.52 | 0.767 | 0.584 | 0.939 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| B_fs | 8.01 | 7.63 | 8.42 | 0.687 | 0.502 | 0.857 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| GBM_tok | 7.6 | 7.26 | 8.01 | 0.282 | 0.165 | 0.396 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| GBM | 7.35 | 7 | 7.74 | 0.0344 | -0.0509 | 0.115 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| GBM_fs | 7.32 | 6.97 | 7.72 | 0 | 0 | 0 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| NN | 7.4 | 7.04 | 7.81 | 0.0845 | -0.0452 | 0.211 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| NN_fs | 7.44 | 7.07 | 7.86 | 0.118 | 0.00876 | 0.228 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| FS | 7.35 | 7 | 7.76 | 0.0348 | -0.0727 | 0.148 | 2-3 | genuine early history | GBM_fs | 503 | 943 |
| static | 8.91 | 8.64 | 9.21 | 1.52 | 1.4 | 1.66 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| D | 8.43 | 8.14 | 8.73 | 1.04 | 0.917 | 1.16 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| B | 8.09 | 7.82 | 8.37 | 0.697 | 0.597 | 0.796 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| B_fs | 8.05 | 7.78 | 8.34 | 0.662 | 0.563 | 0.759 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_tok | 7.64 | 7.37 | 7.92 | 0.248 | 0.177 | 0.322 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM | 7.44 | 7.19 | 7.71 | 0.0508 | 0.00206 | 0.105 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_fs | 7.39 | 7.14 | 7.66 | 0 | 0 | 0 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| NN | 7.46 | 7.21 | 7.74 | 0.0745 | 0.00761 | 0.139 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| NN_fs | 7.48 | 7.24 | 7.76 | 0.0945 | 0.0349 | 0.155 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| FS | 7.46 | 7.21 | 7.74 | 0.071 | 0.00762 | 0.136 | 2-3 | truncated long history | GBM_fs | 429 | 3,954 |
| static | 8.42 | 8.02 | 8.82 | 1.38 | 1.17 | 1.6 | 4-5 | genuine early history | GBM | 441 | 837 |
| D | 8.01 | 7.59 | 8.44 | 0.967 | 0.759 | 1.16 | 4-5 | genuine early history | GBM | 441 | 837 |
| B | 7.64 | 7.25 | 8.06 | 0.604 | 0.447 | 0.753 | 4-5 | genuine early history | GBM | 441 | 837 |
| B_fs | 7.62 | 7.22 | 8.03 | 0.577 | 0.417 | 0.73 | 4-5 | genuine early history | GBM | 441 | 837 |
| GBM_tok | 7.21 | 6.86 | 7.61 | 0.173 | 0.0752 | 0.269 | 4-5 | genuine early history | GBM | 441 | 837 |
| GBM | 7.04 | 6.69 | 7.43 | 0 | 0 | 0 | 4-5 | genuine early history | GBM | 441 | 837 |
| GBM_fs | 7.04 | 6.69 | 7.42 | 0.000341 | -0.0644 | 0.0629 | 4-5 | genuine early history | GBM | 441 | 837 |
| NN | 7.18 | 6.82 | 7.57 | 0.139 | -0.0156 | 0.289 | 4-5 | genuine early history | GBM | 441 | 837 |
| NN_fs | 7.18 | 6.84 | 7.57 | 0.144 | -4.45e-05 | 0.291 | 4-5 | genuine early history | GBM | 441 | 837 |
| FS | 7.13 | 6.78 | 7.52 | 0.0855 | -0.0589 | 0.225 | 4-5 | genuine early history | GBM | 441 | 837 |
| static | 8.74 | 8.46 | 9.04 | 1.56 | 1.43 | 1.7 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| D | 8.17 | 7.89 | 8.47 | 0.99 | 0.88 | 1.1 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| B | 7.73 | 7.47 | 8.01 | 0.549 | 0.47 | 0.628 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| B_fs | 7.72 | 7.45 | 8 | 0.54 | 0.457 | 0.621 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_tok | 7.45 | 7.19 | 7.73 | 0.269 | 0.204 | 0.342 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM | 7.22 | 6.97 | 7.48 | 0.0337 | -0.00426 | 0.0712 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_fs | 7.18 | 6.94 | 7.44 | 0 | 0 | 0 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| NN | 7.28 | 7.03 | 7.56 | 0.0989 | 0.0249 | 0.171 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| NN_fs | 7.31 | 7.06 | 7.59 | 0.131 | 0.063 | 0.195 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| FS | 7.28 | 7.03 | 7.56 | 0.098 | 0.0287 | 0.166 | 4-5 | truncated long history | GBM_fs | 429 | 3,954 |
| static | 8.44 | 8.07 | 8.82 | 1.45 | 1.26 | 1.63 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| D | 7.89 | 7.52 | 8.27 | 0.891 | 0.707 | 1.06 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| B | 7.51 | 7.16 | 7.88 | 0.512 | 0.361 | 0.65 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| B_fs | 7.48 | 7.12 | 7.85 | 0.478 | 0.321 | 0.621 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| GBM_tok | 7.24 | 6.83 | 7.68 | 0.239 | 0.116 | 0.375 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| GBM | 7 | 6.64 | 7.38 | 0 | 0 | 0 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| GBM_fs | 7.07 | 6.7 | 7.47 | 0.0694 | 0.0083 | 0.142 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| NN | 7.15 | 6.73 | 7.62 | 0.153 | 0.0113 | 0.324 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| NN_fs | 7.22 | 6.81 | 7.68 | 0.225 | 0.0684 | 0.398 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| FS | 7.19 | 6.76 | 7.65 | 0.194 | 0.038 | 0.382 | 6-10 | genuine early history | GBM | 384 | 1,733 |
| static | 8.59 | 8.32 | 8.89 | 1.56 | 1.43 | 1.69 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| D | 7.96 | 7.69 | 8.25 | 0.921 | 0.816 | 1.03 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| B | 7.49 | 7.23 | 7.76 | 0.45 | 0.379 | 0.521 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| B_fs | 7.48 | 7.23 | 7.76 | 0.446 | 0.373 | 0.516 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_tok | 7.31 | 7.06 | 7.58 | 0.274 | 0.211 | 0.343 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM | 7.06 | 6.82 | 7.32 | 0.0237 | -0.0108 | 0.0581 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| GBM_fs | 7.04 | 6.8 | 7.3 | 0 | 0 | 0 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| NN | 7.18 | 6.93 | 7.45 | 0.14 | 0.0703 | 0.216 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| NN_fs | 7.23 | 6.98 | 7.5 | 0.189 | 0.125 | 0.255 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |
| FS | 7.18 | 6.93 | 7.46 | 0.148 | 0.0781 | 0.219 | 6-10 | truncated long history | GBM_fs | 429 | 3,954 |

![Genuine vs truncated](figures/genuine_vs_truncated.png)

## Routes, pace, athlete selection, unusual speeds (1-3 prior runs)

New route: no visible prior started within 0.5 km. Unusual pace: target pace differs from
the priors' mean by 1.5 km/h or more. Later eligible: the athlete has at least one v2-eligible
target somewhere in the data (a long-term user). Samples outside the usual speed range: as Exp 004.

| by | stratum | targets | athletes | model | athlete mean mae | diff vs best conv | diff ci low | diff ci high | best conventional | ci low | ci high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| new_route | new_route: no | 988 | 507 | population_ridge | 12.5 | 5.48 | 4.93 | 6.05 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | static | 8.49 | 1.5 | 1.28 | 1.69 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | decay60 | 8.65 | 1.66 | 1.44 | 1.87 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | D | 7.86 | 0.87 | 0.682 | 1.06 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | A | 7.7 | 0.703 | 0.538 | 0.864 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | B | 7.59 | 0.595 | 0.423 | 0.767 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | B_fs | 7.57 | 0.578 | 0.405 | 0.747 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | GBM_tok | 7.37 | 0.375 | 0.251 | 0.494 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | GBM | 7.02 | 0.0249 | -0.0551 | 0.101 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | GBM_fs | 6.99 | 0 | 0 | 0 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | NN | 7.16 | 0.164 | 0.0496 | 0.281 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | NN_fs | 7.19 | 0.202 | 0.0922 | 0.308 | GBM_fs |  |  |
| new_route | new_route: no | 988 | 507 | FS | 7.14 | 0.149 | 0.0402 | 0.256 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | population_ridge | 13.4 | 5.1 | 4.35 | 5.88 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | static | 10.3 | 2.03 | 1.63 | 2.46 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | decay60 | 10.5 | 2.2 | 1.79 | 2.62 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | D | 10.2 | 1.92 | 1.53 | 2.31 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | A | 9.91 | 1.6 | 1.21 | 2 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | B | 9.87 | 1.57 | 1.2 | 1.95 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | B_fs | 9.83 | 1.52 | 1.15 | 1.92 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | GBM_tok | 8.55 | 0.244 | 0.0606 | 0.426 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | GBM | 8.26 | -0.0492 | -0.193 | 0.0867 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | GBM_fs | 8.31 | 0 | 0 | 0 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | NN | 8.32 | 0.00831 | -0.193 | 0.204 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | NN_fs | 8.34 | 0.0304 | -0.156 | 0.208 | GBM_fs |  |  |
| new_route | new_route: yes | 470 | 345 | FS | 8.3 | -0.00832 | -0.226 | 0.215 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | population_ridge | 12.6 | 5.33 | 4.79 | 5.9 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | static | 8.39 | 1.14 | 0.964 | 1.31 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | decay60 | 8.61 | 1.35 | 1.15 | 1.54 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | D | 7.93 | 0.677 | 0.505 | 0.845 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | A | 7.79 | 0.529 | 0.382 | 0.67 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | B | 7.67 | 0.411 | 0.261 | 0.554 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | B_fs | 7.64 | 0.386 | 0.243 | 0.525 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | GBM_tok | 7.6 | 0.34 | 0.229 | 0.453 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | GBM | 7.26 | -8.11e-05 | -0.0811 | 0.0741 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | GBM_fs | 7.26 | 0 | 0 | 0 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | NN | 7.4 | 0.146 | 0.028 | 0.256 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | NN_fs | 7.44 | 0.178 | 0.0743 | 0.273 | GBM_fs |  |  |
| unusual_pace | unusual_pace: no | 1,257 | 541 | FS | 7.36 | 0.0991 | -0.00947 | 0.193 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | population_ridge | 13.8 | 5.34 | 4.31 | 6.42 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | static | 13.5 | 5.04 | 4.22 | 5.87 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | decay60 | 13.5 | 5.09 | 4.29 | 5.91 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | D | 13.2 | 4.75 | 3.99 | 5.54 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | A | 12.6 | 4.21 | 3.47 | 4.99 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | B | 12.8 | 4.42 | 3.66 | 5.18 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | B_fs | 12.7 | 4.31 | 3.54 | 5.09 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | GBM_tok | 8.76 | 0.331 | -0.0238 | 0.679 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | GBM | 8.42 | -0.00314 | -0.234 | 0.247 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | GBM_fs | 8.42 | 0 | 0 | 0 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | NN | 8.38 | -0.0423 | -0.322 | 0.252 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | NN_fs | 8.43 | 0.00184 | -0.288 | 0.301 | GBM_fs |  |  |
| unusual_pace | unusual_pace: yes | 201 | 165 | FS | 8.52 | 0.0961 | -0.246 | 0.465 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | population_ridge | 13.2 | 5.36 | 4.3 | 6.46 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | static | 9.52 | 1.68 | 1.22 | 2.17 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | decay60 | 9.79 | 1.95 | 1.46 | 2.51 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | D | 9.12 | 1.28 | 0.835 | 1.73 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | A | 8.92 | 1.08 | 0.679 | 1.51 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | B | 8.83 | 0.995 | 0.569 | 1.45 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | B_fs | 8.83 | 0.987 | 0.578 | 1.41 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | GBM_tok | 8.23 | 0.394 | 0.12 | 0.683 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | GBM | 7.91 | 0.0669 | -0.0877 | 0.218 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | GBM_fs | 7.84 | 0 | 0 | 0 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | NN | 8.11 | 0.271 | 0.0576 | 0.515 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | NN_fs | 8.19 | 0.353 | 0.147 | 0.592 | GBM_fs |  |  |
| later_eligible | later_eligible: no | 291 | 138 | FS | 8.04 | 0.201 | -0.014 | 0.444 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | population_ridge | 12.7 | 5.38 | 4.79 | 5.99 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | static | 8.98 | 1.66 | 1.42 | 1.9 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | decay60 | 9.13 | 1.81 | 1.57 | 2.06 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | D | 8.51 | 1.19 | 0.955 | 1.41 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | A | 8.29 | 0.97 | 0.766 | 1.18 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | B | 8.24 | 0.913 | 0.703 | 1.12 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | B_fs | 8.19 | 0.871 | 0.665 | 1.07 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | GBM_tok | 7.65 | 0.331 | 0.21 | 0.447 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | GBM | 7.32 | -0.00267 | -0.0898 | 0.0757 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | GBM_fs | 7.32 | 0 | 0 | 0 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | NN | 7.41 | 0.0904 | -0.0305 | 0.199 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | NN_fs | 7.43 | 0.109 | -0.00283 | 0.211 | GBM_fs |  |  |
| later_eligible | later_eligible: yes | 1,167 | 418 | FS | 7.4 | 0.0812 | -0.0336 | 0.189 | GBM_fs |  |  |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | static | 11.9 | 1.18 | 0.764 | 1.63 | GBM_fs | 11.2 | 12.7 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | B | 11.5 | 0.779 | 0.389 | 1.19 | GBM_fs | 10.8 | 12.3 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | B_fs | 11.5 | 0.72 | 0.327 | 1.11 | GBM_fs | 10.8 | 12.3 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | GBM | 10.7 | -0.0353 | -0.2 | 0.118 | GBM_fs | 10 | 11.5 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | GBM_fs | 10.8 | 0 | 0 | 0 | GBM_fs | 10 | 11.5 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | NN | 11.2 | 0.436 | 0.117 | 0.734 | GBM_fs | 10.4 | 12 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | NN_fs | 11 | 0.209 | -0.073 | 0.484 | GBM_fs | 10.2 | 11.8 |
| samples outside usual speed range | below usual (those samples only) | 402 | 281 | FS | 11.2 | 0.427 | 0.138 | 0.729 | GBM_fs | 10.4 | 12 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | static | 9.86 | 3.38 | 2.83 | 3.89 | GBM_fs | 9.25 | 10.5 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | B | 8.7 | 2.22 | 1.74 | 2.66 | GBM_fs | 8.13 | 9.28 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | B_fs | 8.62 | 2.14 | 1.67 | 2.57 | GBM_fs | 8.07 | 9.19 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | GBM | 6.6 | 0.118 | -0.0415 | 0.27 | GBM_fs | 6.16 | 7.04 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | GBM_fs | 6.49 | 0 | 0 | 0 | GBM_fs | 6.06 | 6.93 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | NN | 6.81 | 0.322 | 0.0575 | 0.598 | GBM_fs | 6.3 | 7.32 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | NN_fs | 6.71 | 0.222 | -0.00428 | 0.452 | GBM_fs | 6.23 | 7.2 |
| samples outside usual speed range | above usual (those samples only) | 516 | 367 | FS | 6.84 | 0.359 | 0.0848 | 0.655 | GBM_fs | 6.34 | 7.35 |

## Tuning, reproduction and cost

| fold | val fold | targets | athletes | few shot val targets | long targets | B fs params | GBM tok trees | GBM trees | GBM fs trees | GBM tok leaves | GBM leaves | GBM fs leaves | donors same athlete | max abs diff exp004 GBM tok | max abs diff exp004 GBM | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 1,626 | 119 | 449 | 776 | {'decay_days': 120.0, 'route_weight': 3.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 780 | 260 | 400 | 31 | 31 | 31 | 0 | 0 | 0 | 95.5 |
| 1 | 2 | 1,579 | 117 | 446 | 796 | {'decay_days': 120.0, 'route_weight': 3.0, 'bandwidths': (1.0, 1.0, 1.5), 'kappa': 0.0625} | 700 | 480 | 680 | 31 | 31 | 31 | 0 | 0 | 0 | 114.7 |
| 2 | 3 | 1,545 | 114 | 430 | 754 | {'decay_days': 120.0, 'route_weight': 30.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 980 | 240 | 140 | 31 | 127 | 31 | 0 | 0 | 0 | 85.6 |
| 3 | 4 | 1,562 | 112 | 482 | 807 | {'decay_days': 120.0, 'route_weight': 3.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 280 | 340 | 180 | 127 | 31 | 31 | 0 | 0 | 0 | 74.9 |
| 4 | 0 | 1,670 | 118 | 488 | 821 | {'decay_days': 60.0, 'route_weight': 3.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 380 | 700 | 80 | 127 | 31 | 127 | 0 | 0 | 0 | 101.3 |

B_fs, five best settings (mean validation MAE over folds):

| decay days | route weight | bandwidths | kappa | val athlete mae |
| --- | --- | --- | --- | --- |
| 120 | 3 | (0.5, 1.0, 1.5) | 0.0625 | 8.14 |
| 60 | 3 | (0.5, 1.0, 1.5) | 0.0625 | 8.16 |
| 120 | 3 | (0.5, 2.0, 1.5) | 0.0625 | 8.16 |
| 120 | 1 | (0.5, 1.0, 1.5) | 0.0625 | 8.17 |
| 120 | 3 | (0.5, 1.0, 3.0) | 0.0625 | 8.18 |

Trees, best validation MAE per leaf setting (GBM_tok, GBM: Exp 004's validation targets;
GBM_fs: 1-5-prior validation targets):

| model | max leaf nodes | val athlete mae |
| --- | --- | --- |
| GBM | 31 | 6.85 |
| GBM | 127 | 6.89 |
| GBM_fs | 31 | 7.16 |
| GBM_fs | 127 | 7.18 |
| GBM_tok | 31 | 7.1 |
| GBM_tok | 127 | 7.09 |

Seconds summed over the five folds (CPU, this machine). Each model was trained once, in
the run that first needed it (trees: the stage-1 runs; networks: the first full run), and
later runs loaded it from the experiment's cache with identical settings; training times
are from the run that trained it. Two jobs sometimes shared the machine, so times are approximate.

| model | stage | seconds |
| --- | --- | --- |
| GBM | train+tune | 2,300.4 |
| GBM_fs | train+tune | 2,088.1 |
| GBM_tok | train+tune | 2,249.8 |
| FS | train | 487.0 |
| FS_long | train | 736.9 |
| NN_fs | train | 387.1 |
| NN_fs_long | train | 737.2 |
| B_fs | tune | 65.6 |
| all | predict (own history) | 52.2 |

## Limitations

- HR is the target; nothing here measures aerobic fitness or VO2 max.
- "First recorded" is first in this dataset. Many athletes recorded other runs before, of any
  quality or outside the comparable tier (see `recorded_runs_prior_n` above).
- Genuine-early targets come from more athletes than the long-history cohort, including
  athletes who never reach 10 comparable runs; bins differ in who is in them, so compare
  models within a bin, not bins across athletes.
- One target per athlete per k makes the small bins noisy; intervals reflect that.
- New models: one architecture and one training recipe, three seeds; no architecture search.
- The test set was not used; these are training-split CV estimates.

Runtime: 8 minutes.
