# Experiment 004: is neural representation learning necessary?

Training split only, grouped 5-fold CV (frozen filters v2 (2026-11-07), base commit
`7ea7cc5241e80b38146b977c17802d57d38ff3e7` plus uncommitted Exp 003 and 004 code). **The held-out test set was not loaded.**
The target is heart rate. Better HR prediction is not evidence of VO2 max estimation, and
nothing here estimates VO2 max.

## Question

Given about the same workout-history information as Exp 003's history-conditioned
network, can conventional models match it?

## Results

Athlete-mean MAE in bpm on the same 29,916 targets for every model; 95% intervals from
2000 link-group bootstrap resamples; differences are paired against the NN.

| label | athlete mean mae | ci low | ci high | diff vs NN | diff ci low | diff ci high | share athletes better than NN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Population ridge (Exp 001) | 12.5 | 11.9 | 13 | 5.35 | 4.9 | 5.82 | 0.0181 |
| Static offset (Exp 001) | 8.64 | 8.37 | 8.9 | 1.54 | 1.42 | 1.65 | 0.0701 |
| Time-decayed offset (Exp 002) | 8.54 | 8.28 | 8.8 | 1.44 | 1.32 | 1.56 | 0.0792 |
| Route/pace-aware personal linear (Exp 003 D) | 7.87 | 7.61 | 8.13 | 0.773 | 0.67 | 0.873 | 0.188 |
| A: speed-band history | 7.6 | 7.36 | 7.84 | 0.498 | 0.418 | 0.575 | 0.195 |
| B: kernel history matching | 7.4 | 7.16 | 7.63 | 0.297 | 0.212 | 0.385 | 0.283 |
| GBM, context only (no history HR) | 11.5 | 11 | 12.1 | 4.44 | 3.99 | 4.93 | 0.0271 |
| GBM, NN-matched token features | 7.25 | 7.02 | 7.49 | 0.149 | 0.0894 | 0.208 | 0.403 |
| GBM, tokens + A/B features | 6.99 | 6.76 | 7.22 | -0.113 | -0.177 | -0.0482 | 0.645 |
| NN: Exp 003 history-conditioned network | 7.1 | 6.88 | 7.34 | 0 | 0 | 0 | 0 |
| Exp 003 D, 32 most recent priors | 7.87 | 7.61 | 8.12 | 0.771 | 0.669 | 0.871 | 0.19 |
| A, all window priors | 7.6 | 7.37 | 7.84 | 0.5 | 0.419 | 0.576 | 0.197 |
| B, all window priors | 7.4 | 7.16 | 7.64 | 0.298 | 0.213 | 0.386 | 0.287 |
| B without route weighting | 7.48 | 7.25 | 7.72 | 0.384 | 0.3 | 0.464 | 0.235 |

![MAE by model](figures/mae_by_model.png)

## What the results say

Differences are model minus NN, athlete-mean bpm with paired 95% intervals; negative favours the model.

**Established on the training-split CV (not on the test set):**

1. *Same information, the NN keeps a small edge.* The trees given summaries of the NN's own
   history tokens (GBM_tok) are +0.15 [+0.09, +0.21] bpm worse; 40% of athletes do better with GBM_tok.
2. *With more detailed history, a conventional model wins by a small margin.* GBM, which adds
   A's and B's sample-level matching estimates, is -0.11 [-0.18, -0.05] bpm against the NN and better for
   64% of athletes. Those features carry information the tokens do not (per-sample
   residuals of prior workouts), so this is not a like-for-like architecture test: it shows that
   exposing finer history helps more than the model class. GBM minus GBM_tok is -0.26 [-0.31, -0.21].
3. *Matching by condition beats matching by speed alone.* B minus A -0.20 [-0.24, -0.16]; route
   weighting helps B by -0.09 [-0.12, -0.05]. Neither matching model reaches the NN (A +0.50 [+0.42, +0.57], B +0.30 [+0.21, +0.38]).
4. *Almost all of the gain is personal HR history.* With another athlete's history every model is
   worse than the population ridge (12.45): NN 16.79, GBM 16.20, B 15.63. Trees without any
   history HR (GBM_ctx, 11.54) improve on the ridge only by 0.91.
5. *GBM leans on the matching features.* Replacing only them with another athlete's raises GBM
   to 13.26; replacing the token HR summaries raises it to 7.56, the workload context to 8.22.
   A swap measures how much the model trusts a group when it is inconsistent with the rest,
   not a clean importance.
6. *History beyond the 32 most recent priors adds nothing:* D_32 minus D -0.002 [-0.004, -0.000], A_all minus A
   +0.002 [-0.000, +0.004], B_all minus B +0.001 [-0.001, +0.003].

**Where the NN is strongest.** With one prior workout, GBM's advantage is gone (+0.04 [-0.14, +0.22]),
the NN beats GBM_tok (+0.22 [+0.01, +0.43]), A (+0.64 [+0.29, +0.96]) and B (+0.77 [+0.40, +1.10]). At 2-10 priors no
GBM-vs-NN interval excludes zero. The matching models fail most on new routes (B +1.05 [+0.84, +1.28])
and on samples above the athlete's usual speed (B +1.04 [+0.74, +1.33]), where their cells have
no support and they fall back to the athlete's offset; the NN and the trees do not show that drop
(GBM on new routes -0.11 [-0.26, +0.02], above usual speed -0.33 [-0.51, -0.16]).

**Hypotheses, not tested here (each is falsifiable):**

- *The NN's same-information edge comes from reading tokens jointly rather than as pre-averaged
  summaries.* Prediction: trees given the newest few tokens unaggregated close most of GBM_tok's
  0.15 bpm gap; an NN with mean pooling in place of attention loses most of it.
- *GBM's win is information, not architecture.* Prediction: the NN given the same A/B estimates as
  inputs matches or beats GBM. If it does not, the trees' handling of these features matters.
- *The NN's one-prior advantage is a better population prior learned from many athletes.* Prediction:
  it shrinks when the trees are trained on targets with truly short histories (Exp 005's question).

**Caveats specific to this run.** A's and B's chosen shrinkage was kappa 0.0625 in every fold, the
smallest value of the widened grid, so they may still be slightly under-tuned (they would be
weaker baselines, not stronger). The NN was not retuned. Training costs for folds 2-4 are inflated
because the run was moved to background priority (efficiency cores) partway through fold 2; the
results are unaffected.


## Models and information

| Model | History it reads | Fitted or tuned on |
| --- | --- | --- |
| Static, time-decayed, D | Per-workout residuals of the population ridge; D also per-workout speed, grade, elapsed moments and start location | Ridge on four training folds; D's two settings as tuned in Exp 003 |
| A: speed-band history | Per-sample residuals binned into 24 speed cells of 0.5 km/h, each prior workout counted once, weighted by recency; Gaussian smoothing across speed; shrinkage of each cell toward the athlete's decayed offset | Decay, bandwidth, and shrinkage chosen on the validation fold |
| B: kernel history matching | Per-sample residuals binned into 455 speed x grade x elapsed cells; weighted by recency and same start; smoothed across all three axes (binned Nadaraya-Watson); shrinkage as A | Decay, route weight, three bandwidths, and shrinkage chosen on the validation fold |
| GBM_ctx | Sample inputs plus the NN's history tokens without any HR fields (workload, routes, timing) | Three NN training folds, NN history augmentation; leaves and trees chosen on the validation fold |
| GBM_tok | Sample inputs plus summaries of the NN's history tokens, HR included: the same information as the NN | As GBM_ctx |
| GBM | GBM_tok plus A's and B's estimates and support at this sample, and the decayed offset | As GBM_ctx (A and B settings from the same validation fold) |
| NN | Exp 003's network: sample inputs plus up to 32 history tokens with attention pooling | Exp 003 weights, loaded, not retrained |

Every model sees the same priors: the 32 most recent workouts in the window that ended
before the target started. D, static and decayed use all window priors as in Exp 003; D
restricted to 32 is in the table above. A and B read per-sample residuals of prior
workouts, more detail than the NN's tokens hold; GBM_tok is the information-matched comparison.

Exp 003 reproduction on these targets (largest absolute per-target difference, bpm):

| fold | max abs diff NN | max abs diff D | max abs diff static | max abs diff decay60 | max abs diff population ridge |
| --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 0 | 0 | 0 | 0 | 0 |
| 3 | 0 | 0 | 0 | 0 | 0 |
| 4 | 0 | 0 | 0 | 0 | 0 |

## Paired comparisons

| model | baseline | model mae | baseline mae | difference | ci low | ci high | share athletes better |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Route/pace-aware personal linear (Exp 003 D) | NN: Exp 003 history-conditioned network | 7.87 | 7.1 | 0.773 | 0.67 | 0.873 | 0.188 |
| A: speed-band history | NN: Exp 003 history-conditioned network | 7.6 | 7.1 | 0.498 | 0.418 | 0.575 | 0.195 |
| B: kernel history matching | NN: Exp 003 history-conditioned network | 7.4 | 7.1 | 0.297 | 0.212 | 0.385 | 0.283 |
| GBM, context only (no history HR) | NN: Exp 003 history-conditioned network | 11.5 | 7.1 | 4.44 | 3.99 | 4.93 | 0.0271 |
| GBM, NN-matched token features | NN: Exp 003 history-conditioned network | 7.25 | 7.1 | 0.149 | 0.0894 | 0.208 | 0.403 |
| GBM, tokens + A/B features | NN: Exp 003 history-conditioned network | 6.99 | 7.1 | -0.113 | -0.177 | -0.0482 | 0.645 |
| A: speed-band history | Time-decayed offset (Exp 002) | 7.6 | 8.54 | -0.945 | -1.03 | -0.853 | 0.925 |
| B: kernel history matching | A: speed-band history | 7.4 | 7.6 | -0.201 | -0.244 | -0.159 | 0.742 |
| B: kernel history matching | B without route weighting | 7.4 | 7.48 | -0.0864 | -0.12 | -0.053 | 0.649 |
| B: kernel history matching | Route/pace-aware personal linear (Exp 003 D) | 7.4 | 7.87 | -0.475 | -0.541 | -0.409 | 0.819 |
| GBM, NN-matched token features | GBM, context only (no history HR) | 7.25 | 11.5 | -4.29 | -4.76 | -3.86 | 0.975 |
| GBM, tokens + A/B features | GBM, NN-matched token features | 6.99 | 7.25 | -0.262 | -0.311 | -0.212 | 0.812 |
| GBM, tokens + A/B features | B: kernel history matching | 6.99 | 7.4 | -0.411 | -0.463 | -0.351 | 0.848 |
| GBM, tokens + A/B features | Route/pace-aware personal linear (Exp 003 D) | 6.99 | 7.87 | -0.886 | -0.967 | -0.801 | 0.891 |
| GBM, NN-matched token features | Route/pace-aware personal linear (Exp 003 D) | 7.25 | 7.87 | -0.624 | -0.72 | -0.524 | 0.783 |
| Exp 003 D, 32 most recent priors | Route/pace-aware personal linear (Exp 003 D) | 7.87 | 7.87 | -0.00182 | -0.00362 | -0.000265 | 0.224 |
| A, all window priors | A: speed-band history | 7.6 | 7.6 | 0.00187 | -0.000351 | 0.00421 | 0.219 |
| B, all window priors | B: kernel history matching | 7.4 | 7.4 | 0.000746 | -0.00139 | 0.003 | 0.231 |
| NN: Exp 003 history-conditioned network | NN, another athlete's history | 7.1 | 16.8 | -9.69 | -10.3 | -9.15 | 0.986 |
| GBM, tokens + A/B features | GBM, another athlete's history | 6.99 | 16.2 | -9.21 | -9.73 | -8.71 | 0.993 |
| GBM, NN-matched token features | GBM tok, another athlete's history | 7.25 | 16.1 | -8.85 | -9.38 | -8.34 | 0.991 |
| B: kernel history matching | B, another athlete's history | 7.4 | 15.6 | -8.24 | -8.7 | -7.79 | 0.991 |
| A: speed-band history | A, another athlete's history | 7.6 | 15.5 | -7.89 | -8.35 | -7.46 | 0.991 |
| GBM, context only (no history HR) | GBM ctx, another athlete's history | 11.5 | 14.4 | -2.85 | -3.29 | -2.39 | 0.778 |
| GBM, tokens + A/B features | GBM, context features from another athlete | 6.99 | 8.22 | -1.23 | -1.35 | -1.11 | 0.941 |
| GBM, tokens + A/B features | GBM, token HR features from another athlete | 6.99 | 7.56 | -0.577 | -0.681 | -0.486 | 0.894 |
| GBM, tokens + A/B features | GBM, A/B residual features from another athlete | 6.99 | 13.3 | -6.28 | -6.66 | -5.92 | 0.991 |
| GBM, context only (no history HR) | Population ridge (Exp 001) | 11.5 | 12.5 | -0.91 | -1.2 | -0.606 | 0.683 |

![Paired](figures/paired_vs_nn.png)

## Personalization or context?

| label | athlete mean mae | ci low | ci high |
| --- | --- | --- | --- |
| A, another athlete's history | 15.5 | 15 | 16 |
| B, another athlete's history | 15.6 | 15.2 | 16.1 |
| GBM ctx, another athlete's history | 14.4 | 13.8 | 15 |
| GBM tok, another athlete's history | 16.1 | 15.6 | 16.6 |
| GBM, another athlete's history | 16.2 | 15.7 | 16.7 |
| NN, another athlete's history | 16.8 | 16.2 | 17.4 |
| GBM, context features from another athlete | 8.22 | 7.97 | 8.47 |
| GBM, token HR features from another athlete | 7.56 | 7.32 | 7.82 |
| GBM, A/B residual features from another athlete | 13.3 | 12.8 | 13.7 |

"Another athlete's history" gives each target the full history of a random target from a
different athlete, the same donor for every model. The GBM swap rows replace one feature
group at a time with the donor's, leaving the rest of the athlete's own history in place.

## History amount

Each target's history is cut to its most recent n priors, with n drawn uniformly in the
bin, the same n for every model. Eligible targets all have at least 10 priors, so the
short-history bins are truncations of long histories, not athletes who truly have little history.

| history | model | athlete mean mae | ci low | ci high | diff vs NN | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | static | 9.32 | 8.78 | 9.92 | 1.28 | 0.927 | 1.62 |
| 1 | decay60 | 9.42 | 8.86 | 10 | 1.38 | 1.03 | 1.72 |
| 1 | D | 9.14 | 8.49 | 9.84 | 1.1 | 0.734 | 1.44 |
| 1 | A | 8.68 | 8.09 | 9.31 | 0.64 | 0.295 | 0.96 |
| 1 | B | 8.81 | 8.2 | 9.47 | 0.771 | 0.403 | 1.1 |
| 1 | GBM_ctx | 12.3 | 11.6 | 13.1 | 4.26 | 3.59 | 4.93 |
| 1 | GBM_tok | 8.26 | 7.7 | 8.88 | 0.221 | 0.00662 | 0.425 |
| 1 | GBM | 8.08 | 7.51 | 8.69 | 0.0436 | -0.14 | 0.224 |
| 1 | NN | 8.04 | 7.45 | 8.67 | 0 | 0 | 0 |
| 2-5 | static | 8.45 | 7.95 | 9 | 1.17 | 0.883 | 1.46 |
| 2-5 | decay60 | 8.49 | 7.98 | 9.02 | 1.21 | 0.917 | 1.48 |
| 2-5 | D | 7.98 | 7.45 | 8.53 | 0.695 | 0.391 | 0.974 |
| 2-5 | A | 7.55 | 7.09 | 8.06 | 0.265 | 0.0314 | 0.492 |
| 2-5 | B | 7.52 | 7.04 | 8.04 | 0.237 | -0.0278 | 0.482 |
| 2-5 | GBM_ctx | 11.8 | 11.1 | 12.6 | 4.52 | 3.94 | 5.15 |
| 2-5 | GBM_tok | 7.6 | 7.12 | 8.17 | 0.321 | 0.124 | 0.513 |
| 2-5 | GBM | 7.2 | 6.71 | 7.73 | -0.0866 | -0.256 | 0.0849 |
| 2-5 | NN | 7.28 | 6.77 | 7.87 | 0 | 0 | 0 |
| 6-10 | static | 8.26 | 7.77 | 8.78 | 1.16 | 0.813 | 1.48 |
| 6-10 | decay60 | 8.21 | 7.73 | 8.72 | 1.11 | 0.771 | 1.41 |
| 6-10 | D | 7.65 | 7.14 | 8.16 | 0.548 | 0.196 | 0.87 |
| 6-10 | A | 7.4 | 6.95 | 7.91 | 0.303 | -0.0346 | 0.594 |
| 6-10 | B | 7.27 | 6.81 | 7.79 | 0.173 | -0.199 | 0.506 |
| 6-10 | GBM_ctx | 11.5 | 10.8 | 12.3 | 4.45 | 3.88 | 5.07 |
| 6-10 | GBM_tok | 7.22 | 6.74 | 7.76 | 0.124 | -0.0465 | 0.302 |
| 6-10 | GBM | 6.98 | 6.53 | 7.5 | -0.118 | -0.349 | 0.111 |
| 6-10 | NN | 7.1 | 6.61 | 7.67 | 0 | 0 | 0 |
| all visible (10-32) | static | 8.31 | 7.82 | 8.83 | 1.2 | 0.854 | 1.51 |
| all visible (10-32) | decay60 | 8.21 | 7.73 | 8.72 | 1.1 | 0.777 | 1.41 |
| all visible (10-32) | D | 7.64 | 7.14 | 8.15 | 0.535 | 0.178 | 0.851 |
| all visible (10-32) | A | 7.42 | 6.97 | 7.91 | 0.309 | -0.0264 | 0.598 |
| all visible (10-32) | B | 7.27 | 6.81 | 7.78 | 0.16 | -0.2 | 0.477 |
| all visible (10-32) | GBM_ctx | 11.6 | 10.8 | 12.3 | 4.46 | 3.87 | 5.09 |
| all visible (10-32) | GBM_tok | 7.15 | 6.66 | 7.7 | 0.0386 | -0.127 | 0.213 |
| all visible (10-32) | GBM | 6.94 | 6.48 | 7.47 | -0.168 | -0.402 | 0.056 |
| all visible (10-32) | NN | 7.11 | 6.61 | 7.68 | 0 | 0 | 0 |

![History](figures/history_bins.png)

## Unfamiliar routes and speeds

Route and workout-speed strata use all window priors (Exp 003's descriptors). "Samples
outside the usual speed range" scores only the target's samples whose speed is below the
5th or above the 95th percentile of the athlete's prior time (32 most recent priors), for
targets with at least 5% of their time there.

| by | stratum | targets | athletes | model | athlete mean mae | diff vs NN | diff ci low | diff ci high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| route | familiar route | 26,142 | 438 | static | 8.19 | 1.35 | 1.23 | 1.46 |
| route | familiar route | 26,142 | 438 | D | 7.4 | 0.557 | 0.46 | 0.646 |
| route | familiar route | 26,142 | 438 | A | 7.26 | 0.411 | 0.333 | 0.48 |
| route | familiar route | 26,142 | 438 | B | 7 | 0.149 | 0.0632 | 0.229 |
| route | familiar route | 26,142 | 438 | GBM_tok | 6.96 | 0.111 | 0.0522 | 0.163 |
| route | familiar route | 26,142 | 438 | GBM | 6.69 | -0.159 | -0.22 | -0.102 |
| route | familiar route | 26,142 | 438 | NN | 6.85 | 0 | 0 | 0 |
| route | new route | 3,774 | 396 | static | 10.8 | 2.46 | 2.19 | 2.74 |
| route | new route | 3,774 | 396 | D | 10.1 | 1.83 | 1.6 | 2.08 |
| route | new route | 3,774 | 396 | A | 9.26 | 0.955 | 0.754 | 1.17 |
| route | new route | 3,774 | 396 | B | 9.36 | 1.05 | 0.838 | 1.28 |
| route | new route | 3,774 | 396 | GBM_tok | 8.44 | 0.136 | -0.00421 | 0.28 |
| route | new route | 3,774 | 396 | GBM | 8.19 | -0.112 | -0.256 | 0.0245 |
| route | new route | 3,774 | 396 | NN | 8.3 | 0 | 0 | 0 |
| speed_vs_history | faster than usual | 4,608 | 411 | static | 10.1 | 3.07 | 2.77 | 3.39 |
| speed_vs_history | faster than usual | 4,608 | 411 | D | 8.92 | 1.91 | 1.65 | 2.19 |
| speed_vs_history | faster than usual | 4,608 | 411 | A | 7.94 | 0.931 | 0.737 | 1.15 |
| speed_vs_history | faster than usual | 4,608 | 411 | B | 7.98 | 0.971 | 0.746 | 1.21 |
| speed_vs_history | faster than usual | 4,608 | 411 | GBM_tok | 7.18 | 0.172 | 0.0556 | 0.292 |
| speed_vs_history | faster than usual | 4,608 | 411 | GBM | 6.84 | -0.173 | -0.304 | -0.0447 |
| speed_vs_history | faster than usual | 4,608 | 411 | NN | 7.01 | 0 | 0 | 0 |
| speed_vs_history | slower than usual | 3,857 | 380 | static | 10.7 | 2.37 | 2.08 | 2.65 |
| speed_vs_history | slower than usual | 3,857 | 380 | D | 9.56 | 1.19 | 0.981 | 1.39 |
| speed_vs_history | slower than usual | 3,857 | 380 | A | 9.31 | 0.934 | 0.76 | 1.12 |
| speed_vs_history | slower than usual | 3,857 | 380 | B | 8.91 | 0.535 | 0.372 | 0.7 |
| speed_vs_history | slower than usual | 3,857 | 380 | GBM_tok | 8.5 | 0.123 | 0.0119 | 0.232 |
| speed_vs_history | slower than usual | 3,857 | 380 | GBM | 8.26 | -0.115 | -0.225 | -0.00919 |
| speed_vs_history | slower than usual | 3,857 | 380 | NN | 8.37 | 0 | 0 | 0 |
| speed_vs_history | usual | 21,451 | 437 | static | 8.06 | 1.08 | 0.976 | 1.18 |
| speed_vs_history | usual | 21,451 | 437 | D | 7.44 | 0.465 | 0.364 | 0.563 |
| speed_vs_history | usual | 21,451 | 437 | A | 7.29 | 0.311 | 0.227 | 0.392 |
| speed_vs_history | usual | 21,451 | 437 | B | 7.09 | 0.116 | 0.0167 | 0.211 |
| speed_vs_history | usual | 21,451 | 437 | GBM_tok | 7.1 | 0.123 | 0.0512 | 0.19 |
| speed_vs_history | usual | 21,451 | 437 | GBM | 6.87 | -0.113 | -0.181 | -0.0496 |
| speed_vs_history | usual | 21,451 | 437 | NN | 6.98 | 0 | 0 | 0 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | static | 13.2 | 3.19 | 2.56 | 3.83 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | D | 11.5 | 1.45 | 0.954 | 1.98 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | A | 11.6 | 1.52 | 0.996 | 2.05 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | B | 10.9 | 0.827 | 0.338 | 1.31 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | GBM_tok | 10.1 | 0.102 | -0.144 | 0.337 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | GBM | 9.87 | -0.173 | -0.437 | 0.0664 |
| speed_stratum | 0-9 km/h | 2,221 | 206 | NN | 10 | 0 | 0 | 0 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | static | 9.66 | 1.85 | 1.62 | 2.08 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | D | 8.85 | 1.04 | 0.841 | 1.26 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | A | 8.6 | 0.789 | 0.622 | 0.965 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | B | 8.35 | 0.539 | 0.371 | 0.715 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | GBM_tok | 8.01 | 0.205 | 0.0957 | 0.33 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | GBM | 7.83 | 0.0168 | -0.0933 | 0.138 |
| speed_stratum | 9-11 km/h | 10,053 | 379 | NN | 7.81 | 0 | 0 | 0 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | static | 9.01 | 1.82 | 1.58 | 2.09 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | D | 8.27 | 1.07 | 0.866 | 1.3 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | A | 7.73 | 0.535 | 0.369 | 0.715 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | B | 7.66 | 0.46 | 0.279 | 0.659 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | GBM_tok | 7.25 | 0.0517 | -0.0413 | 0.144 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | GBM | 7.03 | -0.169 | -0.269 | -0.0706 |
| speed_stratum | 11-13 km/h | 13,264 | 368 | NN | 7.2 | 0 | 0 | 0 |
| speed_stratum | >=13 km/h | 4,378 | 239 | static | 12.2 | 4.17 | 3.45 | 4.86 |
| speed_stratum | >=13 km/h | 4,378 | 239 | D | 10.8 | 2.72 | 2.04 | 3.36 |
| speed_stratum | >=13 km/h | 4,378 | 239 | A | 9.33 | 1.25 | 0.615 | 1.87 |
| speed_stratum | >=13 km/h | 4,378 | 239 | B | 9.58 | 1.5 | 0.829 | 2.16 |
| speed_stratum | >=13 km/h | 4,378 | 239 | GBM_tok | 7.97 | -0.107 | -0.436 | 0.163 |
| speed_stratum | >=13 km/h | 4,378 | 239 | GBM | 7.71 | -0.375 | -0.766 | -0.0562 |
| speed_stratum | >=13 km/h | 4,378 | 239 | NN | 8.08 | 0 | 0 | 0 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | static | 13 | 1.17 | 0.931 | 1.43 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | D | 13.2 | 1.39 | 1.03 | 1.73 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | A | 12.2 | 0.395 | 0.134 | 0.649 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | B | 12 | 0.168 | -0.109 | 0.446 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | GBM_tok | 11.6 | -0.204 | -0.376 | -0.0414 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | GBM | 11.3 | -0.479 | -0.668 | -0.302 |
| samples outside usual speed range | below usual (those samples only) | 7,429 | 347 | NN | 11.8 | 0 | 0 | 0 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | static | 10.9 | 4.52 | 4.1 | 4.95 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | D | 9.28 | 2.86 | 2.48 | 3.23 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | A | 7.22 | 0.812 | 0.555 | 1.07 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | B | 7.45 | 1.04 | 0.745 | 1.33 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | GBM_tok | 6.58 | 0.163 | 0.00115 | 0.337 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | GBM | 6.09 | -0.326 | -0.505 | -0.158 |
| samples outside usual speed range | above usual (those samples only) | 5,013 | 406 | NN | 6.41 | 0 | 0 | 0 |

![Strata](figures/strata.png)

## Tuning

A and B, five best settings by mean validation MAE over folds:

| model | decay days | route weight | bandwidths | kappa | val athlete mae |
| --- | --- | --- | --- | --- | --- |
| A | 60 | 1 | (1.0, 0.0, 0.0) | 0.0625 | 7.6 |
| A | 60 | 1 | (1.0, 0.0, 0.0) | 0.125 | 7.62 |
| A | 30 | 1 | (1.0, 0.0, 0.0) | 0.0625 | 7.63 |
| A | 120 | 1 | (1.0, 0.0, 0.0) | 0.0625 | 7.64 |
| A | 60 | 1 | (0.5, 0.0, 0.0) | 0.0625 | 7.65 |
| B | 60 | 10 | (0.5, 1.0, 1.5) | 0.0625 | 7.39 |
| B | 60 | 3 | (0.5, 1.0, 1.5) | 0.0625 | 7.39 |
| B | 60 | 10 | (0.5, 0.0, 1.5) | 0.0625 | 7.4 |
| B | 60 | 3 | (0.5, 0.0, 1.5) | 0.0625 | 7.4 |
| B | 120 | 10 | (0.5, 1.0, 1.5) | 0.0625 | 7.42 |

Chosen per fold, and tree models:

| fold | val fold | targets | athletes | gbm train rows | gbm train workouts | A params | B params | B noroute params | GBM ctx leaves | GBM tok leaves | GBM leaves | GBM ctx trees | GBM tok trees | GBM trees | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 1 | 6,695 | 89 | 1,383,349 | 21,619 | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (1.0, 0.0, 0.0), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 10.0, 'bandwidths': (0.5, 0.0, 1.5), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 127 | 31 | 31 | 60 | 780 | 260 | 1,747.6 |
| 1 | 2 | 6,366 | 89 | 1,470,615 | 22,983 | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (1.0, 0.0, 0.0), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 3.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | {'decay_days': 120.0, 'route_weight': 1.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 127 | 31 | 31 | 260 | 700 | 480 | 1,803.9 |
| 2 | 3 | 5,562 | 88 | 1,486,677 | 23,233 | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (1.0, 0.0, 0.0), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 10.0, 'bandwidths': (0.5, 0.0, 1.5), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 31 | 31 | 127 | 340 | 980 | 240 | 6,606.8 |
| 3 | 4 | 6,187 | 88 | 1,505,330 | 23,525 | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (1.0, 0.0, 0.0), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 10.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 31 | 127 | 31 | 120 | 280 | 340 | 8,192.5 |
| 4 | 0 | 5,106 | 88 | 1,463,061 | 22,865 | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (1.0, 0.0, 0.0), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 10.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | {'decay_days': 60.0, 'route_weight': 1.0, 'bandwidths': (0.5, 1.0, 1.5), 'kappa': 0.0625} | 31 | 127 | 31 | 140 | 380 | 700 | 8,896.7 |

Tree models, best validation MAE per leaf setting (mean over folds):

| model | max leaf nodes | val athlete mae |
| --- | --- | --- |
| GBM | 31 | 6.85 |
| GBM | 127 | 6.89 |
| GBM_ctx | 31 | 11 |
| GBM_ctx | 127 | 11 |
| GBM_tok | 31 | 7.1 |
| GBM_tok | 127 | 7.09 |

**Decision recorded.** A one-fold debug run (fold 0, before any full run) chose settings
at the edges of the first grids: shrinkage kappa 0.25 (smallest) for A and B, B's
smallest speed and largest grade and elapsed bandwidths, and all 500 trees for GBM_tok. An
edge optimum suggests an under-tuned baseline, the same rule that widened Exp 003's D grid,
so before the full run the grids were widened to kappa [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0], A speed bandwidths
[0.0, 0.5, 1.0, 2.0, 4.0], B bandwidths speed [0.0, 0.25, 0.5, 1.0, 2.0], grade [0.0, 1.0, 2.0],
elapsed [0.5, 1.5, 3.0], and up to 1000 trees. Choices still use only the validation
fold. Fold 0's outer-fold results had been seen when this was decided, so this is
disclosed as a researcher degree of freedom. The NN was not retuned at all, which favours
the conventional models.

## Cost and complexity

| model | fitted per fold | global parameters |
| --- | --- | --- |
| D | 4x4 linear system per target; 2 settings tuned in Exp 003 | 2 |
| A | 24 speed cells per target; 3 settings tuned | 3 |
| B | 455 cells per target; 6 settings tuned | 6 |
| GBM_ctx | trees: 60-340, leaves [31, 127]; 24 features | 11,848 |
| GBM_tok | trees: 280-980, leaves [31, 127]; 34 features | 32,016 |
| GBM | trees: 240-700, leaves [31, 127]; 39 features | 17,132 |
| NN | 8,244 weights; trained in Exp 003 (2 min over 5 folds, CPU) | 8,244 |

Wall-clock seconds summed over folds (CPU, this machine; NN training from Exp 003's logs):

| model | stage | seconds | samples |
| --- | --- | --- | --- |
| A | predict | 4.36 | 14,256,379 |
| A | tune | 59.8 | 0 |
| B | predict | 9.64 | 14,256,379 |
| B | tune | 2,339.1 | 0 |
| D | predict | 27 | 14,256,379 |
| GBM | train+tune | 7,995.1 | 7,309,032 |
| GBM (all variants) | features+predict | 556.3 | 14,256,379 |
| GBM_ctx | train+tune | 5,445.1 | 7,309,032 |
| GBM_tok | train+tune | 7,444.3 | 7,309,032 |
| NN | predict | 6.07 | 14,256,379 |

## Failure cases

| group | targets | athletes | mean GBM minus NN | share new route | share unusual speed | median prior workouts | median days since last | median target speed kmh | mean NN mae | mean GBM mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all targets | 29,916 | 442 | -0.143 | 0.126 | 0.283 | 29 | 3.02 | 11.4 | 6.84 | 6.69 |
| GBM worse than NN by >5 bpm | 248 | 116 | 7.19 | 0.214 | 0.452 | 24 | 3.88 | 11.1 | 8.53 | 15.7 |
| NN worse than GBM by >5 bpm | 261 | 111 | -7.63 | 0.241 | 0.525 | 22 | 2.91 | 11.2 | 19.5 | 11.9 |

| model | targets mae over 25 | targets mae over 15 |
| --- | --- | --- |
| population_ridge | 2,002 | 8,364 |
| static | 461 | 2,786 |
| decay60 | 434 | 2,610 |
| D | 367 | 2,001 |
| A | 345 | 1,624 |
| B | 341 | 1,592 |
| GBM_ctx | 1,441 | 6,612 |
| GBM_tok | 311 | 1,373 |
| GBM | 301 | 1,253 |
| NN | 339 | 1,333 |

## Limitations

- HR is the target; nothing here measures or validates aerobic fitness.
- Short-history bins truncate long histories; athletes who really have few workouts may differ.
- The NN was not retrained, so its numbers carry Exp 003's single architecture and
  training budget; the conventional models got small, pre-declared tuning grids.
- The tree models were tuned on the same validation fold that chose A's and B's settings.
- The usual-speed range and route descriptors are coarse proxies; weather and effort are unknown.

Runtime: 455 minutes.
