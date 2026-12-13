# Experiment 006: is the trees' advantage information or architecture?

Training-split cross-validation only; the held-out test set was not read. Frozen filters
v2 (2026-11-07), base commit `8c4b45f3b311eac4198c7a8f4638515e94af871f` plus the uncommitted Exp 006 code.
The target is heart rate. Better HR prediction is not evidence of VO2 max estimation, and
nothing here measures fitness.

## Question

Exp 004's best trees (GBM) beat Exp 003's network by about 0.1 bpm, and Exp 005's few-shot
networks never caught them. The trees see five per-sample inputs the network does not: the
time-decayed personal offset and the speed-matched estimates (with support) of Models A and
B. Is the gap that information, or the learner?

- **NN_fixed**: Exp 003's network retrained on the trees' training workouts with the trees'
  own fixed history augmentation (3 seeds).
- **NN_res**: NN_fixed plus the five inputs, standardized on the training folds (3 seeds).
- **MLP_feat**: a plain MLP on the trees' exact feature matrix, samples and weights (3 seeds).
- Trees and NN are loaded, not retrained. Largest per-target difference from the Exp 004
  and Exp 005 results they come from: 0.0e+00 bpm.

Pre-registered in `configs/exp006.json` before any result: H1 holds if NN_res − NN_fixed
lies below 0; H2 (the gap is information) holds if H1 holds and NN_res − GBM includes or
lies below 0.

## Result

**H1 supported; H2 supported.**
With the matching inputs, the network **beats the trees**.
Frozen v2 targets: 29,916 runs, 442 athletes. Differences are paired, athlete-mean bpm
with 95% link-group bootstrap intervals; below 0 favours the first model.

| Comparison | Difference [95% CI] | Athletes better |
| --- | --- | --- |
| H1: information helps the network (NN_res − NN_fixed) | -0.170 [-0.217, -0.125] | 77% |
| H2: network with the information against the trees (NN_res − GBM) | -0.062 [-0.104, -0.022] | 62% |
| Learner with identical inputs and samples (MLP_feat − GBM) | -0.150 [-0.190, -0.112] | 75% |
| Training regime (trees' fixed augmentation) against Exp 003 (NN_fixed − NN) | -0.005 [-0.028, +0.018] | 50% |
| Exp 004's gap, reproduced (NN − GBM) | +0.113 [+0.049, +0.180] | 36% |
| NN_res seed ensemble against the trees (NN_res_ens − GBM) | -0.102 [-0.144, -0.061] | 67% |
| MLP_feat seed ensemble against the trees (MLP_feat_ens − GBM) | -0.168 [-0.210, -0.130] | 77% |

![Comparisons](figures/comparisons.png)

| Model | Athlete-mean MAE [95% CI] | minus GBM [95% CI] |
| --- | --- | --- |
| Population ridge (no history) | 12.452 [11.95, 12.97] | +5.465 [+5.016, +5.926] |
| Static offset (Exp 001) | 8.636 [8.40, 8.90] | +1.650 [+1.534, +1.762] |
| B: kernel matching (Exp 004) | 7.397 [7.18, 7.64] | +0.411 [+0.356, +0.467] |
| GBM, NN-matched tokens (Exp 004) | 7.249 [7.03, 7.49] | +0.262 [+0.216, +0.310] |
| GBM, tokens + matching inputs (Exp 004) | 6.987 [6.78, 7.22] | +0.000 [+0.000, +0.000] |
| GBM trained for few shots (Exp 005) | 7.005 [6.79, 7.24] | +0.019 [-0.011, +0.048] |
| NN (Exp 003, loaded) | 7.100 [6.88, 7.34] | +0.113 [+0.049, +0.180] |
| NN retrained, trees' augmentation (3 seeds) | 7.094 [6.88, 7.33] | +0.108 [+0.044, +0.172] |
| NN_fixed + the 5 matching inputs (3 seeds) | 6.924 [6.72, 7.16] | -0.062 [-0.104, -0.022] |
| MLP on GBM's exact features (3 seeds) | 6.837 [6.63, 7.07] | -0.150 [-0.190, -0.112] |
| NN_fixed, 3-seed ensemble | 7.060 [6.84, 7.30] | +0.073 [+0.010, +0.138] |
| NN_res, 3-seed ensemble | 6.884 [6.68, 7.12] | -0.102 [-0.144, -0.061] |
| MLP_feat, 3-seed ensemble | 6.818 [6.61, 7.05] | -0.168 [-0.210, -0.130] |

## What this shows (training-split CV)

- **The information.** Adding the five inputs changes the network by -0.170 [-0.217, -0.125] bpm
  (NN_res − NN_fixed).
- **Against the trees.** NN_res − GBM is -0.062 [-0.104, -0.022] bpm. Exp 004's gap, reproduced here, is
  +0.113 [+0.049, +0.180] (NN − GBM).
- **The learner, with identical inputs and samples.** MLP_feat − GBM is -0.150 [-0.190, -0.112] bpm.
- **The training regime alone.** NN_fixed − NN (Exp 003) is -0.005 [-0.028, +0.018] bpm.

### Seeds (each against GBM)

| Model | Seed | Difference [95% CI] |
| --- | --- | --- |
| NN_fixed | 61 | +0.096 [+0.031, +0.162] |
| NN_fixed | 62 | +0.118 [+0.055, +0.179] |
| NN_fixed | 63 | +0.110 [+0.043, +0.180] |
| NN_res | 61 | -0.038 [-0.085, +0.005] |
| NN_res | 62 | -0.083 [-0.125, -0.042] |
| NN_res | 63 | -0.066 [-0.114, -0.020] |
| MLP_feat | 61 | -0.157 [-0.199, -0.118] |
| MLP_feat | 62 | -0.135 [-0.172, -0.099] |
| MLP_feat | 63 | -0.157 [-0.201, -0.118] |

### Per fold (athlete-mean differences)

| fold | NN_res_minus_NN_fixed | NN_res_minus_GBM | MLP_feat_minus_GBM | NN_fixed_minus_NN | NN_minus_GBM |
| --- | --- | --- | --- | --- | --- |
| 0 | -0.199 | -0.034 | -0.131 | -0.016 | 0.181 |
| 1 | -0.142 | -0.097 | -0.144 | -0.018 | 0.063 |
| 2 | -0.195 | -0.066 | -0.182 | -0.010 | 0.139 |
| 3 | -0.171 | -0.081 | -0.144 | 0.064 | 0.027 |
| 4 | -0.143 | -0.034 | -0.149 | -0.047 | 0.156 |

## Early-history cohort (Exp 005, e5-v1)

Athlete-mean MAE (bpm) by number of prior recorded comparable runs. Strongest conventional
model on 1-3 prior runs: GBM_fs.

| Bin | static | GBM | GBM_fs | NN | NN_fixed | NN_res | MLP_feat |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 9.27 | 7.59 | 7.61 | 7.80 | 7.81 | 7.67 | 7.48 |
| 2-3 | 8.90 | 7.35 | 7.32 | 7.40 | 7.36 | 7.25 | 7.13 |
| 4-5 | 8.42 | 7.04 | 7.04 | 7.18 | 7.16 | 7.04 | 6.89 |
| 6-10 | 8.44 | 7.00 | 7.07 | 7.15 | 7.18 | 6.93 | 6.84 |
| >10 | 8.62 | 6.95 | 6.98 | 7.10 | 7.11 | 6.91 | 6.84 |
| 1-3 | 9.11 | 7.47 | 7.45 | 7.59 | 7.57 | 7.44 | 7.29 |

On 1-3 prior runs: NN_res − GBM_fs -0.012 [-0.106, +0.073], MLP_feat − GBM_fs -0.160 [-0.251, -0.078], NN_fixed − GBM_fs +0.122 [+0.021, +0.218].

![Early history](figures/early_history.png)

## Controls (athlete-mean MAE; population ridge for reference)

| Cohort | History | GBM | NN | NN_fixed | NN_res | MLP_feat |
| --- | --- | --- | --- | --- | --- | --- |
| v2 | own history | 6.99 | 7.10 | 7.09 | 6.92 | 6.84 |
| e5 1-3 | own history | 7.47 | 7.59 | 7.57 | 7.44 | 7.29 |
| v2 | no history | 12.43 | 12.48 | 12.48 | 12.52 | 12.45 |
| e5 1-3 | no history | 12.78 | 12.95 | 12.90 | 12.94 | 12.77 |
| v2 | another athlete's history | 16.20 | 16.79 | 16.58 | 16.56 | 16.39 |
| e5 1-3 | another athlete's history | 15.98 | 16.73 | 16.54 | 16.24 | 16.12 |
| v2 | own history, matching inputs from another athlete | 13.26 | 7.10 | 7.09 | 11.91 | 11.54 |
| e5 1-3 | own history, matching inputs from another athlete | 12.86 | 7.59 | 7.57 | 11.45 | 11.05 |

## Outside the athlete's usual speed range (minus GBM, on those samples)

| Cohort | Stratum | Model | Difference [95% CI] |
| --- | --- | --- | --- |
| v2 | below_usual | NN | +0.620 [+0.481, +0.779] |
| v2 | below_usual | NN_fixed | +0.528 [+0.419, +0.649] |
| v2 | below_usual | NN_res | -0.032 [-0.133, +0.052] |
| v2 | below_usual | MLP_feat | -0.107 [-0.189, -0.035] |
| v2 | above_usual | NN | +0.168 [-0.053, +0.355] |
| v2 | above_usual | NN_fixed | +0.124 [-0.092, +0.306] |
| v2 | above_usual | NN_res | -0.073 [-0.160, +0.017] |
| v2 | above_usual | MLP_feat | -0.045 [-0.139, +0.067] |
| e5 1-3 | below_usual | NN | +0.412 [+0.199, +0.650] |
| e5 1-3 | below_usual | NN_fixed | +0.230 [+0.014, +0.456] |
| e5 1-3 | below_usual | NN_res | -0.040 [-0.212, +0.129] |
| e5 1-3 | below_usual | MLP_feat | -0.228 [-0.396, -0.058] |
| e5 1-3 | above_usual | NN | +0.390 [+0.148, +0.636] |
| e5 1-3 | above_usual | NN_fixed | +0.211 [-0.014, +0.437] |
| e5 1-3 | above_usual | NN_res | +0.150 [-0.047, +0.335] |
| e5 1-3 | above_usual | MLP_feat | -0.110 [-0.277, +0.056] |

## Cost and size

Seconds summed over folds. Networks a run loads from its cache show 0 s; in the reported run fold 0's networks came from a fold-0 debug run of the same code, so their training time is not in this table.

| model | stage | seconds |
| --- | --- | --- |
| MLP_feat | features | 38.580 |
| MLP_feat | loaded from cache | 0.000 |
| MLP_feat | train | 595.746 |
| NN_fixed | loaded from cache | 0.000 |
| NN_fixed | train | 479.791 |
| NN_res | features | 26.460 |
| NN_res | loaded from cache | 0.000 |
| NN_res | train | 480.155 |
| all | predict (e5) | 137.914 |
| all | predict (v2) | 471.899 |

| model | parameters |
| --- | --- |
| NN_fixed | 8244 |
| NN_res | 8564 |
| MLP_feat | 8195 |
| NN | 8244 |

Mean training epochs per seed: NN_fixed 21.3, NN_res 22.7, MLP_feat 11.4.

## Limitations

- One architecture per question, no architecture search; three seeds per new network.
- NN_fixed and NN_res use one fixed history augmentation draw (the trees'), not Exp 003's
  fresh draw every epoch, so they are compared with each other first and with Exp 003's
  network only as a secondary check.
- The five inputs come from Exp 004's matching models, tuned on validation folds; they are
  causal (earlier workouts only) but they are themselves fitted models.
- No test-set evaluation. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp006 --config configs/exp006.json` (39 min). Rebuild this report
from saved tables with `--render-only`.
