# Experiment 007: choosing the model for the test set

Training-split cross-validation only; the held-out test set was not read. Frozen filters
v2 (2026-11-07), commit `bd7fe40e26f06a20d53be111c8b66c446efcd58b`. The target is heart rate; nothing
here measures fitness or VO2 max.

## Question and rule

Which single model goes to the held-out test set? 22 candidates were fixed in
`configs/exp007.json` before any result: GBM over a leaves x min_samples_leaf grid, and
Exp 006's MLP_feat and NN_res over a hidden-width x training-length grid, each network as a
single seed (mean of three seeds) and as a three-seed ensemble.

Pre-registered rule: lowest athlete-mean HR MAE on the frozen v2 **validation** targets,
pooled over the five splits; among candidates within 0.02 bpm of the lowest,
the simplest (single before ensemble; GBM, MLP_feat, NN_res; smaller capacity; more
regularized or shorter training). Outer-fold scores played no part in the choice.

## Choice

**Chosen: `MLP_feat_h64_short_ens`** (validation score 6.801 bpm; lowest was `NN_res_h256_long_ens` at
6.781; 6 candidates within the margin).

The chosen candidate is 0.0199 bpm from the lowest, against a margin of 0.02.
With a margin just below that distance the rule would have chosen `MLP_feat_h64_long_ens` instead;
outer-fold scores of the two: 6.818 and 6.813 bpm.

![Selection](figures/selection.png)

| Candidate | Validation | minus best | Within margin | Outer v2 (reported only) |
| --- | --- | --- | --- | --- |
| NN_res_h256_long_ens | 6.781 | +0.000 | yes | 6.788 |
| MLP_feat_h256_long_ens | 6.787 | +0.006 | yes | 6.817 |
| MLP_feat_h256_short_ens | 6.788 | +0.007 | yes | 6.822 |
| MLP_feat_h64_long_ens | 6.790 | +0.009 | yes | 6.813 |
| NN_res_h256_short_ens | 6.798 | +0.017 | yes | 6.822 |
| MLP_feat_h64_short_ens **(chosen)** | 6.801 | +0.020 | yes | 6.818 |
| NN_res_h64_long_ens | 6.808 | +0.026 |  | 6.822 |
| MLP_feat_h64_long | 6.812 | +0.030 |  | 6.836 |
| MLP_feat_h256_long | 6.817 | +0.036 |  | 6.848 |
| MLP_feat_h256_short | 6.817 | +0.036 |  | 6.851 |
| MLP_feat_h64_short | 6.819 | +0.038 |  | 6.837 |
| NN_res_h256_long | 6.824 | +0.043 |  | 6.834 |
| NN_res_h256_short | 6.844 | +0.062 |  | 6.866 |
| NN_res_h64_long | 6.849 | +0.068 |  | 6.865 |
| NN_res_h64_short_ens | 6.864 | +0.083 |  | 6.884 |
| NN_res_h64_short | 6.902 | +0.121 |  | 6.924 |
| GBM_l31_m400 | 6.951 | +0.170 |  | 6.973 |
| GBM_l15_m100 | 6.956 | +0.174 |  | 6.964 |
| GBM_l15_m400 | 6.962 | +0.181 |  | 6.968 |
| GBM_l31_m100 | 6.966 | +0.185 |  | 6.985 |
| GBM_l63_m400 | 6.977 | +0.196 |  | 7.011 |
| GBM_l63_m100 | 6.990 | +0.208 |  | 6.981 |

## How good is it (training-split CV; the test set decides)

Paired differences in athlete-mean bpm on the outer folds, 95% link-group bootstrap; below 0
favours the first model. Frozen v2 targets: 29,916 runs, 442 athletes.

| Comparison | Difference [95% CI] |
| --- | --- |
| Chosen model against Exp 004's GBM (MLP_feat_h64_short_ens − GBM_exp004) | -0.168 [-0.210, -0.130] |
| Selection procedure (per-split choice) against Exp 004's GBM (procedure − GBM_exp004) | -0.166 [-0.210, -0.124] |
| Chosen model against MLP_feat (Exp 006) (MLP_feat_h64_short_ens − MLP_feat_h64_short) | -0.018 [-0.021, -0.017] |
| Chosen model against NN_res (Exp 006) (MLP_feat_h64_short_ens − NN_res_h64_short) | -0.106 [-0.136, -0.076] |

The chosen model's outer-fold score is slightly optimistic: every athlete's outer targets
were validation targets in another split, and the choice pooled those. The per-split
procedure (choose on that split's validation fold only, score on its outer fold) has no such
overlap; it scored 6.821 bpm against 6.987 for Exp 004's GBM.

### Per split

| split | chosen | lowest | chosen_val | chosen_outer | reference_outer |
| --- | --- | --- | --- | --- | --- |
| 0 | NN_res_h256_long_ens | NN_res_h256_long_ens | 6.870 | 6.721 | 6.850 |
| 1 | MLP_feat_h64_long_ens | NN_res_h256_long_ens | 6.800 | 6.927 | 7.096 |
| 2 | MLP_feat_h256_short_ens | MLP_feat_h256_short_ens | 6.674 | 6.795 | 7.028 |
| 3 | MLP_feat_h64_long | MLP_feat_h64_long_ens | 6.861 | 6.807 | 6.955 |
| 4 | NN_res_h256_short_ens | NN_res_h256_short_ens | 6.674 | 6.854 | 7.004 |

### Per fold (outer, chosen − Exp 004's GBM)

| fold | chosen_minus_reference |
| --- | --- |
| 0 | -0.148 |
| 1 | -0.164 |
| 2 | -0.197 |
| 3 | -0.164 |
| 4 | -0.169 |

## Early-history cohort (Exp 005, e5-v1), chosen − Exp 004's GBM

| Prior runs | Targets | Athletes | Chosen | GBM | Difference [95% CI] |
| --- | --- | --- | --- | --- | --- |
| 1 | 515 | 515 | 7.45 | 7.59 | -0.146 [-0.277, -0.014] |
| 2-3 | 943 | 503 | 7.11 | 7.35 | -0.244 [-0.334, -0.156] |
| 4-5 | 837 | 441 | 6.87 | 7.04 | -0.170 [-0.247, -0.092] |
| 6-10 | 1733 | 384 | 6.82 | 7.00 | -0.174 [-0.237, -0.114] |
| >10 | 3954 | 429 | 6.82 | 6.95 | -0.131 [-0.168, -0.092] |
| 1-3 | 1458 | 556 | 7.26 | 7.47 | -0.203 [-0.283, -0.124] |
| all | 7982 | 580 | 7.04 | 7.20 | -0.158 [-0.205, -0.110] |

## Outside the athlete's usual speed range, chosen − Exp 004's GBM

| Stratum | Targets | Difference [95% CI] |
| --- | --- | --- |
| below_usual | 21626 | -0.107 [-0.188, -0.033] |
| above_usual | 8223 | -0.045 [-0.137, +0.060] |

## Stopping points of the chosen recipe (for Exp 008)

Early-stopped epochs per split: split 0: 8, split 1: 10, split 2: 7, split 3: 7, split 4: 11 (median 8,
cap 30; 0 of 15 fits stopped at the cap). Exp 008 must fix how the final model
is trained on all five folds before it opens the test set.

## Reproduction, cost and size

Hidden 64 with short training is Exp 006's recipe and seeds, and the reference trees are
Exp 004's GBM; largest per-target difference of either from Exp 006: 0.0e+00 bpm.

The grid's 31-leaf, min_samples_leaf 100 trees are Exp 004's setting but are not bit-identical
to Exp 004's trees: the grid trains on the residual target rounded to float32 (as MLP_feat
does), Exp 004 on float64. Largest per-target difference from the reference, per split:
1.6e-06, 2.8e+00, n/a (Exp 004 chose 127 leaves), 1.3e-06, 2.5e+00 bpm. Where it is large, the rounding
moved the early-stopping point on a nearly flat validation curve (split 1: 600 trees against Exp 004's 480; split 4: 460 trees against Exp 004's 700). The reference
in every comparison is Exp 004's own saved trees.

Seconds summed over folds. Recipes loaded from a cache show their load time, not training time;
in the reported run fold 0's models came from a fold-0 debug run of the same code (56 min),
which logged costs and stopping points only, no scores.

| model | stage | seconds |
| --- | --- | --- |
| GBM | features | 15.361 |
| GBM_l15_m100 | loaded from cache | 0.000 |
| GBM_l15_m100 | train+tune | 813.783 |
| GBM_l15_m400 | loaded from cache | 0.000 |
| GBM_l15_m400 | train+tune | 829.003 |
| GBM_l31_m100 | loaded from cache | 0.000 |
| GBM_l31_m100 | train+tune | 808.057 |
| GBM_l31_m400 | loaded from cache | 0.000 |
| GBM_l31_m400 | train+tune | 813.302 |
| GBM_l63_m100 | loaded from cache | 0.000 |
| GBM_l63_m100 | train+tune | 871.867 |
| GBM_l63_m400 | loaded from cache | 0.000 |
| GBM_l63_m400 | train+tune | 863.994 |
| MLP_feat_h256_long | loaded from cache | 0.000 |
| MLP_feat_h256_long | train | 1750.249 |
| MLP_feat_h256_short | loaded from cache | 0.000 |
| MLP_feat_h256_short | train | 1241.424 |
| MLP_feat_h64_long | loaded from cache | 0.000 |
| MLP_feat_h64_long | train | 781.614 |
| MLP_feat_h64_short | loaded from Exp 006 | 0.004 |
| MLP_feat_h64_short | loaded from cache | 0.000 |
| NN_res | features | 22.239 |
| NN_res_h256_long | loaded from cache | 0.000 |
| NN_res_h256_long | train | 2313.236 |
| NN_res_h256_short | loaded from cache | 0.000 |
| NN_res_h256_short | train | 1720.311 |
| NN_res_h64_long | loaded from cache | 0.000 |
| NN_res_h64_long | train | 852.445 |
| NN_res_h64_short | loaded from Exp 006 | 0.002 |
| NN_res_h64_short | loaded from cache | 0.000 |
| all | predict (e5) | 165.509 |
| all | predict (v2) | 510.117 |
| all | predict (validation) | 449.212 |

| recipe | parameters |
| --- | --- |
| MLP_feat_h64_short | 8195 |
| MLP_feat_h64_long | 8195 |
| MLP_feat_h256_short | 81923 |
| MLP_feat_h256_long | 81923 |
| NN_res_h64_short | 8564 |
| NN_res_h64_long | 8564 |
| NN_res_h256_short | 76724 |
| NN_res_h256_long | 76724 |

## Limitations

- The grids are small (capacity and training length only); learning rate, depth and
  feature sets were not searched.
- Early stopping and the choice use the same validation targets, for every candidate alike.
- The outer-fold scores of the chosen model carry a small selection optimism (see above).
- No test-set evaluation; Exp 008 opens it once. Nothing here measures fitness or VO2 max.

Run: `python -m fitrec.hr.exp007 --config configs/exp007.json` (249 min). Rebuild this report
from saved tables with `--render-only`.
