"""Demonstration: personalised heart-rate prediction for one workout (development fold 0).

THIS IS A DEVELOPMENT-FOLD DEMONSTRATION. It uses only the training split, with CV fold 0
standing in for unseen athletes, exactly as Exp 008's dry run did. It never reads the
held-out test set, never trains or retrains a neural network, and never writes into
data/experiments/ or reports/experiments/.

What it does
------------
1. Rebuilds the dry run's fold-0 setup with the repository's own code (`fitrec.hr`).
   This *does* fit things, deterministically, on the original training folds:
     - two ridge regressions (the population baselines): fit3 on folds 2-4, fit4 on
       folds 1-4. They are refitted because they were never saved; it takes seconds.
     - the MLP input scaling (`FeaturePrep`: per-feature mean and standard deviation),
       fitted on the same seeded sample draw of folds 2-4 that Exp 007's `Grid` used.
       The checkpoint stores only network weights, not this scaling.
   No neural-network weights are fitted: the three MLPs are loaded read-only from
   data/experiments/exp008_dryrun/cache/nets_fold0.pt.
2. Picks one fold-0 target workout with a fixed seed (or `--workout-id`).
3. Predicts heart rate per sample:
     baseline       = fit4 ridge (the pre-registered "population ridge")
     personalised   = fit3 ridge + mean of the three MLPs' predicted residuals
4. Prints the workout's MAE for fit4, fit3 and the personalised model, and checks
   fit4 and personalised against the values the dry run saved for this workout.
5. Plots actual, baseline and personalised heart rate against elapsed time.

Run from the repository root (under a minute: the fold's data and features are rebuilt,
but nothing is trained):

    .venv/bin/python scripts/demo_inference.py
    .venv/bin/python scripts/demo_inference.py --workout-id 123456789
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fitrec.config import EligibilityConfig
from fitrec.hr.boosting import VARIANTS, SampleBlock
from fitrec.hr.exp003 import FoldContext
from fitrec.hr.exp003 import load_config as load_exp003_config
from fitrec.hr.exp004 import Boosted, View, augmented_mask
from fitrec.hr.exp004 import load_config as load_exp004_config
from fitrec.hr.exp006 import FeaturePrep
from fitrec.hr.exp008 import CHOSEN, load_config as load_exp008_config, modal_params
from fitrec.hr.exp005 import build_shared
from fitrec.hr.experiment import Exp001Config
from fitrec.hr.nets import SampleModel, predict_samples

log = logging.getLogger("demo_inference")

FOLD = 0                 # development fold 0: the dry run's stand-in for the test set
DEMO_SEED = 0            # fixed seed for choosing the workout (not chosen by how well it does)
CHECKPOINT = Path("data/experiments/exp008_dryrun/cache/nets_fold0.pt")
SAVED_METRICS = Path("data/experiments/exp008_dryrun/target_metrics_v2.parquet")
PROTECTED = (Path("data/experiments"), Path("reports/experiments"))  # never written to
TOLERANCE_BPM = 1e-3     # allowed gap between our MAE and the dry run's saved MAE

# Plot colours: ink greys plus one accent for the personalised prediction.
INK, INK_MUTED, ACCENT = "#1d1d1f", "#6e6e73", "#0a84ff"


# 1. Settings ------------------------------------------------------------------------

def load_settings():
    """The configs Exp 008's dry run used, read from the committed config files."""
    cfg8 = load_exp008_config(Path("configs/exp008.json"))
    cfg3 = load_exp003_config(Path(cfg8.exp003_config))
    cfg4 = load_exp004_config(Path(cfg8.exp004_config))
    # Matching settings A and B: the most common of Exp 004's tuned values, as in Exp 008.
    params = modal_params(pd.read_csv("reports/experiments/exp004/tables/fold_info.csv"))
    return cfg8, cfg3, cfg4, params


# 2. Data and fold context -------------------------------------------------------------

def build_fold(cfg3, cfg4):
    """Training-split arrays and the fold-0 context, exactly as in the dry run.

    `build_shared(..., workouts=None)` reads workouts with a `split == "train"` filter and
    stops if any held-out test athlete appears, so the test set cannot be loaded here.
    `FoldContext` sets fold 0 as evaluation, fold 1 as validation, folds 2-4 as training,
    and fits the two ridge regressions (fit3 on folds 2-4, fit4 on folds 1-4)."""
    data = Path("data")
    elig, cfg1 = EligibilityConfig(), Exp001Config()
    sh = build_shared(data / "processed", data / "interim" / "hr_sequences", cfg4, cfg3, elig, cfg1, None)
    if not sh.workouts["split"].eq("train").all():
        raise SystemExit("refusing to continue: a non-training row was loaded")
    ctx = FoldContext(FOLD, sh.workouts, sh.samples, cfg3, elig, cfg1, sh.raw_tokens, sh.mask, sh.start, sh.count)
    return sh, ctx


# 3. Input scaling (no network training) ----------------------------------------------

def rebuild_feature_scaling(sh, ctx, boosted, cfg3, cfg4) -> FeaturePrep:
    """Refit the MLP input scaling on the training folds, as Exp 007's `Grid.__init__` did.

    The random draws must happen in the same order with the same seed, so the sample set,
    and therefore the means and standard deviations, are identical to the dry run's:
      a) which samples of each training workout are used (`samples_per_workout` per workout),
      b) the fixed history dropout / truncation applied to those workouts.
    Only the scaling is fitted; the networks are not touched."""
    s = sh.samples
    rng = np.random.default_rng(cfg4.seed + FOLD)
    # Training workouts with at least one prior run in the history window.
    train_rows = np.flatnonzero(ctx.train_row & (sh.workouts["n_prior_window"].to_numpy() >= 1))
    spw = cfg4.boost.samples_per_workout
    # (a) random sample positions within each training workout
    pick = sh.start[train_rows][:, None] + (rng.random((len(train_rows), spw)) * sh.count[train_rows][:, None]).astype(np.int64)
    pos = np.repeat(np.arange(len(train_rows)), spw)
    pick = pick.reshape(-1)
    keep = s.w[pick] > 0                                  # drop zero-weight samples
    block = SampleBlock(pick[keep], pos[keep])
    # (b) the history augmentation drawn once per training workout
    fixed = augmented_mask(sh.mask[train_rows], rng, cfg3.train.history_drop_prob, cfg3.train.history_truncate_prob)
    groups = VARIANTS["GBM"]                             # the GBM feature set the MLP uses
    src = boosted.inputs(View(train_rows, fixed), block)
    X_train = boosted.matrix(block, groups, {g: src for g in groups})
    w = s.w[block.idx].astype(np.float32)
    return FeaturePrep(X_train, w)


# 4. Workout selection -------------------------------------------------------------------

def choose_workout(ts, workout_id: int | None) -> int:
    """Index (into ts.targets) of one fold-0 v2 target workout.

    Default: one drawn uniformly with a fixed seed, so the choice is reproducible and not
    picked for looking good. `--workout-id` selects a specific eligible workout instead."""
    targets = ts.targets.reset_index(drop=True)
    if workout_id is None:
        return int(np.random.default_rng(DEMO_SEED).integers(len(targets)))
    hits = np.flatnonzero(targets["id"].to_numpy() == workout_id)
    if len(hits) != 1:
        raise SystemExit(f"workout {workout_id} is not an eligible fold-0 target")
    return int(hits[0])


# 5. Prediction ------------------------------------------------------------------------

def load_networks(n_inputs: int, cfg8, cfg3) -> list[SampleModel]:
    """The three trained MLPs (seeds 61-63), loaded read-only. No training happens."""
    stored = torch.load(CHECKPOINT, weights_only=True)    # read only; never saved back
    models = []
    for seed in cfg8.nn_seeds:
        # hr_mean / hr_std (the residual scale) are buffers in the state dict, so the
        # placeholders 0.0 / 1.0 are overwritten by load_state_dict.
        model = SampleModel(n_inputs, cfg8.hidden, cfg3.train.dropout, 0.0, 1.0)
        model.load_state_dict(stored[f"{CHOSEN.recipe}_{seed}"])
        model.eval()                                      # dropout off
        models.append(model)
    return models


def predict_workout(j: int, sh, ctx, boosted, prep, models) -> dict:
    """Per-sample arrays for target j: actual HR, both ridges and the personalised HR."""
    ts = ctx.ts                                           # fold-0 v2 targets, baseline = fit4
    sel = ts.t_idx == j                                   # this workout's samples among all targets
    idx = np.flatnonzero(ts.in_target)[sel]               # their indices in the sample arrays
    row = int(ts.targets["row"].to_numpy()[j])            # the workout's row (for its history)

    # Features for the MLP: the same construction Exp 008 used at evaluation time,
    # with the workout's real (un-augmented) history.
    block = SampleBlock(idx, np.zeros(len(idx), dtype=np.int64))
    src = boosted.inputs(View(np.array([row]), sh.mask[[row]]), block)
    groups = VARIANTS["GBM"]
    X = prep(boosted.matrix(block, groups, {g: src for g in groups}))

    # Each MLP predicts the residual (HR minus the fit3 ridge); average the three.
    residuals = [predict_samples(m, X) for m in models]
    mean_residual = np.mean(residuals, axis=0)
    fit3 = ctx.fit3.pred[idx]
    return {
        "elapsed_min": sh.samples.elapsed[idx],
        "weight": ts.w_t[sel],                            # time weights used by every MAE here
        "actual": ts.hr_t[sel],
        "baseline_fit4": ts.pred_t[sel],
        "ridge_fit3": fit3,
        "personalised": fit3 + mean_residual,
    }


def weighted_mae(actual, pred, w) -> float:
    """Time-weighted MAE, the same formula as TargetSet.mae."""
    return float(np.sum(w * np.abs(actual - pred)) / np.sum(w))


# 6. Check against the dry run's saved metrics -------------------------------------------

def verify(user_id, workout_id, mae_fit4: float, mae_personal: float) -> None:
    """Stop unless our MAEs match what the dry run saved for this workout (read-only)."""
    saved = pd.read_parquet(SAVED_METRICS)
    hit = saved[(saved["userId"] == user_id) & (saved["id"] == workout_id)]
    if len(hit) != 1:
        raise SystemExit("workout not found in the dry run's saved metrics")
    expected = {"fit4": float(hit["population_ridge"].iloc[0]),
                "personalised": float(hit[CHOSEN.name].iloc[0])}
    gaps = {"fit4": abs(mae_fit4 - expected["fit4"]), "personalised": abs(mae_personal - expected["personalised"])}
    for name, gap in gaps.items():
        print(f"  check {name:<13} saved {expected[name]:.4f}   gap {gap:.1e} bpm")
    if max(gaps.values()) > TOLERANCE_BPM:
        raise SystemExit("MISMATCH: the rebuilt pipeline does not reproduce the dry run; do not trust this output")
    print("  reproduces the dry run's saved metrics")


# 7. Plot -----------------------------------------------------------------------------

def safe_output(path: Path) -> Path:
    """Refuse to write into experiment folders or over an existing file."""
    resolved = path.resolve()
    for root in PROTECTED:
        if resolved.is_relative_to(root.resolve()):
            raise SystemExit(f"refusing to write under {root}/")
    if resolved.exists():
        raise SystemExit(f"{path} already exists; pass another --out")
    return path


def plot(p: dict, maes: dict, workout_id, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2))
    t = p["elapsed_min"]
    ax.plot(t, p["actual"], color=INK, linewidth=1.4, label="Actual heart rate")
    ax.plot(t, p["baseline_fit4"], color=INK_MUTED, linewidth=1.2, linestyle="--",
            label=f"Baseline: population ridge, fit4 (MAE {maes['fit4']:.1f} bpm)")
    ax.plot(t, p["personalised"], color=ACCENT, linewidth=1.6,
            label=f"Personalised: fit3 + mean of 3 MLP residuals (MAE {maes['personalised']:.1f} bpm)")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Heart rate (bpm)")
    ax.set_title(f"Development fold 0 demonstration: workout {workout_id}", loc="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.01, "Training split only, CV fold 0 standing in for unseen athletes (Exp 008 dry run). "
             "Not a held-out test-set result.", fontsize=8, color=INK_MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)


# Main ---------------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Development fold 0 demonstration of the Exp 008 dry-run model")
    parser.add_argument("--workout-id", type=int, default=None, help="an eligible fold-0 workout id (default: fixed-seed draw)")
    parser.add_argument("--out", type=Path, default=None, help="figure path (default: data/demo/demo_inference_<id>.png)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if not CHECKPOINT.exists() or not SAVED_METRICS.exists():
        raise SystemExit("missing Exp 008 dry-run artifacts in data/experiments/exp008_dryrun/")
    if args.out is not None:
        safe_output(args.out)                             # fail fast, before the long build

    cfg8, cfg3, cfg4, params = load_settings()
    log.info("building training-split data and the fold-0 context")
    sh, ctx = build_fold(cfg3, cfg4)
    boosted = Boosted(sh, ctx, cfg4, params["A"], params["B"])
    log.info("refitting the MLP input scaling on training folds 2-4 (no network training)")
    prep = rebuild_feature_scaling(sh, ctx, boosted, cfg3, cfg4)

    j = choose_workout(ctx.ts, args.workout_id)
    target = ctx.ts.targets.iloc[j]
    models = load_networks(len(prep.mean) + len(prep.missing), cfg8, cfg3)
    p = predict_workout(j, sh, ctx, boosted, prep, models)

    maes = {name: weighted_mae(p["actual"], p[key], p["weight"])
            for name, key in (("fit4", "baseline_fit4"), ("fit3", "ridge_fit3"), ("personalised", "personalised"))}
    print("\nDEVELOPMENT FOLD 0 DEMONSTRATION (training split; not the held-out test set)")
    print(f"workout {target['id']} ({len(p['actual'])} samples, {p['elapsed_min'].max():.0f} min)")
    print(f"  MAE before, baseline fit4 (population ridge, folds 1-4): {maes['fit4']:.2f} bpm")
    print(f"  MAE after, personalised (fit3 + mean MLP residual):      {maes['personalised']:.2f} bpm")
    print(f"  change:                                                  {maes['personalised'] - maes['fit4']:+.2f} bpm")
    print(f"  for reference, fit3 ridge alone (folds 2-4):              {maes['fit3']:.2f} bpm")
    verify(target["userId"], target["id"], maes["fit4"], maes["personalised"])

    out = safe_output(args.out or Path("data/demo") / f"demo_inference_{target['id']}.png")
    plot(p, maes, target["id"], out)
    print(f"figure: {out}")


if __name__ == "__main__":
    sys.exit(main())
