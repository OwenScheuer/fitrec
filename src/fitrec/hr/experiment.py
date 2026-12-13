"""Experiment 001: per-sample heart-rate prediction baselines, by grouped cross-validation.

Run with `python -m fitrec.hr.experiment`. Reads only the training split. The final
test set is never loaded: rows are filtered on read, and a guard stops the run if
any test-split account appears.

Targets: eligible workouts (frozen filters, `eligible`) of athletes in the held-out
fold. Population models are fitted on the other four folds, which hold other athletes
only. Athlete-specific values come from the target athlete's own primary-tier
comparable runs that ended before the target started, within the eligibility window.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import subprocess
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

from ..config import FILTER_VERSION, PRIMARY_TIER, EligibilityConfig, SplitConfig, config_snapshot
from .baselines import Ridge, personalized_offset, prior_windows, recent_hr, shrinkage_k
from .features import FEATURES, FeatureConfig, build_inputs, hr_scoring_weights, padded, segment_signals

log = logging.getLogger("fitrec.exp001")

WORKOUT_COLUMNS = [
    "userId", "id", "start_ts_utc", "span_s", "meta_duration", "split", "cv_fold", "link_group",
    "eligible", "elig_prior_n_window", f"comparable_{PRIMARY_TIER}",
]


@dataclass(frozen=True)
class Exp001Config:
    ridge_lambda: float = 1.0
    # Prior-workout caps for the personalized offset; None means all in the window.
    offset_caps: tuple = (1, 2, 3, 5, 10, 20, None)
    headline_offset_cap: int | None = None
    recent_caps: tuple = (1, 3, 5, 10)
    headline_recent_cap: int = 5
    history_strata: tuple = (10, 20, 50)
    bootstrap_reps: int = 2000
    seed: int = 1
    batch_workouts: int = 4000
    max_elapsed_min: int = 90


class HeldOutTestAccess(RuntimeError):
    pass


def assert_training_only(frame: pd.DataFrame, accounts: pd.DataFrame) -> None:
    """Stop if any row belongs to the held-out test split."""
    test_users = set(accounts.loc[accounts["split"].eq("test"), "userId"])
    if not frame["split"].eq("train").all() or test_users & set(frame["userId"]) or (frame["cv_fold"] < 0).any():
        raise HeldOutTestAccess("held-out test data reached the experiment")


def load_training_workouts(processed: Path, extra_columns: tuple = ()) -> pd.DataFrame:
    """Primary-tier comparable runs of training-split athletes, read with a split filter."""
    accounts = pd.read_parquet(processed / "athlete_splits.parquet")
    columns = WORKOUT_COLUMNS + [c for c in extra_columns if c not in WORKOUT_COLUMNS]
    frame = pd.read_parquet(processed / "workouts.parquet", columns=columns, filters=[("split", "==", "train")])
    assert_training_only(frame, accounts)
    frame = frame[frame[f"comparable_{PRIMARY_TIER}"]].copy()
    frame["start_ts"] = frame["start_ts_utc"].astype(np.float64)
    frame["end_ts"] = frame["start_ts"] + frame["span_s"]
    return frame.sort_values(["userId", "end_ts", "id"], ignore_index=True)


def load_sequences(sequence_dir: Path, workouts: pd.DataFrame) -> pa.Table:
    columns = ["userId", "id", "timestamp", "heart_rate", "latitude", "longitude", "altitude", "speed"]
    flt = ds.field("id").isin(workouts["id"].to_numpy()) & ds.field("userId").isin(workouts["userId"].unique())
    table = ds.dataset(sequence_dir).to_table(columns=columns, filter=flt)
    keys = pd.DataFrame({"userId": table.column("userId").to_numpy(), "id": table.column("id").to_numpy()})
    order = keys.reset_index().merge(workouts[["userId", "id"]].reset_index(names="row"), on=["userId", "id"], how="inner")
    if len(order) != len(workouts) or len(keys) != len(workouts):
        raise RuntimeError("sequences don't match the training workouts one to one")
    return table.take(order.sort_values("row")["index"].to_numpy())


@dataclass
class Samples:
    X: np.ndarray        # (n, features) float32
    hr: np.ndarray       # (n,) float32
    w: np.ndarray        # (n,) float32, seconds; 0 where HR invalid
    row: np.ndarray      # (n,) workout row
    elapsed: np.ndarray  # (n,) minutes


def build_samples(table, cfg: Exp001Config, fcfg: FeatureConfig) -> tuple[Samples, pd.DataFrame]:
    """Flattened per-sample inputs and per-workout HR and unit checks, in batches."""
    parts, checks = [], []
    width = max(int(table.column("timestamp").combine_chunks().value_lengths().to_numpy().max()), 2)
    for start in range(0, table.num_rows, cfg.batch_workouts):
        batch = table.slice(start, cfg.batch_workouts)
        ts, hr = padded(batch.column("timestamp"), width), padded(batch.column("heart_rate"), width)
        lat, lon = padded(batch.column("latitude"), width), padded(batch.column("longitude"), width)
        alt, raw_speed = padded(batch.column("altitude"), width), padded(batch.column("speed"), width)
        X = build_inputs(ts, lat, lon, alt, fcfg)
        w = hr_scoring_weights(hr, ts, fcfg)
        mask = ~np.isnan(ts)
        rows = np.broadcast_to(np.arange(start, start + len(ts))[:, None], ts.shape)
        elapsed = (ts - ts[:, :1]) / 60
        parts.append((X[mask], hr[mask].astype(np.float32), w[mask].astype(np.float32), rows[mask], elapsed[mask].astype(np.float32)))
        seg = segment_signals(ts, lat, lon, alt, fcfg)
        with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows: workouts without a raw speed field
            hr_mean = np.nansum(np.nan_to_num(hr) * w, axis=1) / w.sum(axis=1)
            speed_ratio = np.nanmedian(np.where(raw_speed > 0, raw_speed / seg["speed"], np.nan), axis=1)
        checks.append(pd.DataFrame({
            "hr_mean": hr_mean, "hr_weight_s": w.sum(axis=1),
            "dt_median_s": np.nanmedian(np.where(seg["dt"] > 0, seg["dt"], np.nan), axis=1),
            "raw_to_gps_speed": speed_ratio,
            "abs_grade_median": np.nanmedian(np.abs(seg["grade"]), axis=1),
            # Device proxy: share of altitude samples with a fractional part (barometric vs GPS altitude).
            "alt_fractional_share": np.nanmean(np.where(np.isnan(alt), np.nan, (alt % 1) != 0), axis=1),
        }))
        log.info("built inputs for %s of %s workouts", min(start + cfg.batch_workouts, table.num_rows), table.num_rows)
    X, hr, w, row, elapsed = (np.concatenate(p) for p in zip(*parts))
    return Samples(X, hr, w, row, elapsed), pd.concat(checks, ignore_index=True)


def weighted_by_row(values: np.ndarray, samples: Samples, mask: np.ndarray, n_rows: int) -> np.ndarray:
    """Time-weighted mean of `values` per workout over `mask` samples (NaN without weight)."""
    w = samples.w[mask].astype(np.float64)
    total = np.bincount(samples.row[mask], weights=w * values, minlength=n_rows)
    weight = np.bincount(samples.row[mask], weights=w, minlength=n_rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / weight


@dataclass
class PopulationFit:
    """The population model fitted on `train_row` workouts, and its predictions for every sample."""

    model: Ridge
    pred: np.ndarray        # per sample
    resid_mean: np.ndarray  # per workout: time-weighted mean of HR minus prediction
    constant: float         # training mean HR
    k: float                # offset shrinkage, from training workouts only
    train_row: np.ndarray
    train_samples: int


def fit_population(train_row: np.ndarray, workouts: pd.DataFrame, samples: Samples, cfg: Exp001Config) -> PopulationFit:
    train_s = train_row[samples.row]
    model = Ridge(cfg.ridge_lambda).fit(samples.X[train_s], samples.hr[train_s].astype(np.float64), samples.w[train_s].astype(np.float64))
    pred = model.predict(samples.X)
    resid_mean = weighted_by_row(samples.hr - pred, samples, np.ones(len(pred), dtype=bool), len(workouts))
    constant = float(np.average(samples.hr[train_s], weights=samples.w[train_s]))
    train_resid = pd.DataFrame({"userId": workouts["userId"], "resid": resid_mean})[train_row].dropna()
    return PopulationFit(model, pred, resid_mean, constant, shrinkage_k(train_resid), train_row, int(train_s.sum()))


@dataclass
class TargetSet:
    """Eligible targets among `eval_row` workouts, their prior windows, and their scored samples."""

    history: pd.DataFrame   # eval workouts, positional index, sorted by athlete then end; `row` = workout row
    targets: pd.DataFrame   # eligible rows of `history`
    windows: pd.DataFrame   # prior slices into `history`
    in_target: np.ndarray   # sample mask
    t_idx: np.ndarray       # target position per scored sample
    hr_t: np.ndarray
    pred_t: np.ndarray
    w_t: np.ndarray

    def mae(self, prediction: np.ndarray) -> np.ndarray:
        """Time-weighted MAE per target, for a per-sample prediction over target samples."""
        num = np.bincount(self.t_idx, weights=self.w_t * np.abs(self.hr_t - prediction), minlength=len(self.targets))
        den = np.bincount(self.t_idx, weights=self.w_t, minlength=len(self.targets))
        return num / den

    def mae_with_offset(self, offset: np.ndarray) -> np.ndarray:
        """MAE of the population prediction plus a per-target offset."""
        return self.mae(self.pred_t + offset[self.t_idx])


def target_set(eval_row: np.ndarray, workouts: pd.DataFrame, samples: Samples, fit: PopulationFit, window_days: float) -> TargetSet:
    history = workouts[eval_row].reset_index(drop=False).rename(columns={"index": "row"})
    targets = history[history["eligible"]]
    windows = prior_windows(history, targets, window_days)
    lookup = np.full(len(workouts), -1)
    lookup[targets["row"].to_numpy()] = np.arange(len(targets))
    in_target = lookup[samples.row] >= 0
    return TargetSet(
        history, targets, windows, in_target, lookup[samples.row[in_target]],
        samples.hr[in_target].astype(np.float64), fit.pred[in_target], samples.w[in_target].astype(np.float64),
    )


def run_fold(fold: int, workouts: pd.DataFrame, samples: Samples, cfg: Exp001Config, elig: EligibilityConfig):
    in_train_row = workouts["cv_fold"].ne(fold).to_numpy()
    fit = fit_population(in_train_row, workouts, samples, cfg)
    ts = target_set(~in_train_row, workouts, samples, fit, elig.window_days)
    targets, windows = ts.targets, ts.windows
    hist_resid = np.nan_to_num(fit.resid_mean[ts.history["row"].to_numpy()])
    hist_hr = workouts.loc[ts.history["row"], "hr_mean"].to_numpy()

    offsets = {cap: personalized_offset(hist_resid, windows, fit.k, cap) for cap in cfg.offset_caps}
    recents = {cap: recent_hr(hist_hr, windows, cap) for cap in cfg.recent_caps}

    result = targets[["userId", "id", "link_group", "elig_prior_n_window"]].copy()
    result["fold"] = fold
    result["n_prior_window"] = windows["n_prior"].to_numpy()
    result["constant"] = ts.mae(np.full(len(ts.hr_t), fit.constant))
    result["population"] = ts.mae(ts.pred_t)
    for cap, off in offsets.items():
        result[f"personal_{cap or 'all'}"] = ts.mae_with_offset(off)
    for cap, value in recents.items():
        result[f"recent_hr_{cap}"] = ts.mae(value[ts.t_idx])

    # Error by elapsed minute, for the population and headline personalized models.
    hr_t, pred_t, w_t = ts.hr_t, ts.pred_t, ts.w_t
    minute = np.minimum(samples.elapsed[ts.in_target].astype(int), cfg.max_elapsed_min)
    headline = pred_t + offsets[cfg.headline_offset_cap][ts.t_idx]
    profile = pd.DataFrame({
        "minute": minute, "w": w_t,
        "pop_signed": w_t * (hr_t - pred_t), "pop_abs": w_t * np.abs(hr_t - pred_t),
        "pers_signed": w_t * (hr_t - headline), "pers_abs": w_t * np.abs(hr_t - headline),
    }).groupby("minute").sum()
    info = {"fold": fold, "shrinkage_k": fit.k, "constant_bpm": fit.constant, "train_workouts": int(in_train_row.sum()),
            "train_samples": fit.train_samples, "targets": len(targets), "target_athletes": int(targets["userId"].nunique())}
    coefs = pd.DataFrame({"fold": fold, "term": ("intercept",) + FEATURES, "coef_standardized": fit.model.coef_})
    return result, profile, info, coefs


def cluster_bootstrap(per_athlete: pd.DataFrame, models: list[str], reps: int, seed: int, base: str = "population") -> pd.DataFrame:
    """Athlete-mean MAE with 95% intervals, and paired differences from `base`, resampling link groups."""
    groups = per_athlete.groupby("link_group")
    sums, counts = groups[models].sum().to_numpy(), groups.size().to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    draws = np.stack([np.bincount(rng.integers(0, len(counts), len(counts)), minlength=len(counts)) for _ in range(reps)])
    stats = (draws @ sums) / (draws @ counts)[:, None]
    point = sums.sum(axis=0) / counts.sum()
    index = models.index(base)
    diffs = stats - stats[:, [index]]
    return pd.DataFrame({
        "model": models, "athlete_mean_mae": point,
        "ci_low": np.quantile(stats, 0.025, axis=0), "ci_high": np.quantile(stats, 0.975, axis=0),
        f"diff_vs_{base}": point - point[index],
        "diff_ci_low": np.quantile(diffs, 0.025, axis=0), "diff_ci_high": np.quantile(diffs, 0.975, axis=0),
    })


def summarize(results: pd.DataFrame, models: list[str], cfg: Exp001Config, labels: dict) -> pd.DataFrame:
    per_athlete = results.groupby(["userId", "link_group"])[models].mean().reset_index()
    boot = cluster_bootstrap(per_athlete, models, cfg.bootstrap_reps, cfg.seed)
    improved = (per_athlete[models].lt(per_athlete["population"], axis=0)).mean()
    boot["label"] = boot["model"].map(labels)
    boot["targets"] = len(results)
    boot["athletes"] = len(per_athlete)
    boot["workout_mean_mae"] = results[models].mean().to_numpy()
    boot["athlete_median_mae"] = per_athlete[models].median().to_numpy()
    boot["athlete_p90_mae"] = per_athlete[models].quantile(0.9).to_numpy()
    boot["share_athletes_better_than_population"] = improved.to_numpy()
    return boot


def unit_checks(workouts: pd.DataFrame, checks: pd.DataFrame) -> pd.DataFrame:
    rows = [
        ("HR span / metadata duration (time unit: seconds if ~1)", workouts["span_s"] / workouts["meta_duration"]),
        ("Median sampling interval per workout (s)", checks["dt_median_s"]),
        ("Raw speed field / GPS segment speed (speed unit: km/h if ~1)", checks["raw_to_gps_speed"]),
        ("Time-weighted mean HR per workout (bpm)", checks["hr_mean"]),
        ("Median absolute segment grade (altitude assumed metres)", checks["abs_grade_median"]),
    ]
    return pd.DataFrame([
        {"check": name, "workouts": int(s.notna().sum()), "p05": s.quantile(0.05), "median": s.median(), "p95": s.quantile(0.95)}
        for name, s in rows
    ]).round(4)


# Figures -------------------------------------------------------------------

def _figures(summary, curve, per_athlete, profile, fig_dir: Path, cfg: Exp001Config) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    aqua = "#1baf7a"
    _style()

    main = summary.set_index("model").loc[["constant", "population", f"personal_{cfg.headline_offset_cap or 'all'}", f"recent_hr_{cfg.headline_recent_cap}"]].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 2.8))
    y = np.arange(len(main))
    ax.errorbar(main["athlete_mean_mae"], y, xerr=[main["athlete_mean_mae"] - main["ci_low"], main["ci_high"] - main["athlete_mean_mae"]],
                fmt="o", color=BLUE, markersize=8, capsize=3, linewidth=2)
    for yi, (value, high) in enumerate(zip(main["athlete_mean_mae"], main["ci_high"])):
        ax.text(high + 0.15, yi, f"{value:.1f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, main["label"])
    ax.set_xlabel("HR MAE (bpm), athlete mean; bars: 95% bootstrap interval")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, main["ci_high"].max() * 1.15)
    ax.set_title("Baseline heart-rate error across 5 grouped CV folds")
    _save(fig, fig_dir / "mae_by_model.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    pers = curve[curve["family"].eq("personalized")]
    rec = curve[curve["family"].eq("recent_hr")]
    pers_x = np.arange(len(pers))
    ax.plot(pers_x, pers["athlete_mean_mae"], color=BLUE, marker="o", linewidth=2, label="Population + prior offset")
    ax.fill_between(pers_x, pers["ci_low"], pers["ci_high"], color=BLUE, alpha=0.15, linewidth=0)
    rec_x = [list(pers["prior_workouts"]).index(str(c)) for c in rec["prior_workouts"]]
    ax.plot(rec_x, rec["athlete_mean_mae"], color=ORANGE, marker="o", linewidth=2, label="Recent HR mean")
    ax.fill_between(rec_x, rec["ci_low"], rec["ci_high"], color=ORANGE, alpha=0.15, linewidth=0)
    ax.set_xticks(pers_x, pers["prior_workouts"])
    ax.set_xlabel("Most recent prior workouts used (0 = population only, cold start)")
    ax.set_ylabel("HR MAE (bpm)")
    ax.legend(loc="upper right")
    ax.set_title("Error against amount of prior history")
    _save(fig, fig_dir / "history_curve.png")

    fig, ax = plt.subplots(figsize=(8, 3.4))
    for model, color, label in (("population", BLUE, "Population"),
                                (f"personal_{cfg.headline_offset_cap or 'all'}", ORANGE, "Population + prior offset"),
                                (f"recent_hr_{cfg.headline_recent_cap}", aqua, f"Recent HR (last {cfg.headline_recent_cap})")):
        values = np.sort(per_athlete[model].to_numpy())
        ax.plot(values, np.arange(1, len(values) + 1) / len(values), color=color, linewidth=2, label=label)
    ax.set_xlabel("Per-athlete HR MAE (bpm)")
    ax.set_ylabel("Share of athletes")
    ax.set_xlim(0, np.quantile(per_athlete["population"], 0.99) * 1.1)
    ax.legend(loc="lower right")
    ax.set_title("Per-athlete error distribution")
    _save(fig, fig_dir / "athlete_mae_ecdf.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharex=True)
    minutes = profile.index.to_numpy()
    for ax, kind, title in ((axes[0], "signed", "Mean error (actual - predicted)"), (axes[1], "abs", "Mean absolute error")):
        ax.plot(minutes, profile[f"pop_{kind}"] / profile["w"], color=BLUE, linewidth=2, label="Population")
        ax.plot(minutes, profile[f"pers_{kind}"] / profile["w"], color=ORANGE, linewidth=2, label="Population + prior offset")
        ax.set_title(title)
        ax.set_xlabel("Elapsed minutes in target workout")
        ax.set_ylabel("bpm")
    axes[0].axhline(0, color=MUTED, linewidth=0.8)
    axes[1].legend(loc="upper right")
    _save(fig, fig_dir / "error_by_elapsed_minute.png")


# Run ------------------------------------------------------------------------

def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, cfg: Exp001Config | None = None) -> dict:
    cfg = cfg or Exp001Config()
    fcfg, elig, split_cfg = FeatureConfig(), EligibilityConfig(), SplitConfig()
    started = time.time()
    tables, figures = report_dir / "tables", report_dir / "figures"
    for d in (tables, figures, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    workouts = load_training_workouts(processed)
    table = load_sequences(sequence_dir, workouts)
    if set(table.column("userId").to_numpy()) - set(workouts["userId"]):
        raise HeldOutTestAccess("sequences outside the training workouts were read")
    samples, checks = build_samples(table, cfg, fcfg)
    del table
    workouts = pd.concat([workouts, checks], axis=1)
    log.info("%s workouts, %s samples, %.0fs", len(workouts), len(samples.hr), time.time() - started)

    results, profiles, infos, coefs = [], [], [], []
    for fold in range(split_cfg.cv_folds):
        r, p, info, c = run_fold(fold, workouts, samples, cfg, elig)
        results.append(r), profiles.append(p), infos.append(info), coefs.append(c)
        log.info("fold %s: %s targets, k=%.2f, population MAE %.2f", fold, info["targets"], info["shrinkage_k"], r["population"].mean())
    results = pd.concat(results, ignore_index=True)
    # Whole minutes only: the last bin collects the few samples at or past the cap.
    profile = pd.concat(profiles).groupby(level=0).sum().loc[lambda p: p.index < cfg.max_elapsed_min]
    results.to_parquet(data_dir / "target_metrics.parquet", index=False)

    offset_cols = [f"personal_{c or 'all'}" for c in cfg.offset_caps]
    recent_cols = [f"recent_hr_{c}" for c in cfg.recent_caps]
    models = ["constant", "population"] + offset_cols + recent_cols
    labels = {"constant": "Constant (training mean HR)", "population": "Population regression (no history)"}
    labels.update({c: f"Population + offset from last {c.split('_')[1]} prior" for c in offset_cols})
    labels[f"personal_{cfg.headline_offset_cap or 'all'}"] = "Population + offset from prior workouts"
    labels.update({c: f"Recent HR mean, last {c.split('_')[-1]} prior" for c in recent_cols})

    summary = summarize(results, models, cfg, labels)
    per_athlete = results.groupby(["userId", "link_group"])[models].mean().reset_index()

    curve_rows = [{"family": "personalized", "prior_workouts": "0", **summary.set_index("model").loc["population"][["athlete_mean_mae", "ci_low", "ci_high"]].to_dict()}]
    for cap, col in zip(cfg.offset_caps, offset_cols):
        curve_rows.append({"family": "personalized", "prior_workouts": "all" if cap is None else str(cap),
                           **summary.set_index("model").loc[col][["athlete_mean_mae", "ci_low", "ci_high"]].to_dict()})
    for cap, col in zip(cfg.recent_caps, recent_cols):
        curve_rows.append({"family": "recent_hr", "prior_workouts": str(cap),
                           **summary.set_index("model").loc[col][["athlete_mean_mae", "ci_low", "ci_high"]].to_dict()})
    curve = pd.DataFrame(curve_rows)

    headline = ["constant", "population", f"personal_{cfg.headline_offset_cap or 'all'}", f"recent_hr_{cfg.headline_recent_cap}"]
    edges = list(cfg.history_strata) + [np.inf]
    results["history_stratum"] = pd.cut(results["n_prior_window"], edges, right=False,
                                        labels=[f"{a}-{b - 1:g}" if np.isfinite(b) else f"{a}+" for a, b in zip(edges[:-1], edges[1:])])
    strata = []
    for stratum, sub in results.groupby("history_stratum", observed=True):
        s = summarize(sub, headline, cfg, labels)
        strata.append(s.assign(history_stratum=str(stratum))[["history_stratum", "model", "label", "targets", "athletes",
                                                               "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_population", "diff_ci_low", "diff_ci_high"]])
    strata = pd.concat(strata, ignore_index=True)

    folds = results.groupby("fold")[headline].mean().reset_index()
    folds["targets"] = results.groupby("fold").size().to_numpy()
    folds["athletes"] = results.groupby("fold")["userId"].nunique().to_numpy()
    fold_info = pd.DataFrame(infos)

    # Sensitivity: drop targets with a cross-fold co-recorded workout (same time and place, other account).
    pairs = pd.read_parquet(processed / "recording_pairs.parquet",
                            columns=["user_a", "id_a", "user_b", "id_b", "relation", "crosses_folds", "crosses_test"])
    crossing = pairs[pairs["crosses_folds"] | pairs["crosses_test"]]
    exposed = set(zip(crossing["user_a"], crossing["id_a"])) | set(zip(crossing["user_b"], crossing["id_b"]))
    keep = ~pd.Series(list(zip(results["userId"], results["id"]))).isin(exposed).to_numpy()
    sensitivity = summarize(results[keep], headline, cfg, labels).assign(targets_excluded=int((~keep).sum()))

    units = unit_checks(workouts, checks)
    coefs = pd.concat(coefs, ignore_index=True)
    coef_table = coefs.groupby("term", sort=False)["coef_standardized"].agg(["mean", "min", "max"]).reset_index()

    for name, frame in {
        "model_summary": summary, "history_curve": curve, "history_strata": strata, "fold_summary": folds,
        "fold_fits": fold_info, "overlap_sensitivity": sensitivity, "unit_checks": units,
        "population_coefficients": coef_table, "error_by_elapsed_minute": profile.div(profile["w"], axis=0).drop(columns="w").assign(hours_scored=profile["w"] / 3600).reset_index(),
    }.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    _figures(summary, curve, per_athlete, profile, figures, cfg)

    manifest = {
        "experiment": "001", "filter_version": FILTER_VERSION, "git_commit": _git_commit(),
        "config": asdict(cfg), "features": asdict(fcfg), "feature_names": FEATURES,
        "pipeline_config": config_snapshot(), "python": platform.python_version(),
        "workouts_loaded": len(workouts), "samples": int(len(samples.hr)),
        "samples_scored_weight_s": float(samples.w.sum()), "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(_render(summary, curve, strata, folds, fold_info, sensitivity, units, coef_table,
                                                   manifest, cfg, labels, profile))
    return manifest


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _render(summary, curve, strata, folds, fold_info, sensitivity, units, coefs, manifest, cfg, labels, profile) -> str:
    from ..report import _md

    head = summary.set_index("model")
    pers = f"personal_{cfg.headline_offset_cap or 'all'}"
    rec = f"recent_hr_{cfg.headline_recent_cap}"
    per_minute = profile.div(profile["w"], axis=0)
    late = per_minute.loc[per_minute.index >= 75]
    rich = strata[strata["history_stratum"].eq(strata["history_stratum"].iloc[-1]) & strata["model"].eq(rec)].iloc[0]
    failures = f"""## Failures and weak points

- **The population model is weak.** Without athlete history it is only
  {head.loc['constant', 'diff_vs_population']:.1f} bpm better than predicting the training mean HR
  ({head.loc['population', 'athlete_mean_mae']:.1f} against {head.loc['constant', 'athlete_mean_mae']:.1f}), and the constant beats it
  for {head.loc['constant', 'share_athletes_better_than_population']:.0%} of athletes. Most of the error is a per-athlete HR level
  that pace, grade, and time don't explain.
- **Late-run drift is underpredicted.** After 75 minutes the population model's mean
  error is {late['pop_signed'].mean():+.1f} bpm and the personalized one's {late['pers_signed'].mean():+.1f} bpm (actual minus
  predicted), rising toward the end: elapsed-time terms don't capture the HR rise.
- **The first minutes are poorly predicted** (MAE {per_minute['pop_abs'].iloc[0]:.1f} bpm at minute 0 for the
  population model), because HR at the start depends on the state before the run.
- **Recent HR alone is a poor baseline.** The last workout's mean HR is no better than the
  population model ({head.loc['recent_hr_1', 'diff_vs_population']:+.2f} bpm, interval {head.loc['recent_hr_1', 'diff_ci_low']:+.2f} to
  {head.loc['recent_hr_1', 'diff_ci_high']:+.2f}), and with {rich['history_stratum']} prior runs the last-{cfg.headline_recent_cap} mean's advantage
  has an interval including zero ({rich['diff_ci_low']:+.2f} to {rich['diff_ci_high']:+.2f}).
- **More history barely helps after about 10 runs**; the curve is flat from 10 to all.
"""
    main = head.loc[["constant", "population", pers, rec]].reset_index()
    show = main[["label", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_population", "diff_ci_low", "diff_ci_high",
                 "workout_mean_mae", "athlete_median_mae", "athlete_p90_mae", "share_athletes_better_than_population"]]
    all_models = summary[["label", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_population", "diff_ci_low", "diff_ci_high"]]
    elig = EligibilityConfig()
    return f"""# Experiment 001: heart-rate prediction baselines

Grouped 5-fold cross-validation on the training split only (frozen filters
{manifest['filter_version']}, commit `{manifest['git_commit']}`). **The held-out test set was
not loaded.** No neural networks, no VO2 max estimation. Errors describe how well
heart rate can be predicted from pace, grade, and time; they are not fitness measures.

## Task

For each eligible target workout (a primary-tier comparable run), predict heart rate
at every recorded sample. Scoring is time-weighted MAE in bpm within a workout (each
sample weighted by the time it represents, from the actual timestamps), averaged over
an athlete's target workouts, then over athletes. Samples with invalid HR (outside
30-230 bpm) are neither fitted nor scored.

**Prediction-time inputs**

| Source | Inputs | Constraint |
| --- | --- | --- |
| Target workout | Elapsed minutes; GPS speed smoothed over 30 s, 120 s, 600 s; grade smoothed over 60 s, 300 s; products and squares listed under coefficients | At sample i, only samples 0..i of the same workout; never its HR |
| Prior workouts | Mean residual of the population model (personalized); time-weighted mean HR (recent HR) | Same athlete; primary-tier comparable runs that **ended** before the target started, within {elig.window_days:g} days |
| Population model | Coefficients | Fitted on the four other folds: other athletes only |

Not used: athlete ID, link group, split or fold labels, six-month cohort or coverage
features, the target workout's HR, gender, weather, or anything after the target's start.
Smoothing starts from 0 km/h and 0 grade at the first sample, so no later sample is used.
Speed is GPS-derived, with segments above 45 km/h treated as GPS jumps and skipped.

## Results

{manifest['workouts_loaded']:,} training-split comparable runs, {manifest['samples']:,} samples. Targets:
{int(head.loc['population', 'targets']):,} eligible workouts from {int(head.loc['population', 'athletes'])} athletes.
Intervals are 95% percentile intervals from {cfg.bootstrap_reps} bootstrap resamples of
link groups (athletes linked by shared recordings resampled together).

{_md(show)}

The no-history controls are the constant and the population model. "Share better"
is the share of athletes whose mean MAE is lower than under the population model.

All variants:

{_md(all_models)}

![MAE by model](figures/mae_by_model.png)

### Cold start versus history

Using more of the athlete's own prior workouts, from none (population only, the
cold-start case) to all in the window:

{_md(curve)}

![History curve](figures/history_curve.png)

By the number of prior comparable runs in the window at the target's start
(every target has at least {elig.min_prior_in_window}, so a true cold start appears only as the 0 point
above):

{_md(strata)}

![Per-athlete distribution](figures/athlete_mae_ecdf.png)

### Per fold

{_md(folds)}

Fits per fold (shrinkage k is in workouts, estimated on the training folds only):

{_md(fold_info)}

### Error over the workout

![Error by elapsed minute](figures/error_by_elapsed_minute.png)

### Overlap sensitivity

Targets that have a co-recorded workout (same time and place, another account) in a
different fold or in the test set, as listed by the v2 recording audit, removed:

{_md(sensitivity[['label', 'targets', 'athletes', 'athlete_mean_mae', 'ci_low', 'ci_high', 'diff_vs_population', 'targets_excluded']])}

## Unit checks

{_md(units)}

Timestamps are seconds and GPS speed agrees with the raw `speed` field where present,
so speed is km/h. Altitude units are not documented; grade assumes metres. If a device
recorded feet, its grades are 3.28 times too steep, which the population model can't detect.

## Population coefficients (standardized, mean and range across folds)

{_md(coefs)}

Coefficients describe associations in this model only. They are not physiological estimates.

{failures}
## Limitations

- **The target is HR, not fitness.** Better HR prediction does not imply a better fitness
  estimate, and the offset is not a fitness measure.
- **Linear, global population model.** No athlete-specific slopes, lags beyond the fixed
  smoothing windows, or cardiac drift beyond the elapsed-time terms.
- **The population model is fitted on other athletes' workouts from any date**, including
  dates after the target. No athlete's own future is used, but era or device trends across
  athletes could leak slightly.
- **Selection.** Targets require at least {elig.min_prior_in_window} recent prior comparable runs, so these are
  regular runners on structurally similar runs; results don't extend to other workouts or people.
- **Time weighting** gives long pauses more weight on their single sample; comparable runs
  pause at most 10% of the time.
- **Shrinkage** is estimated on training folds from in-sample residuals, which slightly
  understates within-athlete variance.
- **Uncertainty** covers resampling of athletes, not choices of features, windows, or filters,
  which were fixed before seeing results.
- **Altitude units** are unverified, and grade from altitude is noisy.
- The six-month cohorts are not used anywhere in this experiment.

Runtime: {manifest['seconds']:.0f} s.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 001: HR prediction baselines (training split only)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp001"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir,
        args.data_dir / "experiments" / "exp001")


if __name__ == "__main__":
    main()
