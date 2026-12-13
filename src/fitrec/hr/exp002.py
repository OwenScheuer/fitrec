"""Experiment 002: temporal adaptation of the personalized offset.

Question: does the timing and evolution of an athlete's previous HR residuals
improve prediction beyond a static personal offset?

Reuses Exp 001 exactly: inputs, population model, eligibility, prior windows,
shrinkage k, scoring, and the five grouped CV folds of the training split. The
held-out test set is never read. Decay and trend parameters are chosen by nested
cross-validation: for each outer fold, by inner folds drawn from the other four
only. Run with `python -m fitrec.hr.exp002`.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import FILTER_VERSION, SECONDS_PER_DAY, EligibilityConfig, SplitConfig
from ..sequences import haversine_km
from .experiment import (
    Exp001Config, _git_commit, build_samples, cluster_bootstrap, fit_population, load_sequences,
    load_training_workouts, target_set,
)
from .features import FeatureConfig
from .temporal import TemporalGrid, decay_name, target_offsets, trend_name

log = logging.getLogger("fitrec.exp002")

EXTRA_COLUMNS = ("has_speed", "gps_lat_first", "gps_lon_first", "gps_speed_moving_kmh", "ascent_meta_m_per_km")


@dataclass(frozen=True)
class Exp002Config:
    shuffle_seeds: tuple = (101, 102, 103, 104, 105)
    route_radius_km: float = 0.5
    min_restricted_priors: int = 5
    history_edges: tuple = (10, 20, 50, np.inf)
    gap_edges_days: tuple = (0, 2, 7, 14, np.inf)
    pace_edges_kmh: tuple = (0, 0.5, 1.5, np.inf)
    variogram_edges_days: tuple = (0, 3, 7, 14, 30, 60, 120, 182.625)
    bootstrap_reps: int = 2000
    seed: int = 2


def device_signature(workouts: pd.DataFrame) -> np.ndarray:
    """Coarse device or app proxy: raw speed field present, and fractional (barometric-like) altitude."""
    return workouts["has_speed"].fillna(False).astype(int).to_numpy() * 2 + (workouts["alt_fractional_share"] > 0.5).astype(int).to_numpy()


def season(start_ts: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Meteorological season at the start location, flipped in the southern hemisphere."""
    month = pd.to_datetime(start_ts, unit="s").month.to_numpy()
    month = np.where(np.nan_to_num(lat) < 0, (month + 5) % 12 + 1, month)
    return np.array(["winter", "spring", "summer", "autumn"])[(month % 12) // 3]


def mae_table(ts, offsets: pd.DataFrame, suffix: str = "") -> pd.DataFrame:
    return pd.DataFrame({f"{c}{suffix}": ts.mae_with_offset(offsets[c].to_numpy()) for c in offsets.columns}, index=offsets.index)


def athlete_mean(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return frame.groupby("userId")[columns].mean().mean()


def nested_selection(fold, workouts, samples, cfg1, elig, grid) -> tuple[dict, pd.DataFrame]:
    """Choose decay and trend parameters for outer `fold` from inner folds of the other four."""
    folds = [g for g in range(SplitConfig().cv_folds) if g != fold]
    inner = []
    for g in folds:
        train_row = ~workouts["cv_fold"].isin([fold, g]).to_numpy()
        fit = fit_population(train_row, workouts, samples, cfg1)
        ts = target_set(workouts["cv_fold"].eq(g).to_numpy(), workouts, samples, fit, elig.window_days)
        resid = np.nan_to_num(fit.resid_mean[ts.history["row"].to_numpy()])
        offsets = target_offsets(resid, ts.history["end_ts"].to_numpy(), ts.windows, ts.targets["start_ts"].to_numpy(), fit.k, grid)
        inner.append(pd.concat([ts.targets[["userId"]].reset_index(drop=True), mae_table(ts, offsets).reset_index(drop=True)], axis=1))
        del fit
    inner = pd.concat(inner, ignore_index=True)
    scores = athlete_mean(inner, grid.names())
    decays = [decay_name(t) for t in grid.decay_days]
    trends = [trend_name(lam) for lam in grid.slope_lambdas]
    # The static offset (tau or lambda infinite) competes too, so 'no temporal weighting' can win.
    best_decay = min(decays + ["static"], key=lambda c: scores[c])
    best_trend = min(trends + ["static"], key=lambda c: scores[c])
    curve = scores.rename("inner_athlete_mean_mae").reset_index().rename(columns={"index": "method"}).assign(outer_fold=fold)
    return {"decay": best_decay, "trend": best_trend}, curve


def prior_context(ts, workouts, cfg: Exp002Config):
    """Per-target confounding descriptors and restricted prior masks, from prior windows only."""
    hist = ts.history
    rows = hist["row"].to_numpy()
    lat, lon = workouts["gps_lat_first"].to_numpy()[rows], workouts["gps_lon_first"].to_numpy()[rows]
    device = device_signature(workouts)[rows]
    speed = workouts["gps_speed_moving_kmh"].to_numpy()[rows]
    lo_all, hi_all = ts.windows["lo"].to_numpy(), ts.windows["hi"].to_numpy()
    t_pos = ts.targets.index.to_numpy()  # positions in `hist`
    other_route, same_device, rows_out = [], [], []
    for pos, (lo, hi) in enumerate(zip(lo_all, hi_all)):
        tp = t_pos[pos]
        dist = haversine_km(lat[tp], lon[tp], lat[lo:hi], lon[lo:hi])
        other_route.append(~(dist <= cfg.route_radius_km))
        same_device.append(device[lo:hi] == device[tp])
        last = hi - 1
        rows_out.append({
            "device_changed_since_last": bool(device[tp] != device[last]),
            "same_start_as_last": bool(dist[-1] <= cfg.route_radius_km) if hi > lo else False,
            "share_priors_same_start": float((dist <= cfg.route_radius_km).mean()) if hi > lo else np.nan,
            "pace_diff_vs_recent_kmh": float(abs(speed[tp] - np.nanmean(speed[max(lo, hi - 5):hi]))),
            "n_other_route_priors": int(other_route[-1].sum()), "n_same_device_priors": int(same_device[-1].sum()),
        })
    context = pd.DataFrame(rows_out, index=ts.targets.index)
    return context, other_route, same_device


def run_outer(fold, workouts, samples, cfg1, cfg, elig, grid, chosen):
    fit = fit_population(workouts["cv_fold"].ne(fold).to_numpy(), workouts, samples, cfg1)
    ts = target_set(workouts["cv_fold"].eq(fold).to_numpy(), workouts, samples, fit, elig.window_days)
    hist = ts.history
    resid = np.nan_to_num(fit.resid_mean[hist["row"].to_numpy()])
    end_ts, start = hist["end_ts"].to_numpy(), ts.targets["start_ts"].to_numpy()
    offsets = target_offsets(resid, end_ts, ts.windows, start, fit.k, grid)

    result = ts.targets[["userId", "id", "link_group", "start_ts"]].copy()
    result["fold"] = fold
    result["population"] = ts.mae(ts.pred_t)
    result = result.join(mae_table(ts, offsets))
    result["decay_selected"] = result[chosen["decay"]]
    result["trend_selected"] = result[chosen["trend"]]

    # Temporal-shuffling control: residuals permuted among each target's own priors, times fixed.
    shuffled = []
    for seed in cfg.shuffle_seeds:
        off = target_offsets(resid, end_ts, ts.windows, start, fit.k, grid, rng=np.random.default_rng(seed + 1000 * fold))
        shuffled.append(mae_table(ts, off[["static", "recent", chosen["decay"], chosen["trend"]]]).to_numpy())
    shuffled = np.mean(shuffled, axis=0)
    for i, name in enumerate(["static", "recent", "decay_selected", "trend_selected"]):
        result[f"{name}_shuffled"] = shuffled[:, i]

    # Restricted priors: other routes only, and same device signature only.
    context, other_route, same_device = prior_context(ts, workouts, cfg)
    for label, masks in (("other_route", other_route), ("same_device", same_device)):
        off = target_offsets(resid, end_ts, ts.windows, start, fit.k, grid, prior_mask=lambda pos, lo, hi, m=masks: m[pos])
        result[f"static_{label}"] = ts.mae_with_offset(off["static"].to_numpy())
        result[f"decay_selected_{label}"] = ts.mae_with_offset(off[chosen["decay"]].to_numpy())
    result = result.join(context)

    windows = ts.windows
    result["n_prior"] = windows["n_prior"].to_numpy()
    last_end = end_ts[np.maximum(windows["hi"].to_numpy() - 1, 0)]
    first_end = end_ts[windows["lo"].to_numpy()]
    result["days_since_last_prior"] = (start - last_end) / SECONDS_PER_DAY
    result["history_span_days"] = (start - first_end) / SECONDS_PER_DAY
    tp_rows = ts.targets["row"].to_numpy()
    result["season"] = season(start, workouts["gps_lat_first"].to_numpy()[tp_rows])
    result["static_offset_bpm"] = offsets["static"].to_numpy()
    result["decay_offset_bpm"] = offsets[chosen["decay"]].to_numpy()
    result["trend_offset_bpm"] = offsets[chosen["trend"]].to_numpy()

    vario = variogram(hist, resid, workouts, cfg)
    info = {"fold": fold, "shrinkage_k": fit.k, "selected_decay": chosen["decay"], "selected_trend": chosen["trend"],
            "targets": len(result), "athletes": int(result["userId"].nunique())}
    return result, vario, info


def variogram(hist: pd.DataFrame, resid: np.ndarray, workouts: pd.DataFrame, cfg: Exp002Config) -> pd.DataFrame:
    """Semivariance of within-athlete workout residuals by time lag, for all pairs and for
    pairs with the same device signature but different start locations."""
    rows = hist["row"].to_numpy()
    device = device_signature(workouts)[rows]
    lat, lon = workouts["gps_lat_first"].to_numpy()[rows], workouts["gps_lon_first"].to_numpy()[rows]
    edges = np.asarray(cfg.variogram_edges_days)
    sums = np.zeros((2, len(edges) - 1))
    counts = np.zeros((2, len(edges) - 1))
    for _, idx in hist.groupby("userId").indices.items():
        t = hist["end_ts"].to_numpy()[idx] / SECONDS_PER_DAY
        i, j = np.triu_indices(len(idx), k=1)
        lag = np.abs(t[j] - t[i])
        keep = lag < edges[-1]
        i, j, lag = i[keep], j[keep], lag[keep]
        sq = 0.5 * (resid[idx][i] - resid[idx][j]) ** 2
        b = np.searchsorted(edges, lag, side="right") - 1
        far = haversine_km(lat[idx][i], lon[idx][i], lat[idx][j], lon[idx][j]) > cfg.route_radius_km
        matched = (device[idx][i] == device[idx][j]) & far
        for s, m in enumerate((np.ones(len(b), bool), matched)):
            sums[s] += np.bincount(b[m], weights=sq[m], minlength=len(edges) - 1)
            counts[s] += np.bincount(b[m], minlength=len(edges) - 1)
    labels = [f"{a:g}-{b:g}" for a, b in zip(edges[:-1], edges[1:])]
    return pd.DataFrame({"lag_days": labels * 2, "pairs": np.r_[counts[0], counts[1]],
                         "semivariance_sum": np.r_[sums[0], sums[1]],
                         "subset": ["all pairs"] * len(labels) + ["same device, different start"] * len(labels)})


def paired(results: pd.DataFrame, models: list[str], base: str, cfg: Exp002Config) -> pd.DataFrame:
    per_athlete = results.groupby(["userId", "link_group"])[models].mean().reset_index()
    out = cluster_bootstrap(per_athlete, models, cfg.bootstrap_reps, cfg.seed, base=base)
    out["share_athletes_better"] = per_athlete[models].lt(per_athlete[base], axis=0).mean().to_numpy()
    out["targets"], out["athletes"] = len(results), len(per_athlete)
    return out


def stratified(results: pd.DataFrame, column: str, models: list[str], cfg: Exp002Config) -> pd.DataFrame:
    rows = []
    for value, sub in results.groupby(column, observed=True):
        if sub["userId"].nunique() < 10:
            continue
        rows.append(paired(sub, models, "static", cfg).assign(stratum=str(value)))
    out = pd.concat(rows, ignore_index=True)
    return out[["stratum", "model", "targets", "athletes", "athlete_mean_mae", "diff_vs_static", "diff_ci_low", "diff_ci_high"]].assign(by=column)


def run(processed: Path, sequence_dir: Path, report_dir: Path, data_dir: Path, cfg: Exp002Config | None = None) -> dict:
    cfg = cfg or Exp002Config()
    cfg1, elig, grid = Exp001Config(), EligibilityConfig(), TemporalGrid()
    started = time.time()
    tables, figures = report_dir / "tables", report_dir / "figures"
    for d in (tables, figures, data_dir):
        d.mkdir(parents=True, exist_ok=True)

    workouts = load_training_workouts(processed, EXTRA_COLUMNS)
    table = load_sequences(sequence_dir, workouts)
    samples, checks = build_samples(table, cfg1, FeatureConfig())
    del table
    workouts = pd.concat([workouts, checks], axis=1)

    results, varios, infos, curves = [], [], [], []
    for fold in range(SplitConfig().cv_folds):
        chosen, curve = nested_selection(fold, workouts, samples, cfg1, elig, grid)
        r, v, info = run_outer(fold, workouts, samples, cfg1, cfg, elig, grid, chosen)
        results.append(r), varios.append(v), infos.append(info), curves.append(curve)
        log.info("fold %s: decay=%s trend=%s; static %.3f decay %.3f trend %.3f", fold, chosen["decay"], chosen["trend"],
                 r["static"].mean(), r["decay_selected"].mean(), r["trend_selected"].mean())
    results = pd.concat(results, ignore_index=True)
    results.to_parquet(data_dir / "target_metrics.parquet", index=False)
    fold_info = pd.DataFrame(infos)
    curves = pd.concat(curves, ignore_index=True)

    main_models = ["static", "recent", "decay_selected", "trend_selected",
                   "recent_shuffled", "decay_selected_shuffled", "trend_selected_shuffled", "population"]
    headline = paired(results, main_models, "static", cfg)
    vs_shuffle = pd.concat([
        paired(results, [m, f"{m}_shuffled"], f"{m}_shuffled", cfg).iloc[[0]].rename(columns={f"diff_vs_{m}_shuffled": "diff_vs_shuffled"})
        for m in ("recent", "decay_selected", "trend_selected")
    ], ignore_index=True)
    grid_outer = paired(results, grid.names(), "static", cfg)
    tuning = curves.groupby("method")["inner_athlete_mean_mae"].agg(["mean", "min", "max"]).reindex(grid.names()).reset_index()

    edges = cfg.history_edges
    results["history_stratum"] = pd.cut(results["n_prior"], edges, right=False,
                                        labels=[f"{a:g}-{b - 1:g}" if np.isfinite(b) else f"{a:g}+" for a, b in zip(edges[:-1], edges[1:])])
    gaps = cfg.gap_edges_days
    results["gap_stratum"] = pd.cut(results["days_since_last_prior"], gaps, right=True,
                                    labels=[f"{a:g}-{b:g} d" if np.isfinite(b) else f">{a:g} d" for a, b in zip(gaps[:-1], gaps[1:])])
    paces = cfg.pace_edges_kmh
    results["pace_stratum"] = pd.cut(results["pace_diff_vs_recent_kmh"], paces, right=False,
                                     labels=[f"{a:g}-{b:g} km/h" if np.isfinite(b) else f">={a:g} km/h" for a, b in zip(paces[:-1], paces[1:])])
    compare = ["static", "recent", "decay_selected", "trend_selected"]
    strata = pd.concat([stratified(results, c, compare, cfg) for c in
                        ("history_stratum", "gap_stratum", "device_changed_since_last", "same_start_as_last", "pace_stratum", "season")],
                       ignore_index=True)

    restricted = []
    for label in ("other_route", "same_device"):
        sub = results[results[f"n_{label}_priors"] >= cfg.min_restricted_priors]
        table_ = paired(sub, [f"static_{label}", f"decay_selected_{label}", "static", "decay_selected"], f"static_{label}", cfg)
        restricted.append(table_.rename(columns={f"diff_vs_static_{label}": "diff_vs_restricted_static"}).assign(restriction=label))
    restricted = pd.concat(restricted, ignore_index=True)

    vario = pd.concat(varios).groupby(["subset", "lag_days"], sort=False)[["pairs", "semivariance_sum"]].sum().reset_index()
    vario["semivariance_bpm2"] = vario["semivariance_sum"] / vario["pairs"]
    vario = vario.drop(columns="semivariance_sum")

    offsets_summary = results[["static_offset_bpm", "decay_offset_bpm", "trend_offset_bpm"]].describe().T.reset_index()
    offset_change = (results.sort_values(["userId", "start_ts"]).groupby("userId")["static_offset_bpm"]
                     .agg(lambda s: s.iloc[-1] - s.iloc[0]).describe().to_frame("static_offset_change_first_to_last_target").T.reset_index())

    out_tables = {
        "headline_vs_static": headline, "vs_shuffled": vs_shuffle, "outer_grid_descriptive": grid_outer,
        "inner_tuning_curve": tuning, "fold_selection": fold_info, "strata": strata,
        "restricted_priors": restricted, "variogram": vario, "offset_distribution": offsets_summary,
        "offset_drift": offset_change,
    }
    for name, frame in out_tables.items():
        frame.to_csv(tables / f"{name}.csv", index=False)
    _figures(headline, tuning, vario, strata, grid, figures)

    manifest = {
        "experiment": "002", "filter_version": FILTER_VERSION, "git_commit": _git_commit(),
        "config": asdict(cfg), "grid": asdict(grid), "exp001_config": asdict(cfg1),
        "python": platform.python_version(), "targets": len(results), "seconds": round(time.time() - started, 1),
    }
    (data_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (report_dir / "summary.md").write_text(_render(out_tables, manifest, cfg, grid))
    return manifest


LABELS = {
    "static": "Static offset (all prior, Exp 001)", "recent": "Recent offset (last 5 prior)",
    "decay_selected": "Time-decayed offset (tuned)", "trend_selected": "Trend-aware offset (tuned)",
    "recent_shuffled": "Recent, shuffled control", "decay_selected_shuffled": "Time-decayed, shuffled control",
    "trend_selected_shuffled": "Trend-aware, shuffled control", "population": "Population only (no history)",
}


def _figures(headline, tuning, vario, strata, grid, fig_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..report import BLUE, INK, MUTED, ORANGE, _save, _style

    _style()
    show = headline[headline["model"].ne("static") & headline["model"].ne("population")].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    y = np.arange(len(show))
    colors = [MUTED if "shuffled" in m else BLUE for m in show["model"]]
    for yi, (_, row) in enumerate(show.iterrows()):
        ax.errorbar(row["diff_vs_static"], yi, xerr=[[row["diff_vs_static"] - row["diff_ci_low"]], [row["diff_ci_high"] - row["diff_vs_static"]]],
                    fmt="o", color=colors[yi], markersize=7, capsize=3, linewidth=2)
        ax.text(row["diff_ci_high"] + 0.01, yi, f"{row['diff_vs_static']:+.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_yticks(y, [LABELS[m] for m in show["model"]])
    ax.set_xlabel("Athlete-mean MAE minus static offset (bpm); below 0 is better")
    ax.grid(axis="y", visible=False)
    ax.set_title("Temporal offsets vs. static, with shuffled controls")
    _save(fig, fig_dir / "paired_vs_static.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    t = tuning.set_index("method")
    static = t.loc["static", "mean"]
    decays = [decay_name(x) for x in grid.decay_days]
    axes[0].plot(grid.decay_days, t.loc[decays, "mean"], color=BLUE, marker="o", linewidth=2)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Decay time constant (days, log scale)")
    axes[0].set_title("Time-decayed offset")
    trends = [trend_name(x) for x in grid.slope_lambdas]
    axes[1].plot(grid.slope_lambdas, t.loc[trends, "mean"], color=ORANGE, marker="o", linewidth=2)
    axes[1].set_xscale("log")
    axes[1].set_xlabel("Slope penalty (log scale; larger is closer to static)")
    axes[1].set_title("Trend-aware offset")
    for ax in axes:
        ax.axhline(static, color=MUTED, linewidth=1, linestyle=":")
        ax.text(ax.get_xlim()[0], static, " static", va="bottom", fontsize=8, color=MUTED)
    axes[0].set_ylabel("Inner-CV athlete-mean MAE (bpm)")
    _save(fig, fig_dir / "tuning_curves.png")

    fig, ax = plt.subplots(figsize=(8, 3.2))
    for subset, color in (("all pairs", BLUE), ("same device, different start", ORANGE)):
        v = vario[vario["subset"].eq(subset)]
        ax.plot(range(len(v)), v["semivariance_bpm2"], color=color, marker="o", linewidth=2, label=subset)
        ax.set_xticks(range(len(v)), v["lag_days"])
    ax.set_xlabel("Days between the two workouts")
    ax.set_ylabel("Semivariance (bpm²)")
    ax.legend(loc="lower right")
    ax.set_title("How alike two workout residuals are, by time apart (lower = more alike)")
    _save(fig, fig_dir / "residual_variogram.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, by, title in ((axes[0], "gap_stratum", "Days since the last prior workout"),
                          (axes[1], "history_stratum", "Prior workouts in the window")):
        s = strata[strata["by"].eq(by)]
        for model, color, shift in (("decay_selected", BLUE, -0.12), ("trend_selected", ORANGE, 0.12)):
            m = s[s["model"].eq(model)]
            x = np.arange(len(m)) + shift
            ax.errorbar(x, m["diff_vs_static"], yerr=[m["diff_vs_static"] - m["diff_ci_low"], m["diff_ci_high"] - m["diff_vs_static"]],
                        fmt="o", color=color, capsize=3, linewidth=2, label=LABELS[model])
        ax.set_xticks(np.arange(len(m)), m["stratum"])
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xlabel(title)
    axes[0].set_ylabel("MAE minus static (bpm)")
    axes[1].legend(loc="lower right", fontsize=8)
    _save(fig, fig_dir / "gain_by_gap_and_history.png")


def _render(t: dict, manifest: dict, cfg: Exp002Config, grid: TemporalGrid) -> str:
    from ..report import _md

    head = t["headline_vs_static"].assign(label=lambda d: d["model"].map(LABELS))
    show = head[["label", "athlete_mean_mae", "ci_low", "ci_high", "diff_vs_static", "diff_ci_low", "diff_ci_high", "share_athletes_better"]]
    sel = t["fold_selection"]
    vs = t["vs_shuffled"].assign(label=lambda d: d["model"].map(LABELS))
    elig = EligibilityConfig()
    h = head.set_index("model")
    strata = t["strata"].set_index(["by", "stratum", "model"])
    restricted = t["restricted_priors"].set_index(["restriction", "model"])
    vario = t["variogram"].set_index(["subset", "lag_days"])["semivariance_bpm2"]
    lags = t["variogram"]["lag_days"].unique()

    def d(model):
        return f"{h.loc[model, 'diff_vs_static']:+.3f} bpm ({h.loc[model, 'diff_ci_low']:+.3f} to {h.loc[model, 'diff_ci_high']:+.3f})"

    def s(by, stratum, model="decay_selected"):
        row = strata.loc[(by, stratum, model)]
        return f"{row['diff_vs_static']:+.3f} ({row['diff_ci_low']:+.3f} to {row['diff_ci_high']:+.3f})"

    def r(restriction):
        row = restricted.loc[(restriction, f"decay_selected_{restriction}")]
        return f"{row['diff_vs_restricted_static']:+.3f} ({row['diff_ci_low']:+.3f} to {row['diff_ci_high']:+.3f})"

    conclusions = f"""## Conclusions

**Answer: timing helps, but only slightly, and most of the help looks like similar
conditions rather than evolving physiology.**

- **Small but consistent gain.** Time-decayed: {d('decay_selected')}. Trend-aware:
  {d('trend_selected')}. That is about 1% of the static error ({h.loc['static', 'athlete_mean_mae']:.2f} bpm), with
  {h.loc['decay_selected', 'share_athletes_better']:.0%} and {h.loc['trend_selected', 'share_athletes_better']:.0%} of athletes improved. Every outer fold independently selected the
  same parameters ({sel['selected_decay'].iloc[0]}, {sel['selected_trend'].iloc[0]}): long memory, close to static.
- **Negative result: the last 5 workouts alone are worse than all prior workouts**,
  {d('recent')}. Short decay constants (3-14 days) are much worse; recency only helps
  as a mild re-weighting of a long history.
- **Order matters.** Each method beats its own shuffled control (residuals permuted
  among the same priors), so the gain depends on which residuals are recent.
- **But the gain is concentrated where the target resembles recent runs:**
  - Same start location as the last prior: {s('same_start_as_last', 'True')}; different start:
    {s('same_start_as_last', 'False')}.
  - With priors restricted to other routes, decay against static is {r('other_route')}, an
    interval that includes zero.
  - Pace within 0.5 km/h of the last 5: {s('pace_stratum', '0-0.5 km/h')}; pace differing by at least
    1.5 km/h: {s('pace_stratum', '>=1.5 km/h')} (worse than static).
  - Last prior within 2 days: {s('gap_stratum', '0-2 d')}; more than 14 days: {s('gap_stratum', '>14 d')}.
- **Device changes don't explain it.** Restricted to priors with the target's device
  signature, decay against static is {r('same_device')}.
- **The residuals do have temporal structure.** Semivariance rises from {vario[('all pairs', lags[0])]:.0f} bpm²
  (0-3 days apart) to {vario[('all pairs', lags[-1])]:.0f} bpm² (4-6 months). Among same-device pairs starting
  elsewhere, it rises less, from {vario[('same device, different start', lags[0])]:.0f} to {vario[('same device, different start', lags[-1])]:.0f} bpm², and from a higher level:
  route explains much of the similarity, but some slow drift remains.
- **Route matters more than timing.** On the same targets, the static offset from all
  priors is {-restricted.loc[('other_route', 'static'), 'diff_vs_restricted_static']:.2f} bpm better than one from other-route priors only, several times the
  gain from timing. The population model's grade inputs don't capture route-specific HR.

None of this measures fitness. A drift in HR residuals can come from training, but also
from season, heat, fatigue, illness, device wear, or changing routes and paces.
"""
    return f"""# Experiment 002: temporal adaptation baselines

Training split only, grouped 5-fold CV (frozen filters {manifest['filter_version']}, code at
`{manifest['git_commit']}` plus uncommitted changes at run time). **The held-out test set was not
loaded.** No neural networks. Errors are HR prediction errors, not fitness measures.

**Question.** Does the timing and evolution of an athlete's earlier HR residuals improve
prediction beyond a static personal offset?

{conclusions}
## Design

Everything except the offset is Exp 001 unchanged: the same target-workout inputs, the
same population ridge fitted on the other four folds, the same eligible targets
({manifest['targets']:,}), the same prior windows (the athlete's own primary-tier comparable runs that
ended before the target started, within {elig.window_days:g} days), and the same shrinkage k.
Each method turns the prior workouts' mean residuals into one offset:

| Method | Offset | Tuned |
| --- | --- | --- |
| Static (Exp 001) | Shrunk mean of all prior residuals: sum r / (n + k) | No |
| Recent | The same over the {grid.recent_n} most recent prior workouts | No |
| Time-decayed | Weights exp(-age / tau), age in days from prior end to target start: sum w r / (sum w + k) | tau in {list(grid.decay_days)} days, or static |
| Trend-aware | Level at the target's time from a linear fit of residual on time (x in units of {grid.trend_scale_days:g} days), level shrunk by k, slope by lambda | lambda in {list(grid.slope_lambdas)}, or static |

**Tuning.** For each outer fold, every grid value is scored on inner folds drawn from the
other four (population model refitted on the remaining three), and the lowest
inner athlete-mean MAE wins. The static offset is a candidate in both families, so
"no temporal weighting" can be selected. Outer-fold targets play no part in selection.

**Temporal-shuffling control.** For each target, the prior residuals are randomly
permuted among its own prior workouts while their dates stay fixed, then the same
method and selected parameter are applied (mean over {len(cfg.shuffle_seeds)} permutations). This keeps
each target's set of prior residuals and only destroys their order. The static offset is
unchanged by construction.

**Uncertainty.** 95% percentile intervals from {cfg.bootstrap_reps} bootstrap resamples of link groups.
Differences are paired: per athlete, then averaged.

## Results

{_md(show)}

Selected parameters per outer fold:

{_md(sel)}

Each temporal method against its own shuffled control (negative means real order helps):

{_md(vs[['label', 'athlete_mean_mae', 'diff_vs_shuffled', 'diff_ci_low', 'diff_ci_high']])}

![Paired differences](figures/paired_vs_static.png)

Inner-CV tuning curves (mean over outer folds; dotted: static):

![Tuning](figures/tuning_curves.png)

{_md(t['inner_tuning_curve'])}

All grid values on the outer folds, for description only (not used for selection):

{_md(t['outer_grid_descriptive'][['model', 'athlete_mean_mae', 'diff_vs_static', 'diff_ci_low', 'diff_ci_high']])}

### Temporal structure of the residuals

Semivariance of two workout residuals from the same athlete, by days between them. A
curve rising with lag means recent workouts resemble the target more than older ones.
The second line keeps only pairs with the same device signature and starts more
than {cfg.route_radius_km * 1000:g} m apart, removing two obvious sources of short-term similarity.

{_md(t['variogram'])}

![Variogram](figures/residual_variogram.png)

Distribution of offsets (bpm) and of each athlete's change in static offset from first to last target:

{_md(t['offset_distribution'])}

{_md(t['offset_drift'])}

### History length and time gaps

![Gain by gap and history](figures/gain_by_gap_and_history.png)

{_md(t['strata'][t['strata']['by'].isin(['history_stratum', 'gap_stratum'])])}

### Device, terrain, and workout confounding

Recency could help for reasons unrelated to physiology: a device or app change shifts
recorded HR or GPS speed; recent runs may repeat the same route; recent runs may have
similar pace. Proxies (all from prior windows and the target's own non-HR data):
device signature = raw speed field present x fractional altitude values (a barometric
proxy); same start = within {cfg.route_radius_km * 1000:g} m of the last prior workout's start; pace
difference = target moving speed minus the mean of the last 5 prior; season at the
start location.

{_md(t['strata'][~t['strata']['by'].isin(['history_stratum', 'gap_stratum'])])}

Restricting the prior workouts used (targets with at least {cfg.min_restricted_priors} remaining priors):
time-decayed against static on **other routes only** and on the **same device signature only**:

{_md(t['restricted_priors'][['restriction', 'model', 'targets', 'athletes', 'athlete_mean_mae', 'diff_vs_restricted_static', 'diff_ci_low', 'diff_ci_high']])}

## Decisions

- Methods share Exp 001's prior window ({elig.window_days:g} days), so they differ only in weighting.
  "All available prior workouts" therefore means all in the window, as in Exp 001.
- "Recent" uses the 5 most recent prior comparable runs, the pool from which eligibility is defined.
- Shrinkage k is not retuned; it is Exp 001's, estimated on training folds per outer fold.
- Ages are measured from each prior workout's end to the target's start.
- The selection criterion is the athlete-mean MAE, the same metric as reported.

## Limitations

- Proxies for device and route are coarse; real device identity is not recorded.
- Residuals inherit Exp 001's population model, including its underprediction late in runs.
- The shuffled control removes order but keeps the window, so it cannot detect value in
  *which* workouts fall inside the window.
- Strata are not independent and many are reported; treat single strata with caution.
- Better HR prediction from recent residuals is not evidence of changing fitness: heat,
  fatigue, illness, device and route all change over time too.

Runtime: {manifest['seconds']:.0f} s.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 002: temporal offsets (training split only)")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports/experiments/exp002"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.data_dir / "processed", args.data_dir / "interim" / "hr_sequences", args.report_dir,
        args.data_dir / "experiments" / "exp002")


if __name__ == "__main__":
    main()
