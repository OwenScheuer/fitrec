"""Longitudinal coverage statistics.

Two different kinds of output, which must not be mixed in modelling:

* `history_features` is causal. Each workout sees only strictly earlier ones,
  so these can be used as features.
* `prior_eligibility` is causal too, and is the only athlete selection to use
  when building prediction points.
* `athlete_coverage` is retrospective. It summarizes whole histories, including
  later data, and is for description only. Selecting athletes with it would
  condition on their continuing to train.

Times use `start_ts_utc`, the metadata start, which the evidence supports as
true UTC. The HR epochs carry a +7/+8 h shift. Athlete local time is unavailable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import SECONDS_PER_DAY, CoverageConfig, EligibilityConfig


def history_features(df: pd.DataFrame, group: list[str], prefix: str) -> pd.DataFrame:
    """Causal history features over the rows of `df`, returned on the same index.

    A workout starting in the same second as another isn't counted as prior.
    """
    columns = [f"{prefix}_prior_n", f"{prefix}_days_since_prior", f"{prefix}_days_since_first", f"{prefix}_prior_n_90d"]
    out = pd.DataFrame(index=df.index, columns=columns, dtype="float64")
    for _, sub in df.groupby(group, sort=False):
        sub = sub.sort_values(["start_ts_utc", "id"])
        ts = sub["start_ts_utc"].to_numpy(dtype=np.int64)
        prior = np.searchsorted(ts, ts, side="left")
        window = prior - np.searchsorted(ts, ts - 90 * SECONDS_PER_DAY, side="left")
        since_prior = np.full(ts.size, np.nan)
        has_prior = prior > 0
        since_prior[has_prior] = (ts[has_prior] - ts[prior[has_prior] - 1]) / SECONDS_PER_DAY
        since_first = np.where(has_prior, (ts - ts[0]) / SECONDS_PER_DAY, np.nan)
        out.loc[sub.index, columns] = np.column_stack([prior, since_prior, since_first, window])
    return out


def prior_eligibility(df: pd.DataFrame, cfg: EligibilityConfig | None = None) -> pd.DataFrame:
    """Causal eligibility of each workout in `df` as a prediction point.

    `df` holds one athlete-level population (for example primary-tier comparable
    runs). A workout at start time t sees only workouts in `df` by the same athlete
    that ended at or before t, so a run still in progress at t isn't counted.
    Returns, on the same index: prior runs ended inside the window, days since the
    most recent prior end, and whether both thresholds are met.
    """
    cfg = cfg or EligibilityConfig()
    window_s = cfg.window_days * SECONDS_PER_DAY
    columns = ["elig_prior_n_window", "elig_days_since_prior_end"]
    out = pd.DataFrame(index=df.index, columns=columns, dtype="float64")
    for _, sub in df.groupby("userId", sort=False):
        starts = sub["start_ts_utc"].to_numpy(dtype=np.float64)
        ends = np.sort(starts + sub["span_s"].to_numpy(dtype=np.float64))
        ended = np.searchsorted(ends, starts, side="right")
        in_window = ended - np.searchsorted(ends, starts - window_s, side="right")
        since = np.full(starts.size, np.nan)
        has_prior = ended > 0
        since[has_prior] = (starts[has_prior] - ends[ended[has_prior] - 1]) / SECONDS_PER_DAY
        out.loc[sub.index, columns] = np.column_stack([in_window, since])
    out["eligible"] = (out["elig_prior_n_window"] >= cfg.min_prior_in_window) & (
        out["elig_days_since_prior_end"] <= cfg.max_days_since_prior
    )
    return out


def longest_continuous(ts_days: np.ndarray, max_gap_days: float) -> tuple[float, int, int]:
    """Longest stretch with no gap above `max_gap_days`: (span_days, n_workouts, start position)."""
    if ts_days.size == 0:
        return 0.0, 0, 0
    breaks = np.flatnonzero(np.diff(ts_days) > max_gap_days)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, ts_days.size - 1]
    spans = ts_days[ends] - ts_days[starts]
    best = int(np.argmax(spans))
    return float(spans[best]), int(ends[best] - starts[best] + 1), int(starts[best])


def _coverage_row(ts: np.ndarray, cov: CoverageConfig) -> dict:
    ts = np.sort(ts)
    days = ts / SECONDS_PER_DAY
    gaps = np.diff(days)
    months = pd.to_datetime(ts, unit="s", utc=True).strftime("%Y-%m")
    span, n_cont, cont_start = longest_continuous(days, cov.continuous_max_gap_days)
    return {
        "n_workouts": int(ts.size),
        "first_ts": int(ts[0]),
        "last_ts": int(ts[-1]),
        "span_days": float(days[-1] - days[0]),
        "n_calendar_months": int(months.nunique()),
        "median_gap_days": float(np.median(gaps)) if gaps.size else np.nan,
        "max_gap_days": float(gaps.max()) if gaps.size else np.nan,
        "longest_continuous_span_days": span,
        "n_in_longest_continuous": n_cont,
        "continuous_start_ts": int(ts[cont_start]),
        "continuous_end_ts": int(ts[cont_start + n_cont - 1]),
    }


def athlete_coverage(df: pd.DataFrame, group: list[str], cov: CoverageConfig | None = None) -> pd.DataFrame:
    """Retrospective per-group coverage for the workouts in `df`."""
    cov = cov or CoverageConfig()
    rows = [
        {**dict(zip(group, key if isinstance(key, tuple) else (key,))), **_coverage_row(sub.to_numpy(dtype=np.int64), cov)}
        for key, sub in df.dropna(subset=["start_ts_utc"]).groupby(group, sort=True)["start_ts_utc"]
    ]
    columns = group + ["n_workouts", "first_ts", "last_ts", "span_days", "n_calendar_months", "median_gap_days", "max_gap_days", "longest_continuous_span_days", "n_in_longest_continuous", "continuous_start_ts", "continuous_end_ts"]
    return pd.DataFrame(rows, columns=columns)


def distribution(values: pd.Series) -> dict:
    """Quantiles of a per-athlete count or span."""
    if values.empty:
        return {k: np.nan for k in ("min", "p10", "p25", "median", "p75", "p90", "max", "mean")}
    q = values.quantile([0, 0.1, 0.25, 0.5, 0.75, 0.9, 1])
    return {
        "min": q.iloc[0], "p10": q.iloc[1], "p25": q.iloc[2], "median": q.iloc[3],
        "p75": q.iloc[4], "p90": q.iloc[5], "max": q.iloc[6], "mean": values.mean(),
    }
