"""Baselines for per-sample heart rate in a target workout.

1. Population: weighted ridge regression on the target workout's own inputs, fitted
   on other athletes (training folds). No athlete identity.
2. Personalized: population prediction plus the athlete's mean residual over prior
   workouts, shrunk toward zero.
3. Recent HR: mean HR of the athlete's most recent prior workouts, constant over the
   target workout.

Prior workouts are the athlete's own workouts that ended at or before the target's
start, within the eligibility window. Nothing from the target workout's HR, and
nothing after its start, enters any prediction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SECONDS_PER_DAY


@dataclass
class Ridge:
    """Weighted ridge regression with standardization fitted on the training data only."""

    lam: float = 1.0
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    coef_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, w: np.ndarray, chunk: int = 2_000_000) -> "Ridge":
        keep = w > 0
        total = w[keep].sum()
        self.mean_ = np.zeros(X.shape[1])
        second = np.zeros(X.shape[1])
        for start in range(0, len(X), chunk):
            sl = slice(start, start + chunk)
            ws, xs = w[sl][keep[sl]], X[sl][keep[sl]].astype(np.float64)
            self.mean_ += ws @ xs
            second += ws @ (xs**2)
        self.mean_ /= total
        self.scale_ = np.sqrt(np.maximum(second / total - self.mean_**2, 1e-12))
        p = X.shape[1] + 1
        xtx, xty = np.zeros((p, p)), np.zeros(p)
        for start in range(0, len(X), chunk):
            sl = slice(start, start + chunk)
            m = keep[sl]
            z = self._design(X[sl][m])
            ws = w[sl][m]
            xtx += z.T @ (z * ws[:, None])
            xty += z.T @ (ws * y[sl][m])
        penalty = self.lam * total / len(X) * np.eye(p)
        penalty[0, 0] = 0.0  # intercept unpenalized
        self.coef_ = np.linalg.solve(xtx + penalty, xty)
        return self

    def _design(self, X: np.ndarray) -> np.ndarray:
        z = (X.astype(np.float64) - self.mean_) / self.scale_
        return np.hstack([np.ones((len(z), 1)), np.nan_to_num(z)])

    def predict(self, X: np.ndarray, chunk: int = 2_000_000) -> np.ndarray:
        return np.concatenate([self._design(X[s:s + chunk]) @ self.coef_ for s in range(0, len(X), chunk)])


def shrinkage_k(workout_residuals: pd.DataFrame) -> float:
    """Empirical-Bayes shrinkage, in workouts, from per-workout mean residuals.

    k = within-athlete variance of workout residuals / between-athlete variance of
    true athlete offsets. Estimated by one-way random-effects moments.
    """
    g = workout_residuals.groupby("userId")["resid"]
    n, means = g.size(), g.mean()
    within = ((workout_residuals["resid"] - workout_residuals["userId"].map(means)) ** 2).sum() / (n.sum() - len(n))
    n0 = (n.sum() - (n**2).sum() / n.sum()) / (len(n) - 1)
    between = max(means.var(ddof=1) - within / n0, 1e-9)
    return float(within / between)


def prior_windows(history: pd.DataFrame, targets: pd.DataFrame, window_days: float) -> pd.DataFrame:
    """For each target, the slice of its athlete's history ended in (start - window, start].

    `history` has userId, end_ts, sorted within athlete by end_ts. Returns, on
    the targets' index, positions into `history` [lo, hi) and the count.
    """
    lo = np.zeros(len(targets), dtype=np.int64)
    hi = np.zeros(len(targets), dtype=np.int64)
    window = window_days * SECONDS_PER_DAY
    by_user = {u: (g.index.to_numpy(), g["end_ts"].to_numpy()) for u, g in history.groupby("userId", sort=False)}
    for pos, (user, start) in enumerate(zip(targets["userId"].to_numpy(), targets["start_ts"].to_numpy())):
        if user not in by_user:
            continue
        rows, ends = by_user[user]
        hi[pos] = rows[0] + np.searchsorted(ends, start, side="right")
        lo[pos] = rows[0] + np.searchsorted(ends, start - window, side="right")
    return pd.DataFrame({"lo": lo, "hi": hi, "n_prior": hi - lo}, index=targets.index)


def recent_mean(values: np.ndarray, windows: pd.DataFrame, max_prior: int | None) -> tuple[np.ndarray, np.ndarray]:
    """(sum, count) of `values` over the most recent `max_prior` rows of each window."""
    prefix = np.r_[0.0, np.cumsum(values)]
    hi = windows["hi"].to_numpy()
    lo = windows["lo"].to_numpy() if max_prior is None else np.maximum(windows["lo"].to_numpy(), hi - max_prior)
    return prefix[hi] - prefix[lo], (hi - lo).astype(float)


def personalized_offset(resid: np.ndarray, windows: pd.DataFrame, k: float, max_prior: int | None) -> np.ndarray:
    """Shrunk mean of prior workout residuals: sum / (n + k). Zero with no prior workouts."""
    total, count = recent_mean(resid, windows, max_prior)
    return total / (count + k)


def recent_hr(hr_means: np.ndarray, windows: pd.DataFrame, max_prior: int) -> np.ndarray:
    """Mean of prior workout mean HRs, most recent `max_prior`. NaN with no prior workouts."""
    total, count = recent_mean(hr_means, windows, max_prior)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)
