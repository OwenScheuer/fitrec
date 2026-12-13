"""Temporal personalized offsets from an athlete's prior workout residuals.

Each method maps a target's prior window, the residuals r_j of the population
model on the athlete's earlier workouts and their ages a_j (days from each prior
workout's end to the target's start, all >= 0), to one offset added to the
population prediction. Shrinkage k (in workouts) is the same as Exp 001's.

- static:  sum(r) / (n + k)                                  (Exp 001 `personal_all`)
- recent:  the same over the `recent_n` most recent workouts
- decay:   sum(w r) / (sum(w) + k), w = exp(-a / tau)        (tau = inf is static)
- trend:   level at the target's time from a shrunk linear fit of r on time:
           minimize sum (r - a0 - b x)^2 + k a0^2 + lam b^2, x = -a / scale_days
           (lam = inf is static)

Only prior windows are used, so later workouts and the target's HR never enter.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SECONDS_PER_DAY


@dataclass(frozen=True)
class TemporalGrid:
    decay_days: tuple = (3.0, 7.0, 14.0, 30.0, 60.0, 120.0, 240.0)
    slope_lambdas: tuple = (0.1, 1.0, 10.0, 100.0, 1000.0)
    trend_scale_days: float = 30.0
    recent_n: int = 5

    def names(self) -> list[str]:
        return (["static", "recent"] + [decay_name(t) for t in self.decay_days]
                + [trend_name(lam) for lam in self.slope_lambdas])


def decay_name(tau: float) -> str:
    return f"decay_{tau:g}d"


def trend_name(lam: float) -> str:
    return f"trend_lam{lam:g}"


def window_offsets(r: np.ndarray, age_days: np.ndarray, k: float, grid: TemporalGrid) -> np.ndarray:
    """Offsets for one target, in the order of `grid.names()`. `r` and ages are oldest first."""
    n = len(r)
    if n == 0:
        return np.zeros(len(grid.names()))
    total = r.sum()
    out = [total / (n + k), r[-grid.recent_n:].sum() / (min(n, grid.recent_n) + k)]
    taus = np.asarray(grid.decay_days)
    w = np.exp(-age_days[None, :] / taus[:, None])
    out.extend((w @ r) / (w.sum(axis=1) + k))
    x = -age_days / grid.trend_scale_days
    sx, sxx, sxr = x.sum(), (x * x).sum(), (x * r).sum()
    for lam in grid.slope_lambdas:
        a11 = sxx + lam
        det = (n + k) * a11 - sx * sx
        out.append((total * a11 - sx * sxr) / det)
    return np.asarray(out)


def target_offsets(
    resid: np.ndarray, end_ts: np.ndarray, windows: pd.DataFrame, target_start: np.ndarray, k: float,
    grid: TemporalGrid, prior_mask=None, rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Offsets for every target (rows) and method (columns).

    `resid` and `end_ts` are aligned with the history that `windows` indexes.
    `prior_mask(target_pos, lo, hi)` may return a boolean mask restricting the priors
    used. With `rng`, residuals are permuted among each target's own priors while
    their times stay fixed: the temporal-shuffling control.
    """
    names = grid.names()
    out = np.zeros((len(windows), len(names)))
    lo_all, hi_all = windows["lo"].to_numpy(), windows["hi"].to_numpy()
    for pos, (lo, hi) in enumerate(zip(lo_all, hi_all)):
        r = resid[lo:hi]
        age = (target_start[pos] - end_ts[lo:hi]) / SECONDS_PER_DAY
        if prior_mask is not None:
            keep = prior_mask(pos, lo, hi)
            r, age = r[keep], age[keep]
        if rng is not None:
            r = rng.permutation(r)
        out[pos] = window_offsets(r, age, k, grid)
    return pd.DataFrame(out, columns=names, index=windows.index)
