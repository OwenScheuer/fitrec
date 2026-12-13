"""Model D: a route- and pace-aware personalized linear residual model.

On top of the Exp 001 population ridge, each target gets its own linear correction
in speed, grade, and elapsed time, fitted by weighted ridge regression to the
residuals of the athlete's prior workouts:

    theta = (sum_j omega_j M_j + diag(k, lam, lam, lam))^-1  sum_j omega_j m_j

with M_j and m_j the time-weighted means of u u^T and u r within prior workout j,
u = [1, speed, grade, elapsed] (centred and scaled), r the population residual.
Each prior workout counts once, whatever its length. omega_j = exp(-age_j / tau),
multiplied by `route_weight` if the prior workout started within the route radius
of the target's start. With route_weight = 1 and lam -> inf this is Exp 002's
time-decayed offset.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SECONDS_PER_DAY
from ..sequences import haversine_km
from .features import FEATURES


@dataclass(frozen=True)
class PersonalLinearConfig:
    decay_days: float = 60.0
    route_radius_km: float = 0.5
    route_weights: tuple = (1.0, 3.0, 10.0)
    slope_lambdas: tuple = (1.0, 10.0, 100.0, np.inf)


def design(X: np.ndarray) -> np.ndarray:
    """u per sample: intercept, speed (per 2 km/h around 10), grade (per 3%), elapsed (per 30 min around 30)."""
    speed = (X[:, FEATURES.index("speed_120s")] - 10.0) / 2.0
    grade = X[:, FEATURES.index("grade_60s")] / 0.03
    elapsed = (X[:, FEATURES.index("elapsed_min")] - 30.0) / 30.0
    return np.column_stack([np.ones(len(X)), speed, grade, elapsed]).astype(np.float64)


def workout_moments(u: np.ndarray, resid: np.ndarray, w: np.ndarray, row: np.ndarray, n_rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Per workout: time-weighted mean of u u^T (n, 4, 4) and of u r (n, 4)."""
    w = w.astype(np.float64)
    den = np.bincount(row, weights=w, minlength=n_rows)
    den = np.where(den > 0, den, np.nan)
    p = u.shape[1]
    M = np.zeros((n_rows, p, p))
    for a in range(p):
        for b in range(a, p):
            M[:, a, b] = M[:, b, a] = np.bincount(row, weights=w * u[:, a] * u[:, b], minlength=n_rows) / den
    m = np.column_stack([np.bincount(row, weights=w * u[:, a] * resid, minlength=n_rows) / den for a in range(p)])
    return np.nan_to_num(M), np.nan_to_num(m)


def personal_coefficients(
    M: np.ndarray, m: np.ndarray, history: pd.DataFrame, windows: pd.DataFrame, targets: pd.DataFrame,
    k: float, cfg: PersonalLinearConfig, route_weight: float, lam: float, max_prior: int | None = None,
) -> np.ndarray:
    """theta per target (n_targets, 4). `M`, `m` are aligned with `history` (positional)."""
    end = history["end_ts"].to_numpy()
    lat, lon = history["gps_lat_first"].to_numpy(), history["gps_lon_first"].to_numpy()
    start = targets["start_ts"].to_numpy()
    t_pos = targets.index.to_numpy()
    p = M.shape[1]
    penalty = np.diag([k] + [lam if np.isfinite(lam) else 1e12] * (p - 1))
    out = np.zeros((len(targets), p))
    for i, (lo, hi) in enumerate(zip(windows["lo"].to_numpy(), windows["hi"].to_numpy())):
        if max_prior is not None:
            lo = max(lo, hi - max_prior)
        if hi <= lo:
            continue
        age = (start[i] - end[lo:hi]) / SECONDS_PER_DAY
        omega = np.exp(-age / cfg.decay_days)
        if route_weight != 1.0:
            dist = haversine_km(lat[t_pos[i]], lon[t_pos[i]], lat[lo:hi], lon[lo:hi])
            omega = omega * np.where(dist <= cfg.route_radius_km, route_weight, 1.0)
        A = np.tensordot(omega, M[lo:hi], axes=1) + penalty
        out[i] = np.linalg.solve(A, omega @ m[lo:hi])
    return out
