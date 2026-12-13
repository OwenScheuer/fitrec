"""Experiment 004 Models A and B: personal HR response by matching prior conditions.

Both models start from the population ridge's per-sample residual r = HR - ridge and
ask: how far above or below the population did this athlete run, in earlier
workouts, under conditions like the ones in this target sample?

Each prior workout j is reduced to a profile over a grid of cells (speed bands for
Model A; speed x grade x elapsed time for Model B): the share of its HR-weighted time
in each cell, p_jc, and that share times the cell's mean residual, q_jc. Each
workout therefore counts once, whatever its length. For a target, prior workouts are
weighted by omega_j = exp(-age_j / tau), times `route_weight` if the workout started
within the route radius of the target's start, and summed:

    S_c = sum_j omega_j p_jc,   R_c = sum_j omega_j q_jc.

S and R are smoothed across neighbouring cells with a Gaussian kernel (bandwidth in
cells, kernel peak 1), giving binned Nadaraya-Watson kernel regression. The athlete's
overall offset o = sum_c R_c / (sum_c S_c + k) is Exp 002's time-decayed offset, and
the estimate for cell c shrinks the local deviation from o toward zero:

    e_c = o + (R~_c - o S~_c) / (S~_c + kappa).

With kappa -> infinity this is the time-decayed offset. With no priors it is zero
(the population prediction). Prior workouts are the same as Model C's history tokens:
the athlete's own workouts that ended before the target started, newest first.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .features import FEATURES


@dataclass(frozen=True)
class CellGrid:
    """Cells from interior bin edges: speed (km/h), grade (fraction), elapsed (min)."""

    speed_edges: tuple
    grade_edges: tuple = ()
    elapsed_edges: tuple = ()

    @property
    def shape(self) -> tuple[int, int, int]:
        return len(self.speed_edges) + 1, len(self.grade_edges) + 1, len(self.elapsed_edges) + 1

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.shape))

    def index(self, X: np.ndarray, elapsed: np.ndarray) -> np.ndarray:
        """Cell of every sample, from its causal smoothed speed and grade and its elapsed time."""
        s = np.searchsorted(self.speed_edges, X[:, FEATURES.index("speed_120s")], side="right")
        g = np.searchsorted(self.grade_edges, X[:, FEATURES.index("grade_60s")], side="right")
        e = np.searchsorted(self.elapsed_edges, elapsed, side="right")
        n_s, n_g, n_e = self.shape
        return ((s * n_g + g) * n_e + e).astype(np.int32)


@dataclass(frozen=True)
class MatchParams:
    decay_days: float = 60.0
    route_weight: float = 1.0
    bandwidths: tuple = (1.0, 0.0, 0.0)  # cells, per axis (speed, grade, elapsed); 0 = no smoothing
    kappa: float = 1.0


def workout_profiles(cell: np.ndarray, resid: np.ndarray, w: np.ndarray, row: np.ndarray, n_rows: int, n_cells: int):
    """(p, q), each (n_rows, n_cells) float32: time share per cell, and share times mean residual."""
    w = w.astype(np.float64)
    ok = w > 0
    key = row[ok].astype(np.int64) * n_cells + cell[ok]
    time = np.bincount(key, weights=w[ok], minlength=n_rows * n_cells).reshape(n_rows, n_cells)
    rsum = np.bincount(key, weights=(w * np.where(ok, resid, 0.0))[ok], minlength=n_rows * n_cells).reshape(n_rows, n_cells)
    total = time.sum(axis=1, keepdims=True)
    total = np.where(total > 0, total, 1.0)
    return (time / total).astype(np.float32), (rsum / total).astype(np.float32)


def prior_weights(relation: np.ndarray, mask: np.ndarray, params: MatchParams) -> np.ndarray:
    """omega (n, T) from history relation features (log age, log distance, same start); 0 where masked."""
    age = np.expm1(relation[..., 0])
    omega = np.exp(-age / params.decay_days) * np.where(relation[..., 2] > 0.5, params.route_weight, 1.0)
    return np.where(mask, omega, 0.0)


def aggregate(p: np.ndarray, q: np.ndarray, index: np.ndarray, omega: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """S and R (n, n_cells) for histories `index` (n, T; -1 padded) weighted by `omega` (n, T)."""
    S = np.zeros((len(index), p.shape[1]))
    R = np.zeros_like(S)
    safe = np.where(index >= 0, index, 0)
    for k in range(index.shape[1]):
        wk = np.where(index[:, k] >= 0, omega[:, k], 0.0)[:, None]
        if not wk.any():
            continue
        S += wk * p[safe[:, k]]
        R += wk * q[safe[:, k]]
    return S, R


def _kernel(n: int, h: float) -> np.ndarray:
    if h <= 0:
        return np.eye(n)
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    return np.exp(-0.5 * (d / h) ** 2)


def smooth(A: np.ndarray, shape: tuple, bandwidths: tuple) -> np.ndarray:
    """Separable Gaussian smoothing of (n, n_cells) over the grid axes."""
    out = A.reshape(len(A), *shape)
    for axis, (n, h) in enumerate(zip(shape, bandwidths)):
        if h > 0 and n > 1:
            out = np.moveaxis(np.tensordot(out, _kernel(n, h), axes=([axis + 1], [0])), -1, axis + 1)
    return out.reshape(len(A), -1)


def offset(S: np.ndarray, R: np.ndarray, k: float) -> np.ndarray:
    """The time-decayed offset sum(omega r) / (sum(omega) + k), from unsmoothed S and R."""
    return R.sum(axis=1) / (S.sum(axis=1) + k)


def cell_estimates(S: np.ndarray, R: np.ndarray, grid: CellGrid, params: MatchParams, k: float) -> tuple[np.ndarray, np.ndarray]:
    """(estimate, support) per target and cell: e_c above, and the smoothed weight S~_c."""
    o = offset(S, R, k)[:, None]
    S_s, R_s = smooth(S, grid.shape, params.bandwidths), smooth(R, grid.shape, params.bandwidths)
    return o + (R_s - o * S_s) / (S_s + params.kappa), S_s


def usual_speed_range(S_speed: np.ndarray, speed_edges: tuple, lo_q: float = 0.05, hi_q: float = 0.95) -> np.ndarray:
    """Per target, speed-bin range [first, last] holding the central 90% of prior time (unweighted priors).

    `S_speed` is (n, n_speed_bins) from a speed-only grid with omega = 1. Bins are
    inclusive; a target without priors gets an empty range (-1, -1).
    """
    total = S_speed.sum(axis=1, keepdims=True)
    cdf = np.cumsum(S_speed, axis=1) / np.where(total > 0, total, 1.0)
    first = (cdf < lo_q).sum(axis=1)
    last = np.minimum((cdf < hi_q).sum(axis=1), S_speed.shape[1] - 1)
    empty = total[:, 0] <= 0
    return np.column_stack([np.where(empty, -1, first), np.where(empty, -1, last)])
