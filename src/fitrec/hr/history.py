"""History tokens: one summary vector per prior workout, from its own measurements.

A token describes what happened in an earlier workout (its HR, and the workload that
produced it) plus how it relates to the target (how long ago it ended, and how far its
start was from the target's start). Tokens are built only for workouts that ended
before the target started (see `history_index`), so later workouts never enter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import SECONDS_PER_DAY
from ..sequences import haversine_km
from .baselines import prior_windows
from .features import FEATURES

SPEED_BANDS_KMH = (0.0, 8.0, 10.0, 12.0, np.inf)
WORKOUT_FIELDS = (
    "hr_mean", "hr_early", "hr_late",
    *(f"hr_band{i}" for i in range(len(SPEED_BANDS_KMH) - 1)),
    "speed_mean", "grade_mean", "duration_min",
    *(f"share_band{i}" for i in range(len(SPEED_BANDS_KMH) - 1)),
)
HR_FIELDS = tuple(f for f in WORKOUT_FIELDS if f.startswith("hr_"))
RELATION_FIELDS = ("log_age_days", "log_start_km", "same_start")
TOKEN_FIELDS = WORKOUT_FIELDS + RELATION_FIELDS


def _weighted_mean(values, weights, rows, n_rows):
    num = np.bincount(rows, weights=weights * values, minlength=n_rows)
    den = np.bincount(rows, weights=weights, minlength=n_rows)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, den


def workout_summaries(hr: np.ndarray, X: np.ndarray, w: np.ndarray, row: np.ndarray, elapsed: np.ndarray, n_rows: int) -> pd.DataFrame:
    """Per-workout summary of HR and workload. `hr` may be measured or predicted HR.

    Early HR is the 5-15 minute mean, late HR the mean over the last 15 minutes. A speed
    band with no time gets the workout's mean HR so missing bands carry no signal;
    band time shares say how much each band was used.
    """
    w = w.astype(np.float64)
    hr = hr.astype(np.float64)
    speed = X[:, FEATURES.index("speed_120s")].astype(np.float64)
    grade = X[:, FEATURES.index("grade_60s")].astype(np.float64)
    duration = np.zeros(n_rows)
    np.maximum.at(duration, row, elapsed.astype(np.float64))
    hr_mean, total = _weighted_mean(hr, w, row, n_rows)
    early = (elapsed >= 5) & (elapsed < 15)
    late = elapsed >= duration[row] - 15
    out = {
        "hr_mean": hr_mean,
        "hr_early": _weighted_mean(hr, w * early, row, n_rows)[0],
        "hr_late": _weighted_mean(hr, w * late, row, n_rows)[0],
    }
    band = np.searchsorted(SPEED_BANDS_KMH, speed, side="right") - 1
    shares = {}
    for b in range(len(SPEED_BANDS_KMH) - 1):
        in_band = band == b
        mean_b, time_b = _weighted_mean(hr, w * in_band, row, n_rows)
        out[f"hr_band{b}"] = np.where(time_b > 0, mean_b, hr_mean)
        with np.errstate(invalid="ignore", divide="ignore"):
            shares[f"share_band{b}"] = time_b / total
    out["speed_mean"] = _weighted_mean(speed, w, row, n_rows)[0]
    out["grade_mean"] = _weighted_mean(grade, w, row, n_rows)[0]
    out["duration_min"] = duration
    out.update(shares)
    frame = pd.DataFrame(out)[list(WORKOUT_FIELDS)]
    frame["hr_early"] = frame["hr_early"].fillna(frame["hr_mean"])
    frame["hr_late"] = frame["hr_late"].fillna(frame["hr_mean"])
    return frame


def history_index(workouts: pd.DataFrame, window_days: float, max_tokens: int) -> tuple[np.ndarray, np.ndarray]:
    """For every workout, rows of its most recent prior workouts (newest first), -1 padded.

    Priors are the athlete's workouts in `workouts` that ended at or before this one
    started, within the window: the same rule as eligibility and Exp 001. `workouts`
    must have a RangeIndex sorted by athlete then end time. Returns (index, n_prior),
    where n_prior counts all priors in the window, even beyond `max_tokens`.
    """
    windows = prior_windows(workouts, workouts, window_days)
    lo, hi = windows["lo"].to_numpy(), windows["hi"].to_numpy()
    index = np.full((len(workouts), max_tokens), -1, dtype=np.int64)
    for k in range(max_tokens):
        pos = hi - 1 - k
        index[:, k] = np.where(pos >= lo, pos, -1)
    return index, (hi - lo)


def relation_features(workouts: pd.DataFrame, index: np.ndarray, route_radius_km: float) -> np.ndarray:
    """(n_workouts, max_tokens, 3): log age in days, log start distance, same-start flag."""
    valid = index >= 0
    safe = np.where(valid, index, 0)
    start = workouts["start_ts"].to_numpy()
    end = workouts["end_ts"].to_numpy()
    age = np.clip((start[:, None] - end[safe]) / SECONDS_PER_DAY, 0, None)
    lat, lon = workouts["gps_lat_first"].to_numpy(), workouts["gps_lon_first"].to_numpy()
    dist = haversine_km(lat[:, None], lon[:, None], lat[safe], lon[safe])
    dist = np.where(np.isfinite(dist), dist, 50.0)
    out = np.stack([np.log1p(age), np.log1p(np.minimum(dist, 50.0)), (dist <= route_radius_km).astype(float)], axis=-1)
    out[~valid] = 0.0
    return out
