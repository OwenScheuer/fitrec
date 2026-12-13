"""Per-sample prediction inputs for one workout, from its own signals only.

Workouts are held as padded 2-D arrays (workout x sample position), so that
the time-ordered smoothing can step through sample positions for all workouts
at once. Every input at sample i uses samples 0..i of the same workout and
never heart rate. Intervals come from the actual timestamps and are never
assumed fixed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyarrow as pa

from ..config import QualityConfig
from ..sequences import haversine_km

FEATURES = (
    "elapsed_min", "elapsed_min_sq",
    "speed_30s", "speed_120s", "speed_600s", "speed_120s_sq",
    "grade_60s", "grade_300s", "grade_60s_x_speed_120s", "speed_600s_x_elapsed_min",
)


@dataclass(frozen=True)
class FeatureConfig:
    speed_taus_s: tuple = (30.0, 120.0, 600.0)
    grade_taus_s: tuple = (60.0, 300.0)
    # Segments faster than this are GPS jumps, as in the quality rules.
    jump_speed_kmh: float = QualityConfig().jump_speed_kmh["run"]
    # Grade is undefined over less horizontal distance than this.
    min_grade_distance_m: float = 1.0
    max_abs_grade: float = 0.5
    hr_min_bpm: float = QualityConfig().hr_min_bpm
    hr_max_bpm: float = QualityConfig().hr_max_bpm


def padded(column: pa.ChunkedArray | pa.Array, width: int) -> np.ndarray:
    """A list column as a (rows, width) float64 array, NaN-padded. Null lists become all-NaN rows."""
    array = column.combine_chunks() if isinstance(column, pa.ChunkedArray) else column
    out = np.full((len(array), width), np.nan)
    offsets = array.offsets.to_numpy()
    values = array.values.to_numpy(zero_copy_only=False).astype(np.float64)
    lengths = np.diff(offsets)
    valid = ~array.is_null().to_numpy(zero_copy_only=False)
    rows = np.repeat(np.arange(len(array)), lengths)
    cols = np.arange(lengths.sum()) - np.repeat(offsets[:-1] - offsets[0], lengths)
    keep = np.repeat(valid, lengths)
    out[rows[keep], cols[keep]] = values[offsets[0]:offsets[-1]][keep]
    return out


def ewm_irregular(x: np.ndarray, dt: np.ndarray, tau_s: float) -> np.ndarray:
    """Causal exponential smoothing along axis 1 with irregular intervals.

    s_i = s_{i-1} + (1 - exp(-dt_i / tau)) * (x_i - s_{i-1}), starting from 0. A NaN
    input holds the previous value. Positions after a workout's end stay NaN.
    """
    out = np.full(x.shape, np.nan)
    state = np.zeros(x.shape[0])
    for i in range(x.shape[1]):
        alpha = 1 - np.exp(-np.nan_to_num(dt[:, i], nan=0.0) / tau_s)
        step = np.where(np.isnan(x[:, i]), 0.0, alpha * (x[:, i] - state))
        state = state + step
        out[:, i] = np.where(np.isnan(dt[:, i]), np.nan, state)
    return out


def segment_signals(ts, lat, lon, alt, cfg: FeatureConfig) -> dict:
    """Speed and grade of the segment ending at each sample (NaN at sample 0 and where undefined)."""
    n_rows = ts.shape[0]
    pad = np.full((n_rows, 1), np.nan)
    dt = np.diff(ts, axis=1)
    km = haversine_km(lat[:, :-1], lon[:, :-1], lat[:, 1:], lon[:, 1:])
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, km / dt * 3600, np.nan)
        jump = speed > cfg.jump_speed_kmh
        speed = np.where(jump, np.nan, speed)
        metres = km * 1000
        grade = np.where(~jump & (metres >= cfg.min_grade_distance_m), np.diff(alt, axis=1) / metres, np.nan)
    grade = np.clip(grade, -cfg.max_abs_grade, cfg.max_abs_grade)
    # Interval ending at each sample; 0 at the first sample, NaN past the end.
    dt_full = np.hstack([np.where(np.isnan(ts[:, :1]), np.nan, 0.0), np.where(dt > 0, dt, 0.0)])
    dt_full[np.isnan(ts)] = np.nan
    return {"dt": dt_full, "speed": np.hstack([pad, speed]), "grade": np.hstack([pad, grade])}


def sample_weights(ts: np.ndarray) -> np.ndarray:
    """Time each sample represents: half the interval on each side, from actual timestamps."""
    gaps = np.clip(np.diff(ts, axis=1), 0, None)
    before = np.hstack([np.zeros((ts.shape[0], 1)), np.nan_to_num(gaps)])
    after = np.hstack([np.nan_to_num(gaps), np.zeros((ts.shape[0], 1))])
    w = (before + after) / 2
    w[np.isnan(ts)] = 0.0
    return w


def build_inputs(ts, lat, lon, alt, cfg: FeatureConfig | None = None) -> np.ndarray:
    """(rows, width, len(FEATURES)) float32 inputs. `ts` is in seconds, NaN-padded."""
    cfg = cfg or FeatureConfig()
    seg = segment_signals(ts, lat, lon, alt, cfg)
    elapsed = (ts - ts[:, :1]) / 60
    speeds = {tau: ewm_irregular(seg["speed"], seg["dt"], tau) for tau in cfg.speed_taus_s}
    grades = {tau: ewm_irregular(seg["grade"], seg["dt"], tau) for tau in cfg.grade_taus_s}
    v30, v120, v600 = (speeds[t] for t in cfg.speed_taus_s)
    g60, g300 = (grades[t] for t in cfg.grade_taus_s)
    columns = (elapsed, elapsed**2, v30, v120, v600, v120**2, g60, g300, g60 * v120, v600 * elapsed)
    return np.stack(columns, axis=-1).astype(np.float32)


def hr_scoring_weights(hr: np.ndarray, ts: np.ndarray, cfg: FeatureConfig | None = None) -> np.ndarray:
    """Time weights for fitting and scoring; zero where the HR reading is invalid."""
    cfg = cfg or FeatureConfig()
    valid = (hr >= cfg.hr_min_bpm) & (hr <= cfg.hr_max_bpm)
    return np.where(valid, sample_weights(ts), 0.0)
