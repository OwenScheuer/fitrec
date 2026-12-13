"""Exp 010 inputs: VO2-free submaximal features and the ACSM extrapolation, from the input window.

Breaths are read with only the time, speed and HR columns, and only for development tests:
the gas columns (VO2, VCO2, VE, RR) are never parsed, and rows of sealed tests are dropped as
the file is parsed. The cutoff is computed causally from HR alone, so no breath after it can
change any feature (tested).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import MALAGA_DIR, protocol_type, tanaka

BREATH_COLUMNS = ["time", "Speed", "HR", "ID_test"]
FEATURES = ["hr_start", "hr_slope", "speed_at_cutoff", "protocol_ramp"]


def load_dev_breaths(raw_dir: Path, dev_tests: set[str], hr_range: tuple, chunksize: int = 100_000) -> dict[str, pd.DataFrame]:
    """Cleaned breaths of the given tests only, keyed by ID_test. Same HR cleaning as Exp 009:
    sorted by time, duplicate times dropped (first kept), HR outside hr_range set missing."""
    parts = []
    for chunk in pd.read_csv(raw_dir / MALAGA_DIR / "test_measure.csv", usecols=BREATH_COLUMNS, chunksize=chunksize):
        parts.append(chunk[chunk["ID_test"].isin(dev_tests)])
    rows = pd.concat(parts, ignore_index=True)
    out = {}
    for t, g in rows.groupby("ID_test", sort=False):
        # Exactly Exp 009's call: many tests repeat a timestamp, sometimes with different values,
        # and which duplicate is kept follows its default (unstable) sort. A stable sort moves 2
        # development cutoffs away from the frozen Exp 009 ones.
        g = g.sort_values("time").drop_duplicates("time").reset_index(drop=True)
        g = g.astype({"time": float, "Speed": float, "HR": float})
        g.loc[~g["HR"].between(*hr_range), "HR"] = np.nan
        out[t] = g[["time", "Speed", "HR"]]
    return out


def causal_cutoff(g: pd.DataFrame, age: float, share: float, smooth: int) -> int | None:
    """Row index of the first breath whose trailing median of `smooth` HR values (that breath and
    the smooth-1 before it, all valid) reaches share x (208 - 0.7 x age). None if never reached.

    Unlike Exp 009's eligibility check this does not look at the end of the exercise phase, so
    it uses no breath after the one it returns. For every eligible test the two agree (asserted)."""
    med = g["HR"].rolling(smooth, min_periods=smooth).median()
    hit = np.flatnonzero((med >= share * float(tanaka(age))).to_numpy())
    return int(hit[0]) if len(hit) else None


def window_features(g: pd.DataFrame, age: float, share: float, smooth: int, running_kmh: float,
                    start_breaths: int, ramp_step: float) -> dict:
    """The four S features at one cutoff. Missing (NaN) where a feature is undefined."""
    i = causal_cutoff(g, age, share, smooth)
    if i is None:
        return {"cutoff_time": np.nan, **{f: np.nan for f in FEATURES}, "running_seconds": 0.0}
    before = g.iloc[:i]
    run = before[(before["Speed"] >= running_kmh) & before["HR"].notna()]
    hr_valid = before["HR"].dropna()
    return {
        "cutoff_time": float(g["time"].iloc[i]),
        "hr_start": float(hr_valid.iloc[:start_breaths].median()) if len(hr_valid) >= start_breaths else np.nan,
        "hr_slope": _slope(run["Speed"].to_numpy(), run["HR"].to_numpy()),
        # Median speed over the same breaths whose median HR crossed the threshold: aligned with
        # the HR smoothing, robust to a single odd breath, and never after the cutoff breath.
        "speed_at_cutoff": float(g["Speed"].iloc[i - smooth + 1 : i + 1].median()),
        "protocol_ramp": float(protocol_type(before["Speed"].to_numpy(), ramp_step) == "ramp"),
        "running_seconds": float(before["time"].diff().fillna(0.0)[before["Speed"] >= running_kmh].sum()),
    }


def _slope(x: np.ndarray, y: np.ndarray, min_points: int = 10) -> float:
    """Least-squares slope of y on x; NaN with fewer than 2 distinct x (0.1 resolution) or min_points."""
    if len(x) < min_points or len(np.unique(np.round(x, 1))) < 2:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def acsm_running_vo2(speed_kmh, grade: float = 0.0):
    """ACSM running equation (mL/kg/min): 0.2 x S + 0.9 x S x grade + 3.5, S in m/min."""
    s = np.asarray(speed_kmh, dtype=float) * 1000.0 / 60.0
    return 0.2 * s + 0.9 * s * grade + 3.5


def acsm_estimate(g: pd.DataFrame, age: float, share: float, smooth: int, min_speed_kmh: float,
                  grade: float, plausible: tuple) -> float:
    """Submaximal extrapolation: regress HR on ACSM oxygen cost over running breaths before the
    cutoff and solve at 208 - 0.7 x age. NaN if HR does not rise with cost, there are fewer than
    two speeds, or the estimate falls outside `plausible` (a label-free rule)."""
    i = causal_cutoff(g, age, share, smooth)
    if i is None:
        return np.nan
    before = g.iloc[:i]
    run = before[(before["Speed"] >= min_speed_kmh) & before["HR"].notna()]
    b = _slope(acsm_running_vo2(run["Speed"].to_numpy(), grade), run["HR"].to_numpy())
    if not np.isfinite(b) or b <= 0:
        return np.nan
    cost = acsm_running_vo2(run["Speed"].to_numpy(), grade)
    a = float(np.mean(run["HR"].to_numpy()) - b * np.mean(cost))
    est = (float(tanaka(age)) - a) / b
    return est if plausible[0] <= est <= plausible[1] else np.nan
