"""Stage-level versions of Exp 010's submaximal features, for TCD and for simulating TCD's
format on Málaga development tests.

TCD reports one row per 3-minute stage: speed, and HR averaged over the stage's final minute,
plus resting HR. The same `stage_features` function serves TCD's stage table and Málaga
pseudo-stages, so the two are built by one definition.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import exercise_end, tanaka


def malaga_pseudo_stages(g: pd.DataFrame, running_kmh: float, width_kmh: float, final_share: float) -> pd.DataFrame:
    """TCD-like stages from one Málaga test's breaths: from the first running speed s0, stage k
    holds the running breaths of the exercise phase with s0 + k x width <= speed < s0 + (k + 1)
    x width. Stage speed and HR are means over the final `final_share` of the stage's duration
    (TCD: the final minute of 3). Only the stage table is returned; gas columns are never read."""
    ex = g[(g["time"] <= exercise_end(g)) & (g["Speed"] >= running_kmh)]
    if ex.empty:
        return pd.DataFrame({"speed": [], "HR": []})
    s0 = float(ex["Speed"].iloc[0])
    k = np.floor((ex["Speed"].to_numpy() - s0) / width_kmh + 1e-9).astype(int)
    rows = []
    for stage in np.unique(k):
        b = ex[k == stage]
        t0, t1 = float(b["time"].iloc[0]), float(b["time"].iloc[-1])
        tail = b[b["time"] >= t1 - final_share * (t1 - t0)]
        rows.append({"stage": int(stage), "speed": float(tail["Speed"].mean()), "HR": float(tail["HR"].mean())})
    return pd.DataFrame(rows)


def stage_features(stages: pd.DataFrame, age: float, share: float, min_input: int) -> dict:
    """Stage-level counterparts of hr_slope and speed_at_cutoff.

    Input stages are those before the first stage whose HR reaches share x (208 - 0.7 x age)
    (Exp 009's TCD rule). hr_slope_stage: least-squares slope of stage HR on stage speed over
    the input stages (needs `min_input`). speed_at_cutoff_stage: speed interpolated linearly
    between the last input stage and the crossing stage at the threshold HR. Missing (NaN)
    where undefined."""
    thr = share * float(tanaka(age))
    st = stages.dropna(subset=["speed", "HR"]).reset_index(drop=True)
    above = np.flatnonzero(st["HR"].to_numpy() >= thr)
    cross = int(above[0]) if len(above) else None
    inp = st.iloc[: cross if cross is not None else len(st)]
    out = {"n_input_stages": len(inp), "crossed": cross is not None, "hr_slope_stage": np.nan, "speed_at_cutoff_stage": np.nan}
    if len(inp) >= min_input and inp["speed"].nunique() >= 2:
        out["hr_slope_stage"] = float(np.polyfit(inp["speed"], inp["HR"], 1)[0])
    if cross is not None and cross >= 1:
        lo, hi = st.iloc[cross - 1], st.iloc[cross]
        if hi["HR"] > lo["HR"]:
            out["speed_at_cutoff_stage"] = float(lo["speed"] + (thr - lo["HR"]) * (hi["speed"] - lo["speed"]) / (hi["HR"] - lo["HR"]))
    return out
