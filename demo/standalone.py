"""The Exp 008 fold-0 heart-rate model from the frozen bundle alone: no dataset, no torch, no fitrec.

This is the reference the browser demo is ported from, one function per pipeline step,
each a single-workout version of the repository function named in its docstring. Given
a person's runs (the ones the quality rules keep) it predicts heart rate for every run
with at least one earlier run in the window, exactly as `demo/own_runs.py` does:

    population   = fit4 ridge on the run's own inputs
    personalised = fit3 ridge + mean of the three MLPs' residuals, from the run's inputs
                   and the person's earlier runs (history summaries and A/B matching)

A run is a dict of equal-length lists: ts (epoch seconds), hr, lat, lon, alt (None
allowed except in ts), already thinned to the dataset's 500-point cap (`thin`).
tests/test_hr_standalone.py checks it against own_runs.py on Owen's Garmin runs.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CAP = 500


def load_bundle(path: Path) -> dict:
    b = json.loads(Path(path).read_text())
    s = b["settings"]
    s["speed_bands_kmh"] = [np.inf if v is None else v for v in s["speed_bands_kmh"]]
    return b


def thin(n: int, cap: int = CAP) -> np.ndarray:
    """Positions kept when a run has more than `cap` points: evenly spaced (own_runs.garmin_records)."""
    idx = np.arange(n)
    if n > cap:
        idx = idx[np.unique(np.round(np.linspace(0, n - 1, cap)).astype(int))]
    return idx


def _arr(v) -> np.ndarray:
    return np.array([np.nan if x is None else float(x) for x in v], dtype=np.float64)


def haversine_km(lat1, lon1, lat2, lon2, radius: float) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * radius * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


# 1. Per-sample inputs (features.build_inputs, hr_scoring_weights) ----------------------

def ewm(x: np.ndarray, dt: np.ndarray, tau: float) -> np.ndarray:
    out, state = np.empty(len(x)), 0.0
    for i in range(len(x)):
        if not np.isnan(x[i]):
            state = state + (1 - math.exp(-dt[i] / tau)) * (x[i] - state)
        out[i] = state
    return out


def run_samples(run: dict, b: dict) -> dict:
    f, R = b["settings"]["feature"], b["settings"]["earth_radius_km"]
    ts, hr = _arr(run["ts"]), _arr(run["hr"])
    lat, lon, alt = _arr(run["lat"]), _arr(run["lon"]), _arr(run["alt"])
    dt = np.diff(ts)
    km = haversine_km(lat[:-1], lon[:-1], lat[1:], lon[1:], R)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = np.where(dt > 0, km / dt * 3600, np.nan)
        jump = speed > f["jump_speed_kmh"]
        speed = np.where(jump, np.nan, speed)
        m = km * 1000
        grade = np.where(~jump & (m >= f["min_grade_distance_m"]), np.diff(alt) / m, np.nan)
    grade = np.clip(grade, -f["max_abs_grade"], f["max_abs_grade"])
    dt_full = np.r_[0.0, np.where(dt > 0, dt, 0.0)]
    speed, grade = np.r_[np.nan, speed], np.r_[np.nan, grade]
    elapsed = (ts - ts[0]) / 60
    v30, v120, v600 = (ewm(speed, dt_full, t) for t in f["speed_taus_s"])
    g60, g300 = (ewm(grade, dt_full, t) for t in f["grade_taus_s"])
    X = np.stack([elapsed, elapsed**2, v30, v120, v600, v120**2, g60, g300, g60 * v120, v600 * elapsed], axis=-1)
    gaps = np.clip(dt, 0, None)
    w = (np.r_[0.0, gaps] + np.r_[gaps, 0.0]) / 2
    w = np.where((hr >= f["hr_min_bpm"]) & (hr <= f["hr_max_bpm"]), w, 0.0)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & ~((lat == 0) & (lon == 0))
    first = int(np.argmax(ok)) if ok.any() else None
    return {"X": X.astype(np.float32), "hr": hr.astype(np.float32), "w": w.astype(np.float32),
            "elapsed": elapsed.astype(np.float32), "start": ts[0], "end": ts[0] + (ts[-1] - ts[0]),
            "lat0": lat[first] if first is not None else np.nan, "lon0": lon[first] if first is not None else np.nan}


def ridge(r: dict, X: np.ndarray) -> np.ndarray:
    z = np.nan_to_num((X.astype(np.float64) - np.array(r["mean"])) / np.array(r["scale"]))
    return np.hstack([np.ones((len(z), 1)), z]) @ np.array(r["coef"])


# 2. History tokens (history.workout_summaries, history_index, relation_features) -------

def summary(s: dict, bands: list) -> np.ndarray:
    """One run's 14 summary fields, in history.WORKOUT_FIELDS order."""
    w, hr = s["w"].astype(np.float64), s["hr"].astype(np.float64)
    el = s["elapsed"].astype(np.float64)
    speed, grade = s["X"][:, 3].astype(np.float64), s["X"][:, 6].astype(np.float64)

    def wmean(v, wt):
        den = wt.sum()
        return (wt * v).sum() / den if den > 0 else np.nan, den

    hr_mean, total = wmean(hr, w)
    early = wmean(hr, w * ((el >= 5) & (el < 15)))[0]
    late = wmean(hr, w * (el >= el.max() - 15))[0]
    band = np.searchsorted(bands, speed, side="right") - 1
    hr_b, share_b = [], []
    for k in range(len(bands) - 1):
        mb, tb = wmean(hr, w * (band == k))
        hr_b.append(mb if tb > 0 else hr_mean)
        share_b.append(tb / total if total > 0 else np.nan)
    early = hr_mean if np.isnan(early) else early
    late = hr_mean if np.isnan(late) else late
    return np.array([hr_mean, early, late, *hr_b, wmean(speed, w)[0], wmean(grade, w)[0], el.max(), *share_b])


def priors(runs: list[dict], i: int, b: dict) -> tuple[np.ndarray, np.ndarray]:
    """Earlier runs of run i (indices, newest first, at most max_tokens) and their relation features."""
    s = b["settings"]
    ends = np.array([r["end"] for r in runs])
    start = runs[i]["start"]
    hi = int(np.searchsorted(ends, start, side="right"))
    lo = int(np.searchsorted(ends, start - s["window_days"] * 86_400, side="right"))
    idx = np.arange(hi - 1, max(lo, hi - s["max_tokens"]) - 1, -1)
    age = np.clip((start - ends[idx]) / 86_400, 0, None)
    lat = np.array([runs[j]["lat0"] for j in idx])
    lon = np.array([runs[j]["lon0"] for j in idx])
    d = haversine_km(runs[i]["lat0"], runs[i]["lon0"], lat, lon, s["earth_radius_km"])
    d = np.where(np.isfinite(d), d, 50.0)
    rel = np.stack([np.log1p(age), np.log1p(np.minimum(d, 50.0)), (d <= s["route_radius_km"]).astype(float)], axis=-1)
    return idx, rel.reshape(len(idx), 3), hi - lo


# 3. History features for the MLP (boosting.workout_features) ----------------------------

def history_features(tok: np.ndarray, rel: np.ndarray, decay: float, n_bands: int) -> dict:
    """tok: (T, 14) summaries of the priors, rel: (T, 3). Same keys as boosting.workout_features."""
    F = {"hr_mean": 0, "hr_early": 1, "hr_late": 2, "speed_mean": 3 + n_bands, "grade_mean": 4 + n_bands,
         "duration_min": 5 + n_bands}
    hr_band = [3 + k for k in range(n_bands)]
    share = [6 + n_bands + k for k in range(n_bands)]
    T = len(tok)
    omega = np.exp(-np.expm1(rel[:, 0]) / decay) if T else np.zeros(0)
    same = rel[:, 2] > 0.5 if T else np.zeros(0, bool)
    total = omega.sum()

    def wmean(v, wt=omega, den=None):
        den = wt.sum() if den is None else den
        return (wt * v).sum() / den if den > 0 else np.nan

    out = {}
    for name in ("speed_mean", "grade_mean", "duration_min"):
        out[f"w_{name}"] = wmean(tok[:, F[name]]) if T else np.nan
    for k in range(n_bands):
        out[f"w_share_band{k}"] = wmean(tok[:, share[k]]) if T else np.nan
    for name in ("hr_mean", "hr_early", "hr_late"):
        out[f"w_{name}"] = wmean(tok[:, F[name]]) if T else np.nan
    for k in range(n_bands):
        out[f"w_hr_band{k}"] = wmean(tok[:, hr_band[k]]) if T else np.nan
    out["newest_speed_mean"] = tok[0, F["speed_mean"]] if T else np.nan
    out["newest_hr_mean"] = tok[0, F["hr_mean"]] if T else np.nan
    out["log_n_prior"] = math.log1p(T)
    out["log_age_newest"] = rel[0, 0] if T else np.nan
    out["share_same_start"] = same.sum() / T if T else np.nan
    ws = omega * same
    out["same_start_hr_mean"] = wmean(tok[:, F["hr_mean"]], ws) if T else np.nan
    sh = np.nan_to_num(tok[:, share]) if T else np.zeros((0, n_bands))
    bh = np.nan_to_num(tok[:, hr_band]) if T else np.zeros((0, n_bands))
    time_b = (omega[:, None] * sh).sum(axis=0)
    out["_band_share"] = time_b / total if total > 0 else np.full(n_bands, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["_band_hr"] = np.where(time_b > 0, (omega[:, None] * sh * bh).sum(axis=0) / np.where(time_b > 0, time_b, 1), np.nan)
    return out


# 4. Matching models A and B (matching.py) ------------------------------------------------

def cells(g: dict, X: np.ndarray, elapsed: np.ndarray) -> np.ndarray:
    n_g, n_e = len(g["grade_edges"]) + 1, len(g["elapsed_edges"]) + 1
    s = np.searchsorted(g["speed_edges"], X[:, 3], side="right")
    gr = np.searchsorted(g["grade_edges"], X[:, 6], side="right")
    e = np.searchsorted(g["elapsed_edges"], elapsed, side="right")
    return (s * n_g + gr) * n_e + e


def profile(cell: np.ndarray, resid: np.ndarray, w: np.ndarray, n_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """One run's (p, q): time share per cell and share times mean residual (matching.workout_profiles)."""
    w = w.astype(np.float64)
    ok = w > 0
    time = np.bincount(cell[ok], weights=w[ok], minlength=n_cells)
    rsum = np.bincount(cell[ok], weights=(w * resid)[ok], minlength=n_cells)
    total = time.sum() if time.sum() > 0 else 1.0
    return (time / total).astype(np.float32), (rsum / total).astype(np.float32)


def kernel(n: int, h: float) -> np.ndarray:
    if h <= 0:
        return np.eye(n)
    d = np.arange(n)[:, None] - np.arange(n)[None, :]
    return np.exp(-0.5 * (d / h) ** 2)


def smooth(A: np.ndarray, shape: tuple, bw: list) -> np.ndarray:
    out = A.reshape(shape)
    for axis, (n, h) in enumerate(zip(shape, bw)):
        if h > 0 and n > 1:
            out = np.moveaxis(np.tensordot(out, kernel(n, h), axes=([axis], [0])), -1, axis)
    return out.reshape(-1)


def matching(g: dict, m: dict, P: list, Q: list, rel: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(estimate per cell, support per cell, decayed offset) for one target."""
    shape = (len(g["speed_edges"]) + 1, len(g["grade_edges"]) + 1, len(g["elapsed_edges"]) + 1)
    S, Rr = np.zeros(int(np.prod(shape))), np.zeros(int(np.prod(shape)))
    for t in range(len(P)):
        om = math.exp(-np.expm1(rel[t, 0]) / m["decay_days"]) * (m["route_weight"] if rel[t, 2] > 0.5 else 1.0)
        S += om * P[t]
        Rr += om * Q[t]
    o = Rr.sum() / (S.sum() + k)
    Ss, Rs = smooth(S, shape, m["bandwidths"]), smooth(Rr, shape, m["bandwidths"])
    return o + (Rs - o * Ss) / (Ss + m["kappa"]), Ss, o


# 5. MLP (nets.SampleModel, exact GELU) ----------------------------------------------------

def gelu(x: np.ndarray) -> np.ndarray:
    from math import erf
    return 0.5 * x * (1 + np.vectorize(erf)(x / math.sqrt(2)))


def mlp(net: dict, Z: np.ndarray) -> np.ndarray:
    h = Z.astype(np.float32)
    for i, layer in enumerate(net["layers"]):
        W = np.array(layer["W"], dtype=np.float32).reshape(layer["shape"])
        h = h @ W.T + np.array(layer["b"], dtype=np.float32)
        if i < len(net["layers"]) - 1:
            h = gelu(h.astype(np.float64)).astype(np.float32)
    return h[:, 0].astype(np.float64) * net["hr_std"] + net["hr_mean"]


# 6. Everything together --------------------------------------------------------------------

def predict(runs_in: list[dict], b: dict) -> list[dict]:
    """Predictions for every run with at least one earlier run in the window, oldest first."""
    s = b["settings"]
    bands = s["speed_bands_kmh"]
    n_bands = len(bands) - 1
    runs = sorted((run_samples(r, b) | {"id": r.get("id")} for r in runs_in), key=lambda r: (r["end"], r["id"] or 0))
    ga, gb = s["grid_a"], s["grid_b"]
    na = (len(ga["speed_edges"]) + 1) * (len(ga["grade_edges"]) + 1) * (len(ga["elapsed_edges"]) + 1)
    nb = (len(gb["speed_edges"]) + 1) * (len(gb["grade_edges"]) + 1) * (len(gb["elapsed_edges"]) + 1)
    for r in runs:
        r["fit3"], r["fit4"] = ridge(b["fit3"], r["X"]), ridge(b["fit4"], r["X"])
        r["tok"] = summary(r, bands)
        resid = r["hr"].astype(np.float64) - r["fit3"]
        r["ca"], r["cb"] = cells(ga, r["X"], r["elapsed"]), cells(gb, r["X"], r["elapsed"])
        r["pa"], r["qa"] = profile(r["ca"], resid, r["w"], na)
        r["pb"], r["qb"] = profile(r["cb"], resid, r["w"], nb)
    mean, std = np.array(b["prep"]["mean"]), np.array(b["prep"]["std"])
    missing = np.array(b["prep"]["missing"], dtype=int)
    out = []
    for i, r in enumerate(runs):
        idx, rel, n_window = priors(runs, i, b)
        if n_window < 1:
            continue
        tok = np.array([runs[j]["tok"] for j in idx]).reshape(len(idx), -1)
        wf = history_features(tok, rel, s["token_decay_days"], n_bands)
        ea, sa, off = matching(ga, s["match_a"], [runs[j]["pa"] for j in idx], [runs[j]["qa"] for j in idx], rel, b["k"])
        eb, sb, _ = matching(gb, s["match_b"], [runs[j]["pb"] for j in idx], [runs[j]["qb"] for j in idx], rel, b["k"])
        X = r["X"]
        n = len(X)
        speed = X[:, 3]
        band = np.clip(np.searchsorted(bands, speed, side="right") - 1, 0, n_bands - 1)
        per_run = lambda v: np.full(n, v)
        cols = [X[:, c] for c in range(X.shape[1])] + [r["fit3"]]
        cols += [per_run(wf[f"w_{f}"]) for f in ("speed_mean", "grade_mean", "duration_min")]
        cols += [per_run(wf[f"w_share_band{k}"]) for k in range(n_bands)]
        cols += [per_run(wf["newest_speed_mean"]), per_run(wf["log_n_prior"]), per_run(wf["log_age_newest"]),
                 per_run(wf["share_same_start"]), wf["_band_share"][band], speed - wf["w_speed_mean"]]
        cols += [per_run(wf[f"w_{f}"]) for f in ("hr_mean", "hr_early", "hr_late")]
        cols += [per_run(wf[f"w_hr_band{k}"]) for k in range(n_bands)]
        cols += [per_run(wf["newest_hr_mean"]), per_run(wf["same_start_hr_mean"]), wf["_band_hr"][band]]
        cols += [per_run(off), ea[r["ca"]], sa[r["ca"]], eb[r["cb"]], sb[r["cb"]]]
        F = np.column_stack(cols).astype(np.float32)
        Z = np.hstack([np.nan_to_num((F - mean) / std), ~np.isfinite(F[:, missing])]).astype(np.float32)
        resid = np.mean([mlp(net, Z) for net in b["nets"]], axis=0)
        out.append({"id": r["id"], "prior_runs": int(n_window), "t": r["elapsed"], "w": r["w"], "hr": r["hr"],
                    "population": r["fit4"], "personalised": r["fit3"] + resid})
    return out
