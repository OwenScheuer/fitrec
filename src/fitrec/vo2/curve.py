"""Exp 011: per-person HR-speed curves from short windows, and a population prior from FitRec.

The curve is HR = a + b x v_tau, where v_tau is speed through a first-order lag (Phase 1's
`ewm_irregular`). Every arm fits it by the same Gaussian update and differs only in the prior:
flat (OLS), FitRec, lab-centred or pooled. FitRec runs are read through Phase 1's training-split
loader; no FitRec quantity depends on Málaga data.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..hr.features import FeatureConfig, ewm_irregular, padded, segment_signals

log = logging.getLogger("fitrec.exp011")


# ---------------------------------------------------------------- the curve


@dataclass(frozen=True)
class Prior:
    mu: np.ndarray     # (2,) mean of (a, b)
    cov: np.ndarray    # (2, 2)


FLAT = None  # the flat prior: OLS


def design(v: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(v)), v])


def update(v: np.ndarray, hr: np.ndarray, sigma: float, prior: Prior | None) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and covariance of (a, b) given binned lagged speed v and HR.

    With prior None (flat) this is OLS with covariance sigma^2 (X'X)^-1; the caller checks that
    the fit is defined."""
    X = design(v)
    prec = X.T @ X / sigma**2
    rhs = X.T @ hr / sigma**2
    if prior is not None:
        inv = np.linalg.inv(prior.cov)
        prec, rhs = prec + inv, rhs + inv @ prior.mu
    cov = np.linalg.inv(prec)
    return cov @ rhs, cov


def v85(a, b, age, share: float, plausible: tuple):
    """Speed at which the curve reaches share x (208 - 0.7 x age); NaN if b <= 0 or implausible."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    hr = share * (208.0 - 0.7 * np.asarray(age, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (hr - a) / b
    ok = (b > 0) & (v >= plausible[0]) & (v <= plausible[1])
    return np.where(ok, v, np.nan)


# ---------------------------------------------------------------- Málaga windows


def lagged(time: np.ndarray, speed: np.ndarray, tau: float) -> np.ndarray:
    dt = np.r_[0.0, np.diff(time)]
    return ewm_irregular(speed[None, :].astype(float), dt[None, :], tau)[0]


def window_end(g: pd.DataFrame, cutoff_idx: int, budget, running_kmh: float) -> tuple[int, bool]:
    """Row index the budget window stops before, and whether the cutoff capped it.

    The window runs up to and including the first breath at which running time reaches the
    budget, so where it stops depends only on breaths inside it. It never reaches the cutoff
    breath."""
    if budget == "full":
        return cutoff_idx, False
    run = (g["Speed"] >= running_kmh).to_numpy()
    secs = np.cumsum(np.r_[0.0, np.diff(g["time"].to_numpy())] * run)
    hit = np.flatnonzero(secs[:cutoff_idx] >= float(budget))
    return (int(hit[0]) + 1, False) if len(hit) and hit[0] + 1 < cutoff_idx else (cutoff_idx, not len(hit))


def malaga_bins(g: pd.DataFrame, end: int, tau: float, running_kmh: float, bin_s: float, min_hr: int) -> pd.DataFrame:
    """15-second bins of running breaths before `end`: mean HR, mean lagged speed. Uses rows
    0..end-1 only; the lag filter runs forward from the first breath of the test."""
    w = g.iloc[:end]
    v = lagged(w["time"].to_numpy(), w["Speed"].to_numpy(), tau)
    run = (w["Speed"] >= running_kmh).to_numpy()
    if not run.any():
        return pd.DataFrame({"hr": [], "v": [], "n": []})
    t0 = w["time"].to_numpy()[run][0]
    keep = run & w["HR"].notna().to_numpy()
    d = pd.DataFrame({"bin": np.floor((w["time"].to_numpy()[keep] - t0) / bin_s), "hr": w["HR"].to_numpy()[keep],
                      "v": v[keep]})
    b = d.groupby("bin").agg(hr=("hr", "mean"), v=("v", "mean"), n=("hr", "size"))
    return b[b["n"] >= min_hr].reset_index(drop=True)


def flat_defined(bins: pd.DataFrame, min_bins: int, min_span: float) -> bool:
    return len(bins) >= min_bins and float(np.ptp(bins["v"])) >= min_span


def budget_s_features(g: pd.DataFrame, end: int, running_kmh: float, start_breaths: int, ramp_step: float) -> dict:
    """Exp 010's S features on a budget window; the speed is the median of the last 10 breaths."""
    from .data import protocol_type
    from .features import _slope

    w = g.iloc[:end]
    run = w[(w["Speed"] >= running_kmh) & w["HR"].notna()]
    hr_valid = w["HR"].dropna()
    return {
        "hr_start": float(hr_valid.iloc[:start_breaths].median()) if len(hr_valid) >= start_breaths else np.nan,
        "hr_slope": _slope(run["Speed"].to_numpy(), run["HR"].to_numpy()),
        "speed_at_cutoff": float(w["Speed"].iloc[-10:].median()) if len(w) else np.nan,
        "protocol_ramp": float(protocol_type(w["Speed"].to_numpy(), ramp_step) == "ramp"),
    }


# ---------------------------------------------------------------- FitRec prior


def candidate_runs(workouts: pd.DataFrame, seed: int, per_athlete: int) -> pd.DataFrame:
    """Each athlete's first `per_athlete` runs in seeded-hash order, with their rank."""
    w = workouts[["userId", "id"]].copy()
    w["key"] = [hashlib.sha256(f"{seed}:{u}:{i}".encode()).hexdigest() for u, i in zip(w["userId"], w["id"])]
    w["rank"] = w.sort_values("key").groupby("userId").cumcount()
    return w[w["rank"] < per_athlete].sort_values(["userId", "rank"]).reset_index(drop=True)


def fitrec_bins(table, cfg, taus: list, batch: int = 500) -> pd.DataFrame:
    """Qualifying 30-second bins of every run in `table`: run row, bin, mean HR, mean raw speed,
    and mean lagged speed for each tau."""
    fcfg = FeatureConfig()
    width = max(int(table.column("timestamp").combine_chunks().value_lengths().to_numpy().max()), 2)
    out = []
    for start in range(0, table.num_rows, batch):
        b = table.slice(start, batch)
        ts, hr = padded(b.column("timestamp"), width), padded(b.column("heart_rate"), width)
        lat, lon, alt = (padded(b.column(c), width) for c in ("latitude", "longitude", "altitude"))
        seg = segment_signals(ts, lat, lon, alt, fcfg)
        grade = ewm_irregular(seg["grade"], seg["dt"], cfg.prior_grade_tau_s)
        elapsed = ts - ts[:, :1]
        lo, hi = cfg.prior_speed_kmh
        with np.errstate(invalid="ignore"):
            ok = ((hr >= fcfg.hr_min_bpm) & (hr <= fcfg.hr_max_bpm) & (seg["speed"] >= lo) & (seg["speed"] <= hi)
                  & (np.abs(grade) <= cfg.prior_max_abs_grade) & (elapsed >= cfg.prior_skip_seconds))
        rows = np.broadcast_to(np.arange(start, start + len(ts))[:, None], ts.shape)
        d = {"row": rows[ok], "bin": np.floor(elapsed[ok] / cfg.prior_bin_seconds), "hr": hr[ok], "speed": seg["speed"][ok]}
        for tau in taus:
            d[f"v{tau}"] = ewm_irregular(seg["speed"], seg["dt"], tau)[ok]
        out.append(pd.DataFrame(d))
    d = pd.concat(out, ignore_index=True)
    agg = d.groupby(["row", "bin"]).agg(n=("hr", "size"), hr=("hr", "mean"), speed=("speed", "mean"),
                                        **{f"v{t}": (f"v{t}", "mean") for t in taus}).reset_index()
    return agg[agg["n"] >= cfg.prior_min_samples_per_bin].reset_index(drop=True)


def ols_by_run(bins: pd.DataFrame, vcol: str) -> pd.DataFrame:
    """Per-run OLS of HR on one lagged-speed column: a, b, residual variance and the estimation
    covariance s^2 (X'X)^-1, from grouped sums."""
    g = bins.assign(v=bins[vcol], vv=bins[vcol] ** 2, vy=bins[vcol] * bins["hr"], yy=bins["hr"] ** 2).groupby("row")
    s = g.agg(n=("hr", "size"), sv=("v", "sum"), sy=("hr", "sum"), svv=("vv", "sum"), svy=("vy", "sum"), syy=("yy", "sum"))
    sxx = s["svv"] - s["sv"] ** 2 / s["n"]
    b = (s["svy"] - s["sv"] * s["sy"] / s["n"]) / sxx
    a = (s["sy"] - b * s["sv"]) / s["n"]
    rss = s["syy"] - a * s["sy"] - b * s["svy"]
    s2 = rss / (s["n"] - 2)
    det = s["n"] * s["svv"] - s["sv"] ** 2
    return pd.DataFrame({"a": a, "b": b, "s2": s2, "n": s["n"], "c_aa": s2 * s["svv"] / det, "c_bb": s2 * s["n"] / det,
                         "c_ab": -s2 * s["sv"] / det})


def method_of_moments(fits: pd.DataFrame, weights: pd.Series) -> Prior:
    """Athlete-weighted mean and between-run covariance of (a, b), minus the mean estimation
    covariance, clipped to positive semi-definite."""
    w = (weights / weights.sum()).to_numpy()
    B = fits[["a", "b"]].to_numpy()
    mu = w @ B
    S = (B - mu).T @ ((B - mu) * w[:, None])
    E = np.array([[w @ fits["c_aa"], w @ fits["c_ab"]], [w @ fits["c_ab"], w @ fits["c_bb"]]])
    vals, vecs = np.linalg.eigh(S - E)
    return Prior(mu, vecs @ np.diag(np.clip(vals, 1e-6, None)) @ vecs.T)


def fitrec_prior(processed: Path, sequence_dir: Path, cfg) -> tuple[Prior, float, dict]:
    """The FitRec prior, the lag tau chosen on FitRec alone, and a report of the fit."""
    from ..hr.experiment import load_sequences, load_training_workouts

    workouts = load_training_workouts(processed)  # guards against any test-split athlete
    cand = candidate_runs(workouts, cfg.seed, cfg.prior_candidate_runs)
    table = load_sequences(sequence_dir, cand)
    log.info("FitRec: %d candidate runs from %d athletes", len(cand), cand["userId"].nunique())
    taus = list(cfg.tau_grid_s)
    bins = fitrec_bins(table, cfg, taus)
    q = bins.groupby("row").agg(n=("hr", "size"), sd=("speed", "std"))
    qualifying = q.index[(q["n"] >= cfg.prior_min_bins) & (q["sd"] >= cfg.prior_min_speed_sd_kmh)]
    runs = cand.loc[qualifying].assign(row=qualifying)
    runs = runs.sort_values(["userId", "rank"]).groupby("userId").head(cfg.prior_runs_per_athlete)
    bins = bins[bins["row"].isin(runs["row"])]
    weight = 1.0 / runs.set_index("row")["userId"].map(runs["userId"].value_counts())

    resid = {}
    for tau in taus:
        f = ols_by_run(bins, f"v{tau}")
        per_athlete = f["s2"].groupby(runs.set_index("row").loc[f.index, "userId"]).mean()
        resid[tau] = float(per_athlete.mean())
    tau = min(taus, key=lambda t: resid[t])
    fits = ols_by_run(bins, f"v{tau}")
    prior = method_of_moments(fits, weight.loc[fits.index])
    report = {"tau_s": tau, "residual_variance_by_tau": resid, "runs": len(runs), "athletes": int(runs["userId"].nunique()),
              "candidate_runs": len(cand), "bins": len(bins), "mu": prior.mu.tolist(), "cov": prior.cov.tolist(),
              "sigma_fitrec_30s": float(np.sqrt(resid[tau])),
              "per_run_sd": [float(fits["a"].std()), float(fits["b"].std())]}
    return prior, float(tau), report
