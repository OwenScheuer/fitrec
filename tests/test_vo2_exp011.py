from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fitrec.vo2.curve import (Prior, budget_s_features, candidate_runs, flat_defined, lagged, malaga_bins,
                              method_of_moments, ols_by_run, update, v85, window_end)
from fitrec.vo2.data import Phase2Config
from fitrec.vo2.exp011 import PREREGISTERED, comparisons, coverage, load_config
from fitrec.vo2.features import causal_cutoff

P2 = Phase2Config()
CFG = load_config(Path("configs/exp011.json"))
AGE = 30.0


def breaths(n=400, dt=2.5, seed=0):
    """Synthetic ramp test: 60 breaths of 5 km/h warm-up, then a ramp; HR follows lagged speed."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    speed = np.r_[np.full(60, 5.0), np.linspace(7, 18, n - 60)]
    hr = 50 + 7.5 * lagged(t, speed, 45.0) + rng.normal(0, 1.5, n)
    return pd.DataFrame({"time": t, "Speed": speed, "HR": hr, "VO2": 1000.0})


def window(g, budget, tau=45.0):
    cut = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    end, capped = window_end(g, cut, budget, CFG.running_speed_kmh)
    bins = malaga_bins(g, end, tau, CFG.running_speed_kmh, CFG.bin_seconds, CFG.min_hr_per_bin)
    s = budget_s_features(g, end, 6.5, 10, P2.ramp_step_kmh)
    return cut, end, capped, bins, s


def test_config_matches_preregistration():
    assert CFG.primary_budget_s == 120 and CFG.primary_comparison == ("curve_fitrec", "curve_flat")
    assert CFG.budgets_s == (120, 180, 300, "full") and CFG.v85_plausible_kmh == (5.0, 25.0)
    assert CFG.prior_fitrec_split == "train" and "tests/test_vo2_exp011.py" in PREREGISTERED
    assert comparisons(CFG)[0] == ("curve_fitrec@120s", "curve_flat@120s")


def test_window_holds_the_budget_and_never_reaches_the_cutoff():
    g = breaths()
    cut, end, capped, bins, _ = window(g, 120)
    run = (g["Speed"] >= 6.5).to_numpy()
    secs = np.cumsum(np.r_[0.0, np.diff(g["time"])] * run)
    assert secs[end - 1] >= 120 > secs[end - 2] and end < cut and not capped
    assert len(bins) == 8  # 120 s of running in 15 s bins
    _, end_full, _, _, _ = window(g, "full")
    assert end_full == cut
    _, end_big, capped_big, _, _ = window(g, 10_000)
    assert end_big == cut and capped_big


def test_two_minute_features_are_strictly_causal():
    g = breaths()
    cut, end, _, bins, s = window(g, 120)
    rng = np.random.default_rng(3)
    changed = g.copy()
    after = changed.index >= end
    changed.loc[after, "HR"] = rng.uniform(40, 230, after.sum())
    changed.loc[after, "Speed"] = rng.uniform(0, 25, after.sum())
    changed.loc[after, "VO2"] = np.nan
    _, end2, _, bins2, s2 = window(changed, 120)
    assert end2 == end
    pd.testing.assert_frame_equal(bins, bins2)
    assert s == pytest.approx(s2, nan_ok=True)


def test_window_unchanged_when_the_test_stops_right_after_it():
    g = breaths()
    cut, end, _, bins, s = window(g, 180)
    rest = g.iloc[end:].copy()
    rest["HR"] = 220.0  # the cutoff would now fall at the first breath after the window
    _, end2, _, bins2, s2 = window(pd.concat([g.iloc[:end], rest]), 180)
    assert end2 == end
    pd.testing.assert_frame_equal(bins, bins2)


def test_lag_filter_is_causal_and_starts_at_the_first_breath():
    t = np.arange(100) * 2.0
    s = np.r_[np.full(50, 5.0), np.full(50, 10.0)]
    v = lagged(t, s, 30.0)
    assert v[0] == 0.0 and v[49] < 5.0 and v[50] < v[99] < 10.0
    np.testing.assert_allclose(lagged(t[:60], s[:60], 30.0), v[:60])


def test_flat_prior_update_is_ols_and_strong_prior_returns_the_prior():
    rng = np.random.default_rng(1)
    v = rng.uniform(7, 12, 30)
    hr = 60 + 8 * v + rng.normal(0, 2, 30)
    X = np.column_stack([np.ones(30), v])
    ols = np.linalg.lstsq(X, hr, rcond=None)[0]
    m, V = update(v, hr, 2.0, None)
    np.testing.assert_allclose(m, ols)
    np.testing.assert_allclose(V, 4.0 * np.linalg.inv(X.T @ X))
    vague = update(v, hr, 2.0, Prior(np.zeros(2), np.eye(2) * 1e12))[0]
    np.testing.assert_allclose(vague, ols, rtol=1e-6)
    tight = Prior(np.array([100.0, 5.0]), np.eye(2) * 1e-10)
    np.testing.assert_allclose(update(v, hr, 2.0, tight)[0], [100.0, 5.0], atol=1e-4)


def test_conjugate_update_matches_brute_force_posterior():
    rng = np.random.default_rng(2)
    v = rng.uniform(8, 9, 6)  # short, narrow window: the prior matters
    hr = 70 + 7 * v + rng.normal(0, 3, 6)
    prior = Prior(np.array([100.0, 4.0]), np.array([[400.0, -30.0], [-30.0, 4.0]]))
    m, V = update(v, hr, 3.0, prior)
    A, B = np.meshgrid(np.linspace(-200, 400, 601), np.linspace(-20, 40, 601), indexing="ij")
    resid = hr[None, None, :] - A[..., None] - B[..., None] * v[None, None, :]
    loglik = -0.5 * np.sum(resid**2, axis=-1) / 9.0
    d = np.stack([A - prior.mu[0], B - prior.mu[1]], -1)
    logprior = -0.5 * np.einsum("...i,ij,...j", d, np.linalg.inv(prior.cov), d)
    w = np.exp(loglik + logprior - (loglik + logprior).max())
    w /= w.sum()
    assert (w * A).sum() == pytest.approx(m[0], abs=0.5) and (w * B).sum() == pytest.approx(m[1], abs=0.05)


def test_v85_rules():
    out = v85([60.0, 60.0, 60.0, 150.0], [8.0, -1.0, 0.5, 8.0], AGE, 0.85, (5.0, 25.0))
    assert out[0] == pytest.approx((0.85 * 187 - 60) / 8)
    assert np.isnan(out[1]) and np.isnan(out[2])  # b <= 0; implausibly fast
    assert np.isnan(out[3])  # implausibly slow (< 5 km/h)


def test_flat_defined_needs_bins_and_speed_range():
    bins = pd.DataFrame({"v": [8.0, 8.05, 8.1], "hr": [120, 121, 122]})
    assert not flat_defined(bins, 3, 0.2) and flat_defined(bins.assign(v=[8, 8.2, 8.4]), 3, 0.2)
    assert not flat_defined(bins.iloc[:2].assign(v=[8, 9]), 3, 0.2)


def test_grouped_ols_and_method_of_moments():
    rng = np.random.default_rng(4)
    rows = []
    truth = []
    for r in range(400):
        a, b = rng.multivariate_normal([100, 5], [[100, -5], [-5, 1]])
        truth.append((a, b))
        v = rng.uniform(9, 13, 60)
        rows.append(pd.DataFrame({"row": r, "hr": a + b * v + rng.normal(0, 3, 60), "v60": v}))
    bins = pd.concat(rows)
    fits = ols_by_run(bins, "v60")
    one = bins[bins["row"] == 0]
    np.testing.assert_allclose(fits.loc[0, ["a", "b"]], np.linalg.lstsq(np.column_stack([np.ones(60), one["v60"]]), one["hr"], rcond=None)[0])
    prior = method_of_moments(fits, pd.Series(1.0, index=fits.index))
    assert prior.mu == pytest.approx([100, 5], abs=1.5)
    assert np.sqrt(prior.cov[1, 1]) == pytest.approx(1.0, abs=0.2)  # estimation noise removed


def test_candidate_runs_are_seeded_and_capped_per_athlete():
    w = pd.DataFrame({"userId": np.repeat([1, 2], 30), "id": np.arange(60)})
    a = candidate_runs(w, 11, 15)
    assert a.groupby("userId").size().tolist() == [15, 15]
    pd.testing.assert_frame_equal(a, candidate_runs(w.sample(frac=1, random_state=0), 11, 15))


def test_coverage_counts_participants_once():
    pr = pd.DataFrame({"ID": [1, 1, 1, 2], "target": "t", "model": "m", "label": [0.0, 0.0, 0.0, 5.0],
                       "lo80": -1.0, "hi80": 1.0, "lo95": -2.0, "hi95": 2.0})
    c = coverage(pr, CFG).iloc[0]
    assert c["coverage80"] == pytest.approx(0.5) and c["coverage95"] == pytest.approx(0.5)
