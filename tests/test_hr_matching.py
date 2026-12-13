import json

import numpy as np
import pandas as pd
import pytest

from fitrec.hr.baselines import prior_windows
from fitrec.hr.boosting import GROUPS, VARIANTS, SampleBlock, assemble, feature_names, workout_features
from fitrec.hr.exp004 import augmented_mask, capped_windows, load_config
from fitrec.hr.features import FEATURES
from fitrec.hr.history import TOKEN_FIELDS, WORKOUT_FIELDS, history_index, relation_features
from fitrec.hr.matching import (
    CellGrid, MatchParams, aggregate, cell_estimates, offset, prior_weights, smooth, usual_speed_range, workout_profiles,
)
from fitrec.hr.temporal import TemporalGrid, window_offsets

DAY = 86_400


def workouts(rows):
    """rows: (userId, start_day, span_s, lat)."""
    w = pd.DataFrame(rows, columns=["userId", "start_day", "span_s", "gps_lat_first"])
    w["gps_lon_first"] = 8.0
    w["start_ts"] = w["start_day"] * DAY
    w["end_ts"] = w["start_ts"] + w["span_s"]
    return w.sort_values(["userId", "end_ts"], ignore_index=True)


def samples_at(speeds, per=50):
    """Per-sample X for consecutive workouts, one constant speed each."""
    X = np.zeros((len(speeds) * per, len(FEATURES)), np.float32)
    X[:, FEATURES.index("speed_120s")] = np.repeat(speeds, per)
    row = np.repeat(np.arange(len(speeds)), per)
    elapsed = np.tile(np.linspace(0, 40, per), len(speeds)).astype(np.float32)
    return X, row, elapsed


GRID = CellGrid(speed_edges=(8.0, 10.0, 12.0))


# Grid and profiles --------------------------------------------------------------

def test_cell_index_uses_speed_grade_and_elapsed():
    grid = CellGrid((10.0,), (0.0,), (30.0,))
    X = np.zeros((3, len(FEATURES)), np.float32)
    X[:, FEATURES.index("speed_120s")] = [9, 11, 11]
    X[:, FEATURES.index("grade_60s")] = [-0.01, -0.01, 0.02]
    cells = grid.index(X, np.array([10.0, 40.0, 40.0]))
    assert grid.shape == (2, 2, 2) and cells.tolist() == [0, 5, 7]


def test_profiles_count_each_workout_once():
    X, row, elapsed = samples_at([9.0, 11.0], per=10)
    w = np.r_[np.ones(10), 5 * np.ones(10)].astype(np.float32)  # second workout five times longer
    resid = np.r_[np.full(10, 2.0), np.full(10, -4.0)]
    p, q = workout_profiles(GRID.index(X, elapsed), resid, w, row, 2, GRID.n_cells)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(q.sum(axis=1), [2.0, -4.0])
    assert p[0, 1] == 1.0 and p[1, 2] == 1.0


def test_profiles_ignore_samples_without_hr_weight():
    X, row, elapsed = samples_at([9.0], per=4)
    resid = np.array([1.0, np.nan, 1.0, 1.0])
    p, q = workout_profiles(GRID.index(X, elapsed), resid, np.array([1, 0, 1, 1], np.float32), row, 1, GRID.n_cells)
    assert np.isfinite(q).all() and q.sum() == pytest.approx(1.0)


# Estimates ----------------------------------------------------------------------

def history(n=6, lat=50.0):
    w = workouts([(1, d, 3600, lat) for d in range(n)])
    index, _ = history_index(w, 182.625, 8)
    return w, index, relation_features(w, index, 0.5)


def test_large_kappa_is_the_time_decayed_offset():
    w, index, rel = history()
    rng = np.random.default_rng(0)
    X, row, elapsed = samples_at(rng.uniform(7, 13, 6))
    resid = rng.normal(0, 5, len(row)) + row
    p, q = workout_profiles(GRID.index(X, elapsed), resid, np.ones(len(row), np.float32), row, 6, GRID.n_cells)
    params = MatchParams(decay_days=60.0, kappa=1e12)
    S, R = aggregate(p, q, index, prior_weights(rel, index >= 0, params))
    est, _ = cell_estimates(S, R, GRID, params, k=0.7)
    mean_resid = np.bincount(row, weights=resid) / np.bincount(row)
    age = (w.loc[5, "start_ts"] - w.loc[:4, "end_ts"].to_numpy()) / DAY
    ref = window_offsets(mean_resid[:5], age, 0.7, TemporalGrid(decay_days=(60.0,), slope_lambdas=()))[2]
    np.testing.assert_allclose(est[5], ref, rtol=1e-5)
    assert (est[0] == 0).all()  # no priors: the population prediction


def test_small_kappa_recovers_a_speed_dependent_personal_response():
    w, index, rel = history(n=9)
    X, row, elapsed = samples_at([9.0, 11.0] * 4 + [11.0])
    resid = np.where(X[:, FEATURES.index("speed_120s")] > 10, 8.0, -2.0)  # personal slope the ridge missed
    p, q = workout_profiles(GRID.index(X, elapsed), resid, np.ones(len(row), np.float32), row, 9, GRID.n_cells)
    params = MatchParams(decay_days=1e6, bandwidths=(0.0, 0.0, 0.0), kappa=0.01)
    S, R = aggregate(p, q, index, prior_weights(rel, index >= 0, params))
    est, _ = cell_estimates(S, R, GRID, params, k=0.01)
    assert est[8, 1] == pytest.approx(-2.0, abs=0.05) and est[8, 2] == pytest.approx(8.0, abs=0.05)


def test_estimate_ignores_the_target_and_later_workouts():
    w, index, rel = history(n=6)
    X, row, elapsed = samples_at([9.0, 10.5, 11.0, 9.5, 12.0, 10.0])
    resid = np.arange(len(row), dtype=float) % 7
    params = MatchParams()
    cells = GRID.index(X, elapsed)

    def est_for(r):
        p, q = workout_profiles(cells, r, np.ones(len(row), np.float32), row, 6, GRID.n_cells)
        S, R = aggregate(p, q, index, prior_weights(rel, index >= 0, params))
        return cell_estimates(S, R, GRID, params, k=1.0)[0][3]

    changed = resid.copy()
    changed[row >= 3] += 50.0  # the target (row 3) and later workouts
    np.testing.assert_array_equal(est_for(resid), est_for(changed))


def test_route_weight_favours_same_start_priors():
    w = workouts([(1, 0, 3600, 50.0), (1, 1, 3600, 50.3), (1, 2, 3600, 50.0)])  # row 1 starts ~33 km away
    index, _ = history_index(w, 182.625, 4)
    rel = relation_features(w, index, 0.5)
    omega = prior_weights(rel, index >= 0, MatchParams(decay_days=1e6, route_weight=10.0))
    assert omega[2, 0] == pytest.approx(1.0, rel=1e-4) and omega[2, 1] == pytest.approx(10.0, rel=1e-4) and omega[2, 2] == 0


def test_smoothing_with_zero_bandwidth_is_identity_and_kernel_peak_is_one():
    A = np.random.default_rng(1).random((3, GRID.n_cells))
    np.testing.assert_array_equal(smooth(A, GRID.shape, (0.0, 0.0, 0.0)), A)
    spike = np.zeros((1, GRID.n_cells))
    spike[0, 1] = 1.0
    out = smooth(spike, GRID.shape, (1.0, 0.0, 0.0))[0]
    assert out[1] == 1.0 and out[0] == pytest.approx(np.exp(-0.5)) and out[2] == out[0]


def test_usual_speed_range():
    # Cumulative 0, 0.02, 0.52, 0.98, 1: the 5th percentile falls in bin 2 and the 95th in bin 3.
    S = np.array([[0, 0.02, 0.5, 0.46, 0.02], [0, 0, 0, 0, 0]], dtype=float)
    assert usual_speed_range(S, (1, 2, 3, 4)).tolist() == [[2, 3], [-1, -1]]


# Tree features --------------------------------------------------------------------

def tokens_with(hr_band, share, mask, age_days=1.0):
    n, T = mask.shape
    tok = np.zeros((n, T, len(TOKEN_FIELDS)))
    for b in range(4):
        tok[..., TOKEN_FIELDS.index(f"hr_band{b}")] = hr_band[b]
        tok[..., TOKEN_FIELDS.index(f"share_band{b}")] = share[b]
    tok[..., TOKEN_FIELDS.index("hr_mean")] = 150.0
    tok[..., TOKEN_FIELDS.index("log_age_days")] = np.log1p(age_days)
    tok[~mask] = 0.0
    return tok


def test_workout_features_band_lookup_and_masking():
    mask = np.array([[True, True, False], [False, False, False]])
    tok = tokens_with([140, 150, 160, 170], [0.0, 0.5, 0.5, 0.0], mask)
    wf = workout_features(tok, mask, 60.0)
    assert wf["_band_hr"][0, 1] == pytest.approx(150) and wf["_band_hr"][0, 2] == pytest.approx(160)
    assert np.isnan(wf["_band_hr"][0, 0])  # no prior time in band 0
    assert np.isnan(wf["w_hr_mean"][1]) and wf["log_n_prior"][1] == 0
    garbage = tok.copy()
    garbage[0, 2] = 999.0  # masked position
    wf2 = workout_features(garbage, mask, 60.0)
    for key in wf:
        np.testing.assert_array_equal(np.nan_to_num(wf[key], nan=-1), np.nan_to_num(wf2[key], nan=-1))


def test_assemble_uses_no_target_hr_and_matches_names():
    mask = np.ones((1, 2), bool)
    wf = workout_features(tokens_with([140, 150, 160, 170], [0.25] * 4, mask), mask, 60.0)
    X, row, _ = samples_at([11.0], per=5)
    block = SampleBlock(np.arange(5), np.zeros(5, int))
    res = {"decayed_offset": np.array([1.0]), **{k: np.zeros(5) for k in ("A_estimate", "A_support", "B_estimate", "B_support")}}
    for variant, groups in VARIANTS.items():
        M = assemble(block, X, np.full(5, 150.0), wf, res, groups)
        assert M.shape == (5, len(feature_names(groups)))
    M = assemble(block, X, np.full(5, 150.0), wf, res, ("history_hr",))
    assert M[0, list(GROUPS["history_hr"]).index("band_hr_here")] == pytest.approx(160)  # 11 km/h is band 2
    assert not any("hr" in name for name in GROUPS["context"])
    assert set(WORKOUT_FIELDS) >= {f.removeprefix("w_") for f in GROUPS["context"] + GROUPS["history_hr"] if f.startswith("w_")}


# Runner helpers ---------------------------------------------------------------------

def test_augmented_mask_only_removes_and_keeps_newest_first():
    mask = np.tile(np.arange(10) < 7, (2000, 1))
    out = augmented_mask(mask, np.random.default_rng(0), 0.15, 0.3)
    assert not (out & ~mask).any()
    n = out.sum(axis=1)
    assert ((n == 0) | (n == 7) | out[:, 0]).all()  # truncation keeps a newest-first prefix
    assert np.all(np.diff(out.astype(int), axis=1) <= 0)
    assert 0.1 < (n == 0).mean() < 0.2


def test_capped_windows_keep_most_recent():
    w = workouts([(1, d, 3600, 50) for d in range(12)])
    win = prior_windows(w, w.iloc[[11]], 182.625)
    capped = capped_windows(win, np.array([3]))
    assert capped["lo"].iloc[0] == 8 and capped["hi"].iloc[0] == 11 and capped["n_prior"].iloc[0] == 3


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"use_test_set": True}}))
    with pytest.raises(ValueError):
        load_config(path)
    path.write_text(json.dumps({"experiment": {"history_bins": [[1, 1]]}, "boost": {"max_leaf_nodes": [15]}}))
    cfg = load_config(path)
    assert cfg.history_bins == ((1, 1),) and cfg.boost.max_leaf_nodes == (15,)
