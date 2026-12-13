import json

import numpy as np
import pandas as pd
import pytest
import torch

from fitrec.hr.baselines import prior_windows
from fitrec.hr.conventional import PersonalLinearConfig, design, personal_coefficients, workout_moments
from fitrec.hr.exp003 import load_config, probe_inputs, wrong_athlete_donors
from fitrec.hr.features import FEATURES
from fitrec.hr.history import TOKEN_FIELDS, WORKOUT_FIELDS, history_index, relation_features, workout_summaries
from fitrec.hr.nets import (
    HistoryConditioned, SampleModel, Standardizer, TrainConfig, WorkoutData, predict_workouts, set_determinism,
    train_sample_model,
)
from fitrec.hr.temporal import TemporalGrid, target_offsets

DAY = 86_400


def workouts(rows):
    """rows: (userId, start_day, span_s, lat)."""
    w = pd.DataFrame(rows, columns=["userId", "start_day", "span_s", "gps_lat_first"])
    w["gps_lon_first"] = 8.0
    w["start_ts"] = w["start_day"] * DAY
    w["end_ts"] = w["start_ts"] + w["span_s"]
    return w.sort_values(["userId", "end_ts"], ignore_index=True)


# History -------------------------------------------------------------------------

def test_history_index_newest_first_and_only_finished_workouts():
    w = workouts([(1, 0, 3600, 50), (1, 1, 3600, 50), (1, 2.01, 3600, 50), (1, 2.02, 3600, 50), (2, 1, 3600, 50)])
    index, n_prior = history_index(w, 182.625, max_tokens=3)
    # Row 3 starts 14 minutes after row 2 started, while row 2 is still running.
    assert index[3].tolist() == [1, 0, -1] and n_prior[3] == 2
    assert index[2].tolist() == [1, 0, -1]
    assert index[4].tolist() == [-1, -1, -1]  # another athlete's workouts never appear
    assert index[0].tolist() == [-1, -1, -1]


def test_history_index_unchanged_by_later_workouts():
    base = [(1, d, 3600, 50) for d in (0, 3, 5, 9)]
    a, _ = history_index(workouts(base), 182.625, 4)
    b, _ = history_index(workouts(base + [(1, 20, 3600, 50), (1, 30, 3600, 50)]), 182.625, 4)
    np.testing.assert_array_equal(a, b[:4])


def test_relation_features_age_and_route():
    w = workouts([(1, 0, 3600, 50.0), (1, 10, 3600, 50.1)])  # second starts ~11 km away
    index, _ = history_index(w, 182.625, 2)
    rel = relation_features(w, index, route_radius_km=0.5)
    assert np.expm1(rel[1, 0, 0]) == pytest.approx(10 - 1 / 24, rel=1e-6)
    assert np.expm1(rel[1, 0, 1]) == pytest.approx(11.1, rel=0.02) and rel[1, 0, 2] == 0
    assert (rel[0] == 0).all() and (rel[1, 1] == 0).all()


def test_workout_summaries_bands_and_drift():
    n = 600
    elapsed = np.arange(n) / 10.0  # 0-60 min
    speed = np.where(elapsed < 30, 9.0, 11.0)
    X = np.zeros((n, len(FEATURES)), np.float32)
    X[:, FEATURES.index("speed_120s")] = speed
    X[:, FEATURES.index("elapsed_min")] = elapsed
    hr = np.where(elapsed < 30, 140.0, 160.0).astype(np.float32)
    s = workout_summaries(hr, X, np.ones(n, np.float32), np.zeros(n, int), elapsed.astype(np.float32), 1).iloc[0]
    assert list(s.index) == list(WORKOUT_FIELDS)
    assert s["hr_band1"] == pytest.approx(140) and s["hr_band2"] == pytest.approx(160)
    assert s["hr_band0"] == pytest.approx(s["hr_mean"])  # unused band carries no signal
    assert s["share_band0"] == 0 and s["hr_early"] == pytest.approx(140) and s["hr_late"] == pytest.approx(160)


# Networks ---------------------------------------------------------------------------

def tiny_data(n_workouts=6, per=40, tokens=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_workouts * per, len(FEATURES))).astype(np.float32)
    hr = (140 + 10 * rng.normal(size=n_workouts * per)).astype(np.float32)
    w = np.ones(n_workouts * per, np.float32)
    start = np.arange(n_workouts) * per
    tok = rng.normal(size=(n_workouts, tokens, len(TOKEN_FIELDS))).astype(np.float32)
    mask = np.ones((n_workouts, tokens), bool)
    mask[0] = False
    return WorkoutData(torch.from_numpy(X), torch.from_numpy(hr), torch.from_numpy(w), start, np.full(n_workouts, per),
                       torch.from_numpy(tok), torch.from_numpy(mask))


def model_c(use_history=True):
    torch.manual_seed(0)
    return HistoryConditioned(len(FEATURES), len(TOKEN_FIELDS), TrainConfig(), 150.0, 15.0, use_history)


def test_no_athlete_id_parameters():
    m = model_c()
    assert not any(isinstance(layer, torch.nn.Embedding) for layer in m.modules())


def test_masked_tokens_and_token_order_do_not_matter():
    m, data = model_c(), tiny_data()
    rows = np.arange(1, 6)
    base, _ = predict_workouts(m, data, rows)
    tok = data.tokens[rows].clone()
    mask = data.mask[rows].clone()
    mask[:, -1] = False
    tok_changed = tok.clone()
    tok_changed[:, -1] += 100  # only in masked positions
    a, _ = predict_workouts(m, data, rows, tok, mask)
    b, _ = predict_workouts(m, data, rows, tok_changed, mask)
    np.testing.assert_allclose(a, b, rtol=1e-6)
    perm = torch.tensor([2, 0, 1, 3])
    c, _ = predict_workouts(m, data, rows, data.tokens[rows][:, perm], data.mask[rows][:, perm])
    np.testing.assert_allclose(base, c, rtol=1e-5, atol=1e-4)


def test_ablation_ignores_history_and_null_history_matches_it():
    data = tiny_data()
    m = model_c(use_history=False)
    rows = np.arange(6)
    a, _ = predict_workouts(m, data, rows)
    b, _ = predict_workouts(m, data, rows, data.tokens[rows] * 0 + 5, data.mask[rows])
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_target_hr_is_not_an_input():
    m, data = model_c(), tiny_data()
    rows = np.arange(6)
    before, _ = predict_workouts(m, data, rows)
    data.hr[:] = 999.0
    after, _ = predict_workouts(m, data, rows)
    np.testing.assert_array_equal(before, after)


def test_sample_training_is_deterministic():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(5000, len(FEATURES))).astype(np.float32)
    hr = (150 + 5 * X[:, 2] + rng.normal(size=5000)).astype(np.float32)
    w = np.ones(5000, np.float32)
    cfg = TrainConfig(samples_per_epoch=4096, batch_samples=512, max_epochs=3, patience=5, threads=1)
    states = []
    for _ in range(2):
        set_determinism(7, 1)
        model = SampleModel(len(FEATURES), 16, 0.1, 150.0, 5.0)
        model, curve = train_sample_model(model, X, hr, w, np.arange(4000), lambda m: float(np.random.default_rng(0).random()), cfg, 7)
        states.append({k: v.clone() for k, v in model.state_dict().items()})
    for k in states[0]:
        assert torch.equal(states[0][k], states[1][k])


def test_standardizer_uses_only_given_rows():
    train = np.array([[0.0], [2.0]])
    s = Standardizer.fit(train)
    assert s.mean[0] == 1.0 and s.std[0] == 1.0
    assert s(np.array([[100.0]]))[0, 0] == 99.0


# Model D -----------------------------------------------------------------------------

def test_personal_linear_reduces_to_time_decayed_offset():
    h = workouts([(1, d, 3600, 50) for d in range(8)])
    targets = h.iloc[[7]]
    win = prior_windows(h, targets, 182.625)
    rng = np.random.default_rng(3)
    per = 30
    X = np.zeros((8 * per, len(FEATURES)), np.float32)
    X[:, FEATURES.index("speed_120s")] = rng.uniform(8, 12, 8 * per)
    resid = rng.normal(0, 5, 8 * per) + np.repeat(np.arange(8), per)
    row = np.repeat(np.arange(8), per)
    M, m = workout_moments(design(X), resid, np.ones(8 * per), row, 8)
    cfg = PersonalLinearConfig(decay_days=60.0)
    theta = personal_coefficients(M, m, h, win, targets, 0.7, cfg, route_weight=1.0, lam=np.inf)
    mean_resid = np.bincount(row, weights=resid) / per
    off = target_offsets(mean_resid, h["end_ts"].to_numpy(), win, targets["start_ts"].to_numpy(), 0.7,
                         TemporalGrid(decay_days=(60.0,), slope_lambdas=()))
    assert theta[0, 0] == pytest.approx(off["decay_60d"].iloc[0], rel=1e-6)
    assert np.abs(theta[0, 1:]).max() < 1e-8


def test_personal_linear_recovers_a_personal_speed_slope():
    h = workouts([(1, d, 3600, 50) for d in range(21)])
    targets = h.iloc[[20]]
    win = prior_windows(h, targets, 182.625)
    rng = np.random.default_rng(4)
    per = 50
    X = np.zeros((21 * per, len(FEATURES)), np.float32)
    X[:, FEATURES.index("speed_120s")] = rng.uniform(8, 12, 21 * per)
    X[:, FEATURES.index("elapsed_min")] = np.tile(np.linspace(0, 60, per), 21)  # a constant would alias the intercept
    u = design(X)
    resid = 3.0 + 4.0 * u[:, 1]  # +4 bpm per 2 km/h above 10 km/h
    M, m = workout_moments(u, resid, np.ones(len(X)), np.repeat(np.arange(21), per), 21)
    theta = personal_coefficients(M, m, h, win, targets, 0.1, PersonalLinearConfig(decay_days=1e6), 1.0, 0.01)
    assert theta[0, 0] == pytest.approx(3.0, abs=0.05) and theta[0, 1] == pytest.approx(4.0, abs=0.05)


# Controls and config -------------------------------------------------------------------

def test_wrong_athlete_donors_never_self():
    users = np.repeat(np.arange(5), 20)
    donor = wrong_athlete_donors(users, np.random.default_rng(0))
    assert (users[donor] != users).all()


def test_probe_inputs_are_internally_consistent():
    x = probe_inputs(30.0, 10.0, 0.02)[0]
    assert x[FEATURES.index("speed_120s_sq")] == 100.0 and x[FEATURES.index("grade_60s_x_speed_120s")] == pytest.approx(0.2)


def test_config_rejects_unknown_settings(tmp_path):
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"experiment": {"use_test_set": True}}))
    with pytest.raises(ValueError):
        load_config(path)
    path.write_text(json.dumps({"train": {"hidden": 8}, "personal": {"route_weights": [1.0]}}))
    cfg = load_config(path)
    assert cfg.train.hidden == 8 and cfg.personal.route_weights == (1.0,)
