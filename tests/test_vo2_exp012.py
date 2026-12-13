from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fitrec.hr.features import FEATURES
from fitrec.hr.nets import predict_samples
from fitrec.vo2.data import Phase2Config
from fitrec.vo2.exp012 import PREREGISTERED, crossfit_assignment, load_config, window_arrays
from fitrec.vo2.features import causal_cutoff
from fitrec.vo2.transfer import malaga_inputs, random_model, residual_features, train_inhouse

P2 = Phase2Config()
CFG = load_config(Path("configs/exp012.json"))
AGE = 30.0


def breaths(n=400, dt=2.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    speed = np.r_[np.full(60, 5.0), np.linspace(7, 18, n - 60)]
    hr = 60 + 7 * speed + rng.normal(0, 1.5, n)
    return pd.DataFrame({"time": t, "Speed": speed, "HR": hr})


def test_config_matches_preregistration():
    assert CFG.primary_comparison == ("ridge_DS_fitrec", "ridge_DS_inhouse")
    assert CFG.success_also_requires == ("ridge_DS_fitrec", "ridge_DS")
    assert CFG.references == ("fitrec", "inhouse", "random") and CFG.net_hidden == 64
    assert "tests/test_vo2_exp012.py" in PREREGISTERED and "src/fitrec/hr/nets.py" in PREREGISTERED


def test_malaga_inputs_follow_phase1_feature_order_and_are_causal():
    t = np.arange(600) * 2.0
    s = np.full(600, 12.0)
    X = malaga_inputs(t, s)
    assert X.shape == (600, len(FEATURES))
    col = {f: X[:, i] for i, f in enumerate(FEATURES)}
    assert col["elapsed_min"][-1] == pytest.approx(t[-1] / 60)
    assert col["speed_30s"][-1] == pytest.approx(12.0, abs=1e-6) and col["speed_600s"][-1] < 12.0
    assert not col["grade_60s"].any() and not col["grade_60s_x_speed_120s"].any()
    np.testing.assert_allclose(malaga_inputs(t[:100], s[:100]), X[:100])


def test_window_uses_only_running_breaths_before_the_cutoff():
    g = breaths()
    cut = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    w = window_arrays(g, AGE, 0.85, P2.hr_smooth_breaths, 6.5)
    assert len(w["hr"]) == int((g["Speed"].iloc[:cut] >= 6.5).sum())
    changed = g.copy()
    changed.loc[changed.index >= cut, ["HR", "Speed"]] = [230.0, 25.0]
    changed.loc[cut, "HR"] = g.loc[cut, "HR"]  # keep the cutoff breath itself so the cutoff is unchanged
    w2 = window_arrays(changed, AGE, 0.85, P2.hr_smooth_breaths, 6.5)
    for k in w:
        np.testing.assert_array_equal(w[k], w2[k])


def test_residual_features():
    speed = np.linspace(8, 14, 50)
    f = residual_features(150 + 2 * speed, speed, 140 + speed)
    assert f["res_mean"] == pytest.approx(np.mean(10 + speed)) and f["res_slope"] == pytest.approx(1.0)
    assert np.isnan(residual_features(np.full(5, 150.0), np.full(5, 10.0), np.full(5, 140.0))["res_slope"])


def test_crossfit_never_scores_a_participant_with_its_own_network():
    train = pd.DataFrame({"ID": np.repeat(np.arange(40), 2), "ID_test": [f"{i}" for i in range(80)]})
    a = crossfit_assignment(train, 4)
    assert set(a) == {0, 1, 2, 3}
    for k in range(4):
        assert not set(train.loc[a == k, "ID"]) & set(train.loc[a != k, "ID"])


def test_inhouse_training_is_deterministic_and_learns():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, len(FEATURES)))
    hr = 140 + 10 * X[:, 2] + rng.normal(0, 1, 3000)
    s1, m1 = train_inhouse(X, hr, 64, 0.1, 5, 256, 1e-3, 1e-4, 12)
    s2, m2 = train_inhouse(X, hr, 64, 0.1, 5, 256, 1e-3, 1e-4, 12)
    p1, p2 = predict_samples(m1, s1(X)), predict_samples(m2, s2(X))
    np.testing.assert_array_equal(p1, p2)
    assert np.mean(np.abs(p1 - hr)) < np.mean(np.abs(hr - hr.mean())) / 2


def test_random_reference_is_seeded():
    a = random_model(64, 0.1, 140.0, 15.0, 12)
    b = random_model(64, 0.1, 140.0, 15.0, 12)
    X = np.zeros((3, len(FEATURES)), dtype=np.float32)
    np.testing.assert_array_equal(predict_samples(a, X), predict_samples(b, X))
