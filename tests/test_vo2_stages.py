import numpy as np
import pandas as pd
import pytest

from fitrec.vo2.stages import malaga_pseudo_stages, stage_features

AGE = 30.0
THR = 0.85 * (208 - 0.7 * AGE)  # 158.95


def stepped(n_stages=8, per_stage=30, dt=2.0):
    """Synthetic step test: 1 km/h steps from 7 km/h; HR rises within each stage."""
    speed = np.repeat(7.0 + np.arange(n_stages), per_stage)
    within = np.tile(np.linspace(0, 1, per_stage), n_stages)
    hr = 100 + 10 * (speed - 7) + 5 * within
    t = np.arange(len(speed)) * dt
    return pd.DataFrame({"time": t, "Speed": speed, "HR": hr, "VO2": 1.0, "VCO2": 1.0})


def test_pseudo_stages_average_the_final_third():
    st = malaga_pseudo_stages(stepped(), 6.5, 1.0, 1 / 3)
    assert len(st) == 8 and st["speed"].tolist() == [7.0 + k for k in range(8)]
    tail = np.linspace(0, 1, 30)
    t = np.arange(30) * 2.0
    expected = 100 + 5 * tail[t >= t[-1] - (t[-1] - t[0]) / 3].mean()
    assert st["HR"].iloc[0] == pytest.approx(expected)


def test_pseudo_stages_ignore_walking_and_recovery():
    g = stepped()
    walk = pd.DataFrame({"time": -np.arange(1, 11)[::-1] * 2.0, "Speed": 5.0, "HR": 80.0, "VO2": 1.0, "VCO2": 1.0})
    rec = pd.DataFrame({"time": g["time"].iloc[-1] + np.arange(1, 11) * 2.0, "Speed": 5.0, "HR": 170.0, "VO2": 1.0, "VCO2": 1.0})
    st = malaga_pseudo_stages(pd.concat([walk, g, rec], ignore_index=True), 6.5, 1.0, 1 / 3)
    pd.testing.assert_frame_equal(st, malaga_pseudo_stages(g, 6.5, 1.0, 1 / 3))


def test_stage_features_slope_and_interpolation():
    st = pd.DataFrame({"speed": [8.0, 9.0, 10.0, 11.0, 12.0], "HR": [130.0, 140.0, 150.0, 162.0, 175.0]})
    f = stage_features(st, AGE, 0.85, 2)
    assert f["n_input_stages"] == 3 and f["crossed"]
    assert f["hr_slope_stage"] == pytest.approx(10.0)
    assert f["speed_at_cutoff_stage"] == pytest.approx(10.0 + (THR - 150.0) / 12.0)


def test_stage_features_missing_when_undefined():
    never = stage_features(pd.DataFrame({"speed": [8.0, 9.0], "HR": [120.0, 125.0]}), AGE, 0.85, 2)
    assert not never["crossed"] and np.isnan(never["speed_at_cutoff_stage"]) and never["hr_slope_stage"] == pytest.approx(5.0)
    first = stage_features(pd.DataFrame({"speed": [8.0, 9.0], "HR": [165.0, 170.0]}), AGE, 0.85, 2)
    assert first["n_input_stages"] == 0 and np.isnan(first["hr_slope_stage"]) and np.isnan(first["speed_at_cutoff_stage"])


def test_stage_features_use_only_speed_and_hr():
    st = pd.DataFrame({"speed": [8.0, 9.0, 10.0, 11.0], "HR": [130.0, 140.0, 150.0, 165.0]})
    a = stage_features(st, AGE, 0.85, 2)
    b = stage_features(st.assign(VO2="poison", lactate="poison"), AGE, 0.85, 2)
    assert a == pytest.approx(b)
