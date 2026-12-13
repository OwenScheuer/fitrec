from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fitrec.vo2.data import SEALED, Phase2Config, input_cutoff
from fitrec.vo2.exp010 import (MODELS, PREREGISTERED, cross_validate, dev_cohort, fit_predict, load_config, select_model,
                               summarize)
from fitrec.vo2.features import (FEATURES, acsm_estimate, acsm_running_vo2, causal_cutoff, load_dev_breaths,
                                 window_features)

P2 = Phase2Config()
CFG = load_config(Path("configs/exp010.json"))
AGE = 30.0


def breaths(n=300, dt=2.0, recovery=20, seed=0):
    """Synthetic step test: 5 km/h warm-up, 1 km/h steps from 7 km/h, HR rising with speed, then recovery."""
    rng = np.random.default_rng(seed)
    t = np.arange(n + recovery) * dt
    speed = np.r_[np.full(30, 5.0), 7.0 + np.floor(np.arange(n - 30) / 30), np.full(recovery, 5.0)]
    hr = np.r_[60 + 7 * speed[:n] + rng.normal(0, 1, n), np.linspace(180, 120, recovery)]
    return pd.DataFrame({"time": t, "Speed": speed, "HR": hr})


def features(g, share=0.85, min_speed=6.5):
    f = window_features(g, AGE, share, P2.hr_smooth_breaths, P2.running_speed_kmh, CFG.hr_start_breaths, P2.ramp_step_kmh)
    f["acsm"] = acsm_estimate(g, AGE, share, P2.hr_smooth_breaths, min_speed, CFG.acsm_grade, CFG.acsm_plausible)
    return f


def test_config_matches_preregistration():
    assert CFG.primary_comparison == ("ridge_DS", "ridge_D") and CFG.primary_target == "vo2peak_rel"
    assert CFG.selection_margin_rel == 0.25 and CFG.submaximal == tuple(FEATURES)
    assert CFG.demographics == ("age", "sex_female", "weight", "height")
    assert CFG.acsm_grade == 0.0 and CFG.sensitivity_cutoffs == (0.75, 0.8)
    assert "tests/test_vo2_exp010.py" in PREREGISTERED and "docs/phase2/exp010_preregistration.md" in PREREGISTERED


def test_permitted_inputs_exclude_gas_and_performance_variables():
    banned = ("vo2", "vco2", "ve", "rr", "peak", "duration", "rer", "criterion", "maximal", "exclusion")
    for col in CFG.demographics + CFG.submaximal:
        assert not any(b == col or col.startswith(b) for b in banned), col


def test_causal_cutoff_matches_exp009_and_ignores_a_single_spike():
    g = breaths()
    i = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    assert g["time"].iloc[i] == input_cutoff(g, AGE, P2)
    spiked = g.copy()
    spiked.loc[40, "HR"] = 220.0  # one artefact far above the threshold
    assert causal_cutoff(spiked, AGE, 0.85, P2.hr_smooth_breaths) == i


def test_features_unchanged_when_everything_after_the_cutoff_changes():
    g = breaths()
    i = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    base = features(g)
    rng = np.random.default_rng(1)
    after = g.index > i
    for hr, speed in [(rng.uniform(40, 230, after.sum()), rng.uniform(0, 25, after.sum())), (np.nan, 30.0)]:
        changed = g.copy()
        changed.loc[after, "HR"] = hr
        changed.loc[after, "Speed"] = speed
        assert features(changed) == pytest.approx(base, nan_ok=True)
    truncated = g.iloc[: i + 1]  # the test could even stop at the cutoff breath
    assert features(truncated) == pytest.approx(base, nan_ok=True)


def test_speed_at_cutoff_is_the_median_over_the_crossing_window():
    g = breaths()
    i = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    f = features(g)
    assert f["speed_at_cutoff"] == g["Speed"].iloc[i - 9 : i + 1].median()
    assert f["cutoff_time"] == g["time"].iloc[i]
    lower = features(g, share=0.75)
    assert lower["cutoff_time"] <= f["cutoff_time"] and lower["speed_at_cutoff"] <= f["speed_at_cutoff"]


def test_threshold_never_reached_gives_missing_features():
    g = breaths().assign(HR=100.0)
    f = features(g)
    assert np.isnan(f["cutoff_time"]) and all(np.isnan(f[k]) for k in FEATURES) and np.isnan(f["acsm"])


def test_other_features_use_breaths_strictly_before_the_cutoff():
    g = breaths()
    i = causal_cutoff(g, AGE, 0.85, P2.hr_smooth_breaths)
    f = features(g)
    run = g.iloc[:i][g["Speed"].iloc[:i] >= P2.running_speed_kmh]
    assert f["hr_slope"] == pytest.approx(np.polyfit(run["Speed"], run["HR"], 1)[0])
    assert f["hr_start"] == pytest.approx(g["HR"].iloc[:10].median())
    assert f["protocol_ramp"] == 0.0
    ramp = g.assign(Speed=np.r_[np.full(30, 5.0), np.linspace(7, 16, len(g) - 30)])
    assert features(ramp)["protocol_ramp"] == 1.0


def test_acsm_equation_and_extrapolation():
    assert acsm_running_vo2(12.0) == pytest.approx(43.5)  # 200 m/min
    assert acsm_running_vo2(12.0, grade=0.01) - acsm_running_vo2(12.0) == pytest.approx(1.8)
    g = breaths()
    run = g["Speed"] >= 6.5
    g.loc[run, "HR"] = 60 + 3 * acsm_running_vo2(g.loc[run, "Speed"])  # exactly linear in oxygen cost
    g.loc[~run, "HR"] = 150.0  # warm-up walk at 5 km/h must not enter the fit
    est = acsm_estimate(g, AGE, 0.85, P2.hr_smooth_breaths, 6.5, 0.0, (10.0, 100.0))
    assert est == pytest.approx((208 - 0.7 * AGE - 60) / 3)


def test_acsm_fails_cleanly():
    g = breaths()
    falling = g.copy()
    run = g["Speed"] >= 6.5
    falling.loc[run, "HR"] = 175 - 0.5 * g.loc[run, "Speed"]  # HR falls as speed rises, still crosses at the end
    falling.loc[g.index >= 280, "HR"] = 190.0
    assert np.isnan(acsm_estimate(falling, AGE, 0.85, P2.hr_smooth_breaths, 6.5, 0.0, (10.0, 100.0)))
    assert np.isnan(acsm_estimate(g, AGE, 0.85, P2.hr_smooth_breaths, 6.5, 0.0, (10.0, 11.0)))  # implausible


def test_loader_never_parses_gas_columns_or_keeps_sealed_tests(tmp_path):
    rows = []
    for test, poison in [("1_1", False), ("2_1", True)]:
        g = breaths()
        rows.append(g.assign(ID_test=test, ID=int(test[0]), VO2="gas", VCO2="gas", RR="gas", VE="gas",
                             HR=g["HR"].astype(object) if not poison else "sealed"))
    (tmp_path / "malaga").mkdir()
    pd.concat(rows).sample(frac=1, random_state=0).to_csv(tmp_path / "malaga" / "test_measure.csv", index=False)
    out = load_dev_breaths(tmp_path, {"1_1"}, P2.hr_range, chunksize=97)
    assert set(out) == {"1_1"} and list(out["1_1"].columns) == ["time", "Speed", "HR"]
    assert out["1_1"]["time"].is_monotonic_increasing and out["1_1"]["HR"].dtype == float
    pd.testing.assert_frame_equal(out["1_1"].reset_index(drop=True), breaths().astype(float))


def test_dev_cohort_drops_sealed_and_ineligible_tests():
    tests = pd.DataFrame({"ID": [1, 1, 2, 3], "ID_test": ["1_1", "1_2", "2_1", "3_1"],
                          "exclusion": [None, "short_input", None, None]})
    splits = pd.DataFrame({"ID": [1, 2, 3], "split": ["0", SEALED, "4"]})
    dev = dev_cohort(tests, splits, (0, 1, 2, 3, 4))
    assert dev["ID_test"].tolist() == ["1_1", "3_1"] and dev["fold"].tolist() == [0, 4]


def synthetic_frame(n=200, seed=0):
    rng = np.random.default_rng(seed)
    ids = np.repeat(np.arange(n), 1 + (np.arange(n) % 7 == 0))
    k = len(ids)
    f = pd.DataFrame({"ID": ids, "ID_test": [f"{i}_{j}" for i, j in zip(ids, pd.Series(ids).groupby(ids).cumcount())],
                      "fold": ids % 5, "age": rng.uniform(18, 60, n)[ids], "sex_female": (rng.random(n) < 0.2)[ids].astype(float),
                      "weight": rng.normal(72, 9, n)[ids], "height": rng.normal(176, 7, n)[ids]})
    f["speed_at_cutoff"] = rng.normal(12, 2, k)
    f["hr_start"], f["hr_slope"], f["protocol_ramp"] = rng.normal(90, 10, k), rng.normal(8, 2, k), (rng.random(k) < 0.5) * 1.0
    f.loc[f.index[:5], "hr_slope"] = np.nan
    f["vo2peak_rel"] = 20 + 2.5 * f["speed_at_cutoff"] - 0.1 * f["age"] + rng.normal(0, 2, k)
    f["vo2peak_abs"] = f["vo2peak_rel"] * f["weight"] / 1000
    f["acsm_rel"] = f["vo2peak_rel"] + rng.normal(5, 4, k)
    f["acsm_rel_8kmh"] = f["acsm_rel"]
    return f


def test_cross_validation_is_participant_disjoint_and_finds_real_signal():
    f = synthetic_frame()
    pr, coefs = cross_validate(f, CFG, MODELS, ("vo2peak_rel",))
    assert len(pr) == len(f) * len(MODELS) and pr["pred"].notna().all()
    assert pr.groupby("ID")["fold"].nunique().max() == 1
    metrics, diffs = summarize(pr, CFG, [("ridge_DS", "ridge_D"), ("ridge_D", "ridge_DS")])
    assert diffs["verdict"].tolist() == ["supported", "reversed"]
    m = metrics.set_index("model")
    assert m.loc["ridge_DS", "mae"] < m.loc["mean", "mae"] and m.loc["acsm_cal", "mae"] < m.loc["acsm", "mae"]
    assert m.loc["ridge_DS", "r2"] > 0.5 and abs(m.loc["ridge_DS", "cal_slope"] - 1) < 0.2
    assert {"ridge_D", "ridge_S", "ridge_DS"} == {c["model"] for c in coefs}


def test_fitting_uses_training_rows_only():
    f = synthetic_frame()
    tr, te = f[f["fold"] != 0], f[f["fold"] == 0]
    poisoned = te.assign(vo2peak_rel=1e6, vo2peak_abs=1e6)  # evaluation labels must not reach any model
    for name in MODELS:
        a, _ = fit_predict(name, tr, te, "vo2peak_rel", CFG)
        b, _ = fit_predict(name, tr, poisoned, "vo2peak_rel", CFG)
        np.testing.assert_allclose(a, b)


def test_participant_weighting_counts_repeat_testers_once():
    pr = pd.DataFrame({"ID": [1, 1, 1, 2], "ID_test": ["a", "b", "c", "d"], "fold": 0, "target": "vo2peak_rel",
                       "model": "m", "pred": [10.0, 10.0, 10.0, 0.0], "label": [0.0, 0.0, 0.0, 0.0]})
    metrics, _ = summarize(pr, CFG, [])
    assert metrics["mae"].iloc[0] == pytest.approx(5.0)  # (10 + 0) / 2, not 30 / 4


def test_selection_takes_simplest_within_margin():
    metrics = pd.DataFrame({"target": "vo2peak_rel", "model": ["acsm_cal", "ridge_D", "ridge_DS", "gbm_DS"],
                            "mae": [6.0, 5.4, 5.2, 5.0]})
    assert select_model(metrics, CFG)[0] == "ridge_DS"
    assert select_model(metrics.assign(mae=[5.2, 5.3, 5.1, 5.0]), CFG)[0] == "acsm_cal"
