import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from conftest import make_hr
from fitrec.config import EligibilityConfig
from fitrec.hr.baselines import Ridge, personalized_offset, prior_windows, recent_hr, shrinkage_k
from fitrec.hr.experiment import (
    Exp001Config, Samples, HeldOutTestAccess, assert_training_only, load_training_workouts, run_fold,
)
from fitrec.hr.features import FEATURES, FeatureConfig, build_inputs, ewm_irregular, padded, sample_weights

DAY = 86_400


def arrays(records, width=500):
    cols = {k: pa.array([r[k] for r in records]) for k in ("timestamp", "latitude", "longitude", "altitude", "heart_rate")}
    return {k: padded(v, width) for k, v in cols.items()}


# Inputs ------------------------------------------------------------------------

def test_padded_round_trip_and_null_lists():
    out = padded(pa.array([[1.0, 2.0], None, [3.0]]), 3)
    np.testing.assert_array_equal(out[0, :2], [1, 2])
    assert np.isnan(out[1]).all() and out[2, 0] == 3 and np.isnan(out[2, 1:]).all()


def test_ewm_uses_actual_intervals_and_holds_on_missing():
    x = np.array([[np.nan, 10.0, np.nan, 10.0]])
    short = ewm_irregular(x, np.array([[0, 1.0, 1.0, 1.0]]), tau_s=60)
    long = ewm_irregular(x, np.array([[0, 60.0, 60.0, 60.0]]), tau_s=60)
    assert short[0, 1] < long[0, 1]  # a longer interval moves further toward the input
    assert short[0, 2] == short[0, 1]  # NaN input holds the value
    assert ewm_irregular(x, np.array([[0, 1.0, 1.0, 1.0]]), 60)[0, 0] == 0.0


def test_inputs_are_causal_within_a_workout():
    a = arrays([make_hr(seed=1)])
    later = {k: v.copy() for k, v in a.items()}
    later["latitude"][0, 300:] += 0.01
    later["altitude"][0, 300:] += 50
    before, after = build_inputs(a["timestamp"], a["latitude"], a["longitude"], a["altitude"]), \
        build_inputs(later["timestamp"], later["latitude"], later["longitude"], later["altitude"])
    np.testing.assert_array_equal(before[0, :300], after[0, :300])
    assert not np.allclose(before[0, 300:], after[0, 300:])


def test_speed_is_km_per_hour_from_irregular_timestamps():
    a = arrays([make_hr(speed_kmh=10.0, seed=2)])
    X = build_inputs(a["timestamp"], a["latitude"], a["longitude"], a["altitude"])
    assert np.diff(a["timestamp"][0, :500]).std() > 0  # intervals really are irregular
    assert X[0, -1, FEATURES.index("speed_120s")] == pytest.approx(10.0, rel=0.03)


def test_grade_from_altitude_over_distance():
    record = make_hr(speed_kmh=10.0, seed=3)
    lat = np.asarray(record["latitude"])
    record["altitude"] = list(100 + 0.05 * (lat - lat[0]) * 111_190)  # 5% climb
    a = arrays([record])
    X = build_inputs(a["timestamp"], a["latitude"], a["longitude"], a["altitude"])
    assert X[0, -1, FEATURES.index("grade_300s")] == pytest.approx(0.05, rel=0.05)


def test_sample_weights_sum_to_span():
    ts = np.array([[0.0, 5, 12, 20, np.nan]])
    w = sample_weights(ts)
    assert w.sum() == pytest.approx(20) and w[0, -1] == 0


# Models ------------------------------------------------------------------------

def test_ridge_recovers_a_linear_relation_and_keeps_training_scaling():
    rng = np.random.default_rng(0)
    X = rng.normal(5, 2, size=(5_000, 3)).astype(np.float32)
    y = 100 + X @ np.array([2.0, -1.0, 0.5])
    model = Ridge(lam=1e-6).fit(X, y, np.ones(len(y)))
    np.testing.assert_allclose(model.predict(X[:10]), y[:10], atol=1e-3)
    shifted = X + 100
    assert not np.allclose(model.predict(shifted[:10]), Ridge(lam=1e-6).fit(shifted, y, np.ones(len(y))).predict(shifted[:10]))


def test_shrinkage_small_when_athletes_differ_strongly():
    rng = np.random.default_rng(1)
    offsets = rng.normal(0, 10, 50)
    frame = pd.DataFrame({"userId": np.repeat(np.arange(50), 20)})
    frame["resid"] = offsets[frame["userId"]] + rng.normal(0, 2, len(frame))
    assert shrinkage_k(frame) < 0.2
    frame["resid"] = rng.normal(0, 2, len(frame))  # no athlete differences
    assert shrinkage_k(frame) > 50


def history(rows):
    """rows: (userId, start_day, span_s) sorted by user then end."""
    frame = pd.DataFrame(rows, columns=["userId", "start_day", "span_s"])
    frame["start_ts"] = frame["start_day"] * DAY
    frame["end_ts"] = frame["start_ts"] + frame["span_s"]
    return frame.sort_values(["userId", "end_ts"], ignore_index=True)


def test_prior_windows_only_ended_workouts_of_the_same_athlete():
    h = history([(1, 0, 3600), (1, 10, 3600), (1, 20.01, 3600), (2, 19, 3600), (1, 300, 3600)])
    # Target starts on day 20.02, 14 minutes after a run that started on day 20.01 and is still running.
    targets = pd.DataFrame({"userId": [1], "start_ts": [20.02 * DAY]})
    win = prior_windows(h, targets, window_days=182.625)
    assert win["n_prior"].tolist() == [2]
    assert set(h.loc[win["lo"].iloc[0]:win["hi"].iloc[0] - 1, "start_day"]) == {0, 10}


def test_prior_windows_unchanged_by_later_workouts():
    base = [(1, d, 3600) for d in (0, 5, 9, 30)]
    targets = pd.DataFrame({"userId": [1, 1], "start_ts": [10 * DAY, 31 * DAY]})
    h1 = history(base)
    h2 = history(base + [(1, 40, 3600), (1, 50, 3600)])
    v1 = np.arange(len(h1), dtype=float)
    v2 = np.r_[v1, [1e6, -1e6]]
    w1, w2 = prior_windows(h1, targets, 182.625), prior_windows(h2, targets, 182.625)
    np.testing.assert_array_equal(personalized_offset(v1, w1, 1.0, None), personalized_offset(v2, w2, 1.0, None))
    np.testing.assert_array_equal(recent_hr(v1, w1, 2), recent_hr(v2, w2, 2))


def test_window_and_caps():
    h = history([(1, d, 3600) for d in (0, 100, 150, 190)])
    targets = pd.DataFrame({"userId": [1], "start_ts": [200 * DAY]})
    win = prior_windows(h, targets, 182.625)
    assert win["n_prior"].tolist() == [3]  # day 0 ended outside the window
    values = np.array([1000.0, 1.0, 2.0, 3.0])
    assert recent_hr(values, win, 2)[0] == pytest.approx(2.5)
    assert personalized_offset(values, win, 0.0, None)[0] == pytest.approx(2.0)
    assert personalized_offset(values, win, 3.0, None)[0] == pytest.approx(1.0)


def test_no_prior_history_means_no_offset():
    h = history([(1, 0, 3600)])
    win = prior_windows(h, pd.DataFrame({"userId": [2], "start_ts": [10 * DAY]}), 182.625)
    assert personalized_offset(np.array([5.0]), win, 1.0, None)[0] == 0
    assert np.isnan(recent_hr(np.array([5.0]), win, 3)[0])


# Fold isolation and test-split guard ---------------------------------------------

def synthetic_fold_data(n_athletes=10, per=12, seed=0):
    rng = np.random.default_rng(seed)
    rows, X, hr, w, row_idx, elapsed = [], [], [], [], [], []
    r = 0
    for a in range(n_athletes):
        for k in range(per):
            rows.append({"userId": a, "id": r, "link_group": a, "cv_fold": a % 5, "start_ts": k * DAY,
                         "end_ts": k * DAY + 3600, "eligible": k >= 10, "elig_prior_n_window": k, "hr_mean": 0.0})
            x = rng.normal(size=(50, len(FEATURES))).astype(np.float32)
            y = 140 + 3 * a + x[:, 2] * 5 + rng.normal(0, 1, 50)
            X.append(x), hr.append(y.astype(np.float32)), w.append(np.ones(50, np.float32))
            row_idx.append(np.full(50, r)), elapsed.append(np.arange(50, dtype=np.float32) / 10)
            r += 1
    workouts = pd.DataFrame(rows)
    samples = Samples(np.concatenate(X), np.concatenate(hr), np.concatenate(w), np.concatenate(row_idx), np.concatenate(elapsed))
    for i in range(len(workouts)):
        m = samples.row == i
        workouts.loc[i, "hr_mean"] = samples.hr[m].mean()
    return workouts, samples


def test_population_fit_never_sees_the_held_out_fold():
    workouts, samples = synthetic_fold_data()
    _, _, info, coefs = run_fold(0, workouts, samples, Exp001Config(), EligibilityConfig())
    altered = Samples(samples.X, samples.hr.copy(), samples.w, samples.row, samples.elapsed)
    held_out = workouts["cv_fold"].eq(0).to_numpy()[samples.row]
    altered.hr[held_out] += 50
    _, _, info2, coefs2 = run_fold(0, workouts, altered, Exp001Config(), EligibilityConfig())
    np.testing.assert_allclose(coefs["coef_standardized"], coefs2["coef_standardized"])
    assert info["constant_bpm"] == info2["constant_bpm"] and info["shrinkage_k"] == info2["shrinkage_k"]


def test_target_hr_does_not_enter_its_own_prediction():
    """Raising one target's HR changes its errors only by exactly that shift."""
    workouts, samples = synthetic_fold_data()
    result, *_ = run_fold(0, workouts, samples, Exp001Config(), EligibilityConfig())
    target = int(result["id"].iloc[-1])  # the athlete's latest target: no later target uses it as history
    altered = Samples(samples.X, samples.hr.copy(), samples.w, samples.row, samples.elapsed)
    altered.hr[samples.row == target] += 1000
    workouts2 = workouts.copy()
    workouts2.loc[target, "hr_mean"] += 1000
    result2, *_ = run_fold(0, workouts2, altered, Exp001Config(), EligibilityConfig())
    others = result["id"] != target
    pd.testing.assert_frame_equal(result[others], result2[others])
    changed = result2.loc[~others].iloc[0]
    assert changed["population"] > 900 and changed["personal_all"] > 900


def test_guard_rejects_test_split_rows():
    accounts = pd.DataFrame({"userId": [1, 2], "split": ["train", "test"]})
    ok = pd.DataFrame({"userId": [1], "split": ["train"], "cv_fold": [0]})
    assert_training_only(ok, accounts)
    for bad in (pd.DataFrame({"userId": [2], "split": ["train"], "cv_fold": [0]}),
                pd.DataFrame({"userId": [1], "split": ["test"], "cv_fold": [0]}),
                pd.DataFrame({"userId": [1], "split": ["train"], "cv_fold": [-1]})):
        with pytest.raises(HeldOutTestAccess):
            assert_training_only(bad, accounts)


def test_loader_reads_only_training_rows(tmp_path):
    workouts = pd.DataFrame({
        "userId": [1, 1, 2], "id": [10, 11, 20], "start_ts_utc": [0, DAY, 0], "span_s": [3600.0] * 3,
        "meta_duration": [3600.0] * 3, "split": ["train", "train", "test"], "cv_fold": [0, 0, -1],
        "link_group": [1, 1, 2], "eligible": [False, True, True], "elig_prior_n_window": [0.0, 1.0, 1.0],
        "comparable_primary": [True, True, True],
    })
    workouts.to_parquet(tmp_path / "workouts.parquet")
    pd.DataFrame({"userId": [1, 2], "split": ["train", "test"]}).to_parquet(tmp_path / "athlete_splits.parquet")
    loaded = load_training_workouts(tmp_path)
    assert set(loaded["userId"]) == {1} and loaded["split"].eq("train").all()
