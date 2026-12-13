import numpy as np
import pandas as pd
import pytest

from fitrec.hr.baselines import personalized_offset, prior_windows
from fitrec.hr.exp002 import season
from fitrec.hr.temporal import TemporalGrid, decay_name, target_offsets, trend_name, window_offsets

DAY = 86_400
GRID = TemporalGrid(decay_days=(7.0, 1e9), slope_lambdas=(1.0, 1e12), recent_n=2)


def offsets(r, age, k=1.0, grid=GRID):
    return dict(zip(grid.names(), window_offsets(np.asarray(r, float), np.asarray(age, float), k, grid)))


def test_static_matches_exp001_personalized_offset():
    h = pd.DataFrame({"userId": 1, "end_ts": np.arange(6) * DAY + 3600.0})
    targets = pd.DataFrame({"userId": [1], "start_ts": [10 * DAY]})
    win = prior_windows(h, targets, 182.625)
    r = np.array([1.0, -2.0, 3.0, 0.5, 4.0, -1.0])
    out = target_offsets(r, h["end_ts"].to_numpy(), win, targets["start_ts"].to_numpy(), 0.7, GRID)
    assert out["static"].iloc[0] == pytest.approx(personalized_offset(r, win, 0.7, None)[0])
    assert out["recent"].iloc[0] == pytest.approx(personalized_offset(r, win, 0.7, 2)[0])


def test_limits_reduce_to_static():
    o = offsets([1.0, 2.0, 6.0], [30.0, 10.0, 1.0])
    assert o[decay_name(1e9)] == pytest.approx(o["static"])
    assert o[trend_name(1e12)] == pytest.approx(o["static"], abs=1e-6)


def test_decay_weights_recent_workouts_more():
    o = offsets([0.0, 0.0, 10.0], [60.0, 30.0, 1.0])
    assert o[decay_name(7.0)] > o["static"]


def test_trend_extrapolates_a_rising_residual():
    age = np.array([90.0, 60.0, 30.0, 1.0])
    r = 10 - age / 10  # rising toward the target
    o = offsets(r, age, k=0.01)
    assert o[trend_name(1.0)] > o["static"]


def test_no_priors_give_zero():
    assert set(offsets([], []).values()) == {0.0}


def test_shuffle_keeps_static_and_changes_order_sensitive_methods():
    h = pd.DataFrame({"userId": 1, "end_ts": np.arange(30) * DAY + 3600.0})
    targets = pd.DataFrame({"userId": [1], "start_ts": [31 * DAY]})
    win = prior_windows(h, targets, 182.625)
    r = np.linspace(-5, 5, 30)
    args = (r, h["end_ts"].to_numpy(), win, targets["start_ts"].to_numpy(), 1.0, GRID)
    real, shuffled = target_offsets(*args), target_offsets(*args, rng=np.random.default_rng(0))
    assert shuffled["static"].iloc[0] == pytest.approx(real["static"].iloc[0])
    assert shuffled[decay_name(7.0)].iloc[0] != pytest.approx(real[decay_name(7.0)].iloc[0])


def test_offsets_ignore_later_workouts():
    base = pd.DataFrame({"userId": 1, "end_ts": np.arange(5) * DAY + 3600.0})
    later = pd.concat([base, pd.DataFrame({"userId": 1, "end_ts": [20 * DAY, 21 * DAY]})], ignore_index=True)
    targets = pd.DataFrame({"userId": [1], "start_ts": [6 * DAY]})
    r = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a = target_offsets(r, base["end_ts"].to_numpy(), prior_windows(base, targets, 182.625), targets["start_ts"].to_numpy(), 1.0, GRID)
    b = target_offsets(np.r_[r, 1e6, -1e6], later["end_ts"].to_numpy(), prior_windows(later, targets, 182.625),
                       targets["start_ts"].to_numpy(), 1.0, GRID)
    pd.testing.assert_frame_equal(a, b)


def test_prior_mask_restricts_priors():
    h = pd.DataFrame({"userId": 1, "end_ts": np.arange(4) * DAY + 3600.0})
    targets = pd.DataFrame({"userId": [1], "start_ts": [5 * DAY]})
    win = prior_windows(h, targets, 182.625)
    r = np.array([100.0, 1.0, 100.0, 1.0])
    out = target_offsets(r, h["end_ts"].to_numpy(), win, targets["start_ts"].to_numpy(), 0.0, GRID,
                         prior_mask=lambda pos, lo, hi: np.array([False, True, False, True]))
    assert out["static"].iloc[0] == pytest.approx(1.0)


def test_season_flips_in_southern_hemisphere():
    july = pd.Timestamp("2015-07-15", tz="UTC").timestamp()
    assert season(np.array([july, july]), np.array([50.0, -33.0])).tolist() == ["summer", "winter"]
