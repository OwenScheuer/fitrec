import numpy as np
import pandas as pd
import pytest

from fitrec.config import SECONDS_PER_DAY, EligibilityConfig
from fitrec.coverage import athlete_coverage, distribution, history_features, longest_continuous, prior_eligibility

DAY = SECONDS_PER_DAY


def frame(days, user=1):
    return pd.DataFrame({"userId": user, "id": range(len(days)), "start_ts_utc": [1_400_000_000 + d * DAY for d in days]})


def test_history_counts_only_strictly_earlier_workouts():
    out = history_features(frame([0, 10, 20]), ["userId"], "x")
    assert out["x_prior_n"].tolist() == [0, 1, 2]
    assert np.isnan(out["x_days_since_prior"].iloc[0])
    assert out["x_days_since_prior"].tolist()[1:] == [10, 10]
    assert out["x_days_since_first"].tolist()[1:] == [10, 20]


def test_history_has_no_future_leakage():
    """Adding later workouts must not change any earlier workout's features."""
    full = frame([0, 3, 40, 100, 130, 300])
    all_features = history_features(full, ["userId"], "x")
    for cut in range(1, len(full)):
        partial = history_features(full.iloc[:cut], ["userId"], "x")
        pd.testing.assert_frame_equal(partial, all_features.iloc[:cut])


def test_history_correct_regardless_of_row_order():
    days = [50, 0, 100, 10]
    out = history_features(frame(days), ["userId"], "x")
    assert out["x_prior_n"].tolist() == [2, 0, 3, 1]


def test_simultaneous_workouts_are_not_each_others_history():
    out = history_features(frame([0, 5, 5]), ["userId"], "x")
    assert out["x_prior_n"].tolist() == [0, 1, 1]


def test_history_90_day_window_excludes_older_and_current():
    out = history_features(frame([0, 50, 89, 91, 200]), ["userId"], "x")
    assert out["x_prior_n_90d"].tolist() == [0, 1, 2, 2, 0]


def test_history_is_separate_per_athlete():
    both = pd.concat([frame([0, 10], user=1), frame([5], user=2)], ignore_index=True)
    out = history_features(both, ["userId"], "x")
    assert out["x_prior_n"].tolist() == [0, 1, 0]


def test_longest_continuous_splits_on_gaps():
    days = np.array([0.0, 30, 60, 200, 210, 400, 450, 500, 550])
    assert longest_continuous(days, 60) == (150.0, 4, 5)
    assert longest_continuous(np.array([]), 60) == (0.0, 0, 0)


def test_coverage_six_month_span_and_gaps():
    row = athlete_coverage(frame([0, 90, 200]), ["userId"]).iloc[0]
    assert row["n_workouts"] == 3
    assert row["span_days"] == 200
    assert row["max_gap_days"] == 110
    assert row["longest_continuous_span_days"] == 0  # both gaps exceed 60 days


def test_coverage_separates_sports():
    df = frame([0, 10, 20]).assign(sport=["run", "bike", "run"])
    table = athlete_coverage(df, ["userId", "sport"])
    assert table.set_index("sport")["n_workouts"].to_dict() == {"bike": 1, "run": 2}


def test_single_workout_has_zero_span():
    row = athlete_coverage(frame([0]), ["userId"]).iloc[0]
    assert row["span_days"] == 0 and np.isnan(row["max_gap_days"])


def test_distribution_empty_is_nan():
    assert np.isnan(distribution(pd.Series(dtype=float))["median"])
    assert distribution(pd.Series([1, 2, 3]))["median"] == pytest.approx(2)


# Causal eligibility ----------------------------------------------------------

ELIG = EligibilityConfig(window_days=100, min_prior_in_window=2, max_days_since_prior=30)


def runs(days, user=1, span_s=3_600):
    return frame(days, user).assign(span_s=span_s)


def test_eligibility_counts_only_runs_that_have_ended():
    # The second run starts 30 minutes into the first, which is still in progress.
    df = runs([0, 0.5 / 24, 1]).assign(span_s=[3_600, 600, 600])
    out = prior_eligibility(df, ELIG)
    assert out["elig_prior_n_window"].tolist() == [0, 0, 2]


def test_eligibility_window_and_recency():
    out = prior_eligibility(runs([0, 10, 20, 60, 200]), ELIG)
    assert out["elig_prior_n_window"].tolist() == [0, 1, 2, 3, 0]
    assert out["eligible"].tolist() == [False, False, True, False, False]  # day 60: last ended 40 days before


def test_eligibility_has_no_future_leakage():
    """Adding later workouts, for this athlete or another, must not change earlier eligibility."""
    full = pd.concat([runs([0, 5, 9, 14, 30, 33, 90, 95, 99]), runs([1, 2, 50], user=2)], ignore_index=True)
    full = full.sort_values("start_ts_utc", ignore_index=True)
    complete = prior_eligibility(full, ELIG)
    for cut in range(1, len(full)):
        partial = prior_eligibility(full.iloc[:cut], ELIG)
        pd.testing.assert_frame_equal(partial, complete.iloc[:cut], check_dtype=False)


def test_eligibility_independent_of_row_order_and_other_athletes():
    df = pd.concat([runs([0, 5, 9, 14]), runs([1, 6, 10, 13], user=2)], ignore_index=True)
    alone = prior_eligibility(df[df["userId"].eq(1)], ELIG)
    shuffled = prior_eligibility(df.sample(frac=1, random_state=3), ELIG).sort_index()
    pd.testing.assert_frame_equal(shuffled.loc[alone.index], alone, check_dtype=False)
