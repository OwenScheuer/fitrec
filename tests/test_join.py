import pytest

from conftest import START, build_frames, joined, make_hr, make_meta
from fitrec.join import join_hr_meta


def test_all_hr_rows_retained_with_unmatched_flagged():
    a, b = make_hr(user=1, wid=1), make_hr(user=1, wid=2, seed=1)
    frame = joined([a, b], [make_meta(a)])
    assert len(frame) == 2
    assert frame["has_meta"].tolist() == [True, False]
    assert frame["meta_key_count"].tolist() == [1, 0]


def test_join_uses_both_user_and_workout_id():
    a = make_hr(user=1, wid=7)
    other_user = make_hr(user=2, wid=7, seed=1)
    frame = joined([a], [make_meta(other_user)])
    assert not frame["has_meta"].iloc[0]


def test_metadata_only_records_do_not_add_rows():
    a = make_hr(user=1, wid=1)
    extra = make_hr(user=9, wid=9, seed=3)
    assert len(joined([a], [make_meta(a), make_meta(extra)])) == 1


def test_duplicate_meta_key_does_not_multiply_rows():
    a = make_hr()
    frame = joined([a], [make_meta(a, distance=1.0), make_meta(a, distance=2.0)])
    assert len(frame) == 1
    assert frame["meta_key_count"].iloc[0] == 2
    assert frame["meta_distance"].iloc[0] == 1.0  # first occurrence wins


def test_duplicate_hr_rows_are_retained_for_auditing():
    a = make_hr()
    assert len(joined([a, a], [make_meta(a)])) == 2


def test_clock_offset_measured_and_intervals_compared():
    a = make_hr(start=START)
    frame = joined([a])
    assert frame["meta_minus_hr_start_s"].iloc[0] == -25_200
    assert frame["ts_intervals_agree"].iloc[0]
    assert frame["start_ts_utc"].iloc[0] == START - 25_200  # metadata clock is the time axis


def test_detects_disagreement_between_files():
    a = make_hr()
    changed = make_meta(a, sport="walk")
    changed["timestamp"] = changed["timestamp"][::-1]
    frame = joined([a], [changed])
    assert not frame["sport_agrees"].iloc[0]
    assert not frame["ts_intervals_agree"].iloc[0]


def test_row_order_preserved():
    records = [make_hr(user=1, wid=i, seed=i) for i in (5, 1, 3)]
    assert joined(records)["id"].tolist() == [5, 1, 3]


def test_cross_check_ratios_guard_against_zero_denominator():
    stationary = make_hr(latitude=[50.0] * 500)
    frame = joined([stationary], [make_meta(stationary, distance=1.0)])
    assert frame["meta_distance_to_gps"].isna().all()


def test_join_validate_rejects_nothing_silently():
    hr, meta = build_frames([make_hr()], [make_meta(make_hr())])
    assert join_hr_meta(hr, meta)["has_meta"].all()
    with pytest.raises(KeyError):
        join_hr_meta(hr, meta.drop(columns="userId"))
