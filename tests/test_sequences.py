import numpy as np
import pytest

from conftest import make_hr
from fitrec.config import CoverageConfig, QualityConfig
from fitrec.sequences import (
    binned_speed_cv, delta_hash, gps_stats, haversine_km, heart_rate_stats, iso_to_epochs,
    speed_field_stats, summarize_hr_record, summarize_meta_record, timestamp_stats,
)

CFG, COV = QualityConfig(), CoverageConfig()


def test_haversine_one_degree_latitude():
    assert haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.19, abs=0.01)


def test_timestamp_stats_use_actual_irregular_intervals():
    stats = timestamp_stats(np.array([100.0, 101.0, 111.0, 141.0]))
    assert stats["span_s"] == 41
    assert stats["dt_median_s"] == 10
    assert stats["dt_max_s"] == 30
    assert stats["n_dt_zero"] == 0


def test_timestamp_stats_count_repeats_and_reversals():
    stats = timestamp_stats(np.array([100.0, 100.0, 90.0, 120.0]))
    assert stats["n_dt_zero"] == 1
    assert stats["n_dt_negative"] == 1
    assert stats["ts_min"] == 90


def test_timestamp_stats_handle_empty_and_nonfinite():
    assert timestamp_stats(None)["span_s"] is None
    assert timestamp_stats(np.array([]))["span_s"] is None
    stats = timestamp_stats(np.array([1.0, np.nan]))
    assert stats["n_ts_nonfinite"] == 1 and stats["span_s"] is None


def test_delta_hash_ignores_constant_offset_only():
    a = np.array([10.0, 15.0, 22.0])
    assert delta_hash(a) == delta_hash(a - 25_200)
    assert delta_hash(a) != delta_hash(np.array([10.0, 16.0, 22.0]))


def test_iso_parsing_reads_clock_as_written():
    epochs, failures = iso_to_epochs(["1970-01-01T00:00:10.000Z", "bad"])
    assert epochs[0] == 10 and np.isnan(epochs[1]) and failures == 1


def test_heart_rate_counts_invalid_without_altering_data():
    hr = np.array([0.0, 20.0, 150.0, 300.0, np.nan])
    stats = heart_rate_stats(hr, None, CFG)
    assert stats["hr_n_zero"] == 1
    assert stats["hr_n_below_min"] == 2
    assert stats["hr_n_above_max"] == 1
    assert stats["hr_n_nonfinite"] == 1
    assert stats["hr_invalid_fraction"] == pytest.approx(0.8)
    assert stats["hr_max"] == 150


def test_hr_time_weighting_respects_irregular_sampling():
    hr, ts = np.array([100.0, 100.0, 200.0]), np.array([0.0, 90.0, 100.0])
    stats = heart_rate_stats(hr, ts, CFG)
    assert stats["hr_mean_time_weighted"] == pytest.approx((100 * 90 + 150 * 10) / 100)
    assert stats["hr_mean_samples"] == pytest.approx(400 / 3)


def test_gps_derived_speed_recovers_known_rate_under_irregular_sampling():
    record = make_hr(speed_kmh=12.0)
    row, _ = summarize_hr_record(record, CFG, COV)
    assert row["gps_speed_moving_kmh"] == pytest.approx(12.0, rel=0.02)
    assert row["pause_fraction"] < 0.01
    assert row["gps_n_jump_segments"] == 0


def test_gps_flags_null_island_and_jumps():
    lat = np.array([0.0, 50.0, 50.0001, 51.0, 51.0001])
    lon = np.array([0.0, 8.0, 8.0, 8.0, 8.0])
    ts = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    stats = gps_stats(lat, lon, ts, "run", CFG, COV)
    assert stats["gps_n_zero_zero"] == 1
    assert stats["gps_n_invalid"] == 1
    assert stats["gps_n_jump_segments"] == 1  # about 111 km in 10 s


def test_jump_limit_depends_on_sport():
    lat = np.array([50.0, 50.0025, 50.005])  # about 100 km/h
    ts = np.array([0.0, 10.0, 20.0])
    lon = np.full(3, 8.0)
    assert gps_stats(lat, lon, ts, "run", CFG, COV)["gps_n_jump_segments"] == 2
    assert gps_stats(lat, lon, ts, "bike", CFG, COV)["gps_n_jump_segments"] == 0


def test_coarse_sampling_of_long_workout_is_not_read_as_paused():
    n = 500
    ts = np.arange(n) * 40.0  # as in a 5.5 h workout decimated to 500 samples
    lat = 50 + np.arange(n) * (40 * 10 / 3600) / 111.19
    stats = gps_stats(lat, np.full(n, 8.0), ts, "run", CFG, COV)
    assert stats["pause_fraction"] < 0.01
    assert stats["gps_speed_moving_kmh"] == pytest.approx(10, rel=0.01)


def test_real_gap_within_coarse_workout_still_counts_as_pause():
    ts = np.r_[np.arange(100) * 10.0, 990 + 1000 + np.arange(100) * 10.0]
    lat = 50 + np.arange(200) * (10 * 10 / 3600) / 111.19
    stats = gps_stats(lat, np.full(200, 8.0), ts, "run", CFG, COV)
    assert 0.3 < stats["pause_fraction"] < 0.4


def test_speed_cv_constant_speed_is_zero_and_warmup_skipped():
    elapsed = np.arange(0, 1800, 10.0)
    seconds = np.full(elapsed.size, 10.0)
    km = np.where(elapsed < 300, 0.1, 0.02)  # a fast warm-up must not matter
    assert binned_speed_cv(elapsed, km, seconds, COV) == pytest.approx(0.0, abs=1e-9)


def test_speed_cv_requires_enough_bins():
    elapsed = np.arange(300, 400, 10.0)
    assert binned_speed_cv(elapsed, np.full(10, 0.02), np.full(10, 10.0), COV) is None


def test_speed_integral_does_not_assume_units():
    speed, ts = np.array([10.0, 10.0]), np.array([0.0, 3600.0])
    assert speed_field_stats(speed, ts)["speed_field_integral_per_hour"] == pytest.approx(10.0)


def test_missing_speed_is_recorded_not_filled():
    row, arrays = summarize_hr_record(make_hr(), CFG, COV)
    assert row["has_speed"] is False and row["n_speed"] is None
    assert arrays["speed"] is None and row["speed_field_min"] is None


def test_misaligned_lengths_detected():
    record = make_hr()
    record["heart_rate"] = record["heart_rate"][:-1]
    row, _ = summarize_hr_record(record, CFG, COV)
    assert row["lengths_aligned"] is False


def test_identical_content_has_identical_fingerprint():
    a, _ = summarize_hr_record(make_hr(wid=1), CFG, COV)
    b, _ = summarize_hr_record(make_hr(wid=2), CFG, COV)
    c, _ = summarize_hr_record(make_hr(wid=3, seed=7), CFG, COV)
    assert a["seq_fingerprint"] == b["seq_fingerprint"] != c["seq_fingerprint"]


def test_meta_keeps_missing_as_null_and_weather_lossless():
    row = summarize_meta_record({
        "userId": 1, "id": 2, "sport": "run", "gender": "male", "url": "u",
        "timestamp": [], "duration": 5.0, "distance": None, "ascent": None, "descent": None,
        "calories": None, "hydration": None,
        "weather": {"type": 7, "temperature": -3.5, "future_field": "kept"},
    })
    assert row["distance"] is None and row["duration"] == 5.0
    assert row["weather_temperature"] == -3.5 and row["weather_humidity"] is None
    assert "future_field" in row["weather_json"]
