import dataclasses

import numpy as np
import pytest

from conftest import START, joined, make_hr, make_meta
from fitrec.config import COMPARABLE_TIERS, QualityConfig
from fitrec.quality import ALL_RULES, apply_quality, exclusion_table


def flag(hr_record, rule, meta=None, **kwargs):
    frame = apply_quality(joined([hr_record], [meta or make_meta(hr_record)]), **kwargs)
    return bool(frame[f"qf_{rule}"].iloc[0])


def test_clean_workout_passes_everything():
    frame = apply_quality(joined([make_hr()]))
    row = frame.iloc[0]
    assert row["is_core_usable"] and row["is_gps_usable"] and row["is_usable_run"]
    assert row["n_exclusion_reasons"] == 0
    assert row["first_exclusion_reason"] is None or str(row["first_exclusion_reason"]) == "<NA>"


def test_no_meta_match_flagged():
    a = make_hr()
    frame = apply_quality(joined([a], [make_meta(make_hr(wid=999, seed=2))]))
    assert frame["qf_no_meta_match"].iloc[0] and not frame["is_core_usable"].iloc[0]


def test_too_few_samples():
    assert flag(make_hr(n=50), "too_few_samples")
    assert not flag(make_hr(n=100), "too_few_samples")


def test_not_exactly_500_samples_is_acceptable():
    frame = apply_quality(joined([make_hr(n=497)]))
    assert frame["is_usable_run"].iloc[0]


def test_lengths_misaligned():
    record = make_hr()
    record["altitude"] = record["altitude"][:-2]
    assert flag(record, "lengths_misaligned")


def test_nonmonotonic_timestamps():
    record = make_hr()
    record["timestamp"][10] = record["timestamp"][9] - 5
    assert flag(record, "timestamp_nonmonotonic")


def test_repeated_timestamps_threshold():
    record = make_hr()
    record["timestamp"] = [t for t in record["timestamp"]]
    for i in range(1, 60):
        record["timestamp"][i] = record["timestamp"][0]
    assert flag(record, "timestamp_repeats")
    assert not flag(make_hr(), "timestamp_repeats")


def test_timestamp_out_of_range_either_side():
    assert flag(make_hr(start=100_000), "timestamp_out_of_range")
    assert flag(make_hr(start=2_000_000_000), "timestamp_out_of_range")


def test_gap_too_large():
    record = make_hr()
    record["timestamp"] = record["timestamp"][:250] + [t + 7200 for t in record["timestamp"][250:]]
    assert flag(record, "gap_too_large")


def test_cut_off_recording_detected_against_duration():
    record = make_hr()
    meta = make_meta(record, duration=(record["timestamp"][-1] - record["timestamp"][0]) * 3.0)
    assert flag(record, "span_short_vs_duration", meta=meta)


@pytest.mark.parametrize("value,expected", [(0, True), (150, False), (400, True)])
def test_hr_invalid_fraction_bounds(value, expected):
    record = make_hr()
    record["heart_rate"] = [value if i < 100 else v for i, v in enumerate(record["heart_rate"])]
    assert flag(record, "hr_invalid_fraction") is expected


def test_hr_invalid_at_exact_threshold_allowed():
    record = make_hr()
    record["heart_rate"] = [0 if i < 50 else v for i, v in enumerate(record["heart_rate"])]
    assert not flag(record, "hr_invalid_fraction")


def test_stuck_hr_sensor_flagged():
    assert flag(make_hr(heart_rate=[140] * 500), "hr_low_variability")


def test_gps_zero_coordinates_flagged():
    record = make_hr()
    record["latitude"] = [0.0 if i < 100 else v for i, v in enumerate(record["latitude"])]
    record["longitude"] = [0.0 if i < 100 else v for i, v in enumerate(record["longitude"])]
    assert flag(record, "gps_invalid_fraction")


def test_gps_jumps_flagged_for_runs():
    record = make_hr()
    record["latitude"] = [v + (i % 2) * 0.5 for i, v in enumerate(record["latitude"])]
    assert flag(record, "gps_jump_fraction")


def test_distance_disagreement_needs_a_value():
    record = make_hr()
    assert flag(record, "distance_disagrees", meta=make_meta(record, distance=500.0))
    assert not flag(record, "distance_disagrees", meta=make_meta(record, distance=None))


def test_run_speed_rule_applies_only_to_runs():
    assert flag(make_hr(speed_kmh=1.5), "run_speed_out_of_range")
    assert not flag(make_hr(sport="walk", speed_kmh=1.5), "run_speed_out_of_range")


def test_bike_is_not_a_usable_run():
    frame = apply_quality(joined([make_hr(sport="bike", speed_kmh=25)]))
    assert frame["is_gps_usable"].iloc[0] and not frame["is_usable_run"].iloc[0]


def test_duplicate_key_keeps_first_occurrence():
    a = make_hr()
    frame = apply_quality(joined([a, a], [make_meta(a)]))
    assert frame["qf_duplicate_key"].tolist() == [False, True]


def test_duplicate_content_keeps_lowest_id_regardless_of_file_order():
    high, low = make_hr(wid=20), make_hr(wid=10)
    frame = apply_quality(joined([high, low]))
    assert frame.set_index("id")["qf_duplicate_content"].to_dict() == {20: True, 10: False}


def test_same_content_across_athletes_flags_every_copy():
    frame = apply_quality(joined([make_hr(user=1), make_hr(user=2), make_hr(user=3, seed=5)]))
    assert frame["qf_duplicate_across_athletes"].tolist() == [True, True, False]
    assert not frame["qf_duplicate_content"].any()


def test_near_duplicate_recording_keeps_the_earlier_one():
    first = make_hr(wid=1, seed=1)
    second = make_hr(wid=2, seed=2, start=START + 30)  # same activity, different samples
    frame = apply_quality(joined([second, first]))
    assert frame.set_index("id")["qf_overlaps_earlier_workout"].to_dict() == {2: True, 1: False}


def test_small_overlap_and_other_athletes_are_not_duplicates():
    first = make_hr(wid=1, seed=1)
    end = first["timestamp"][-1]
    later = make_hr(wid=2, seed=2, start=end - 60)
    other = make_hr(user=2, wid=3, seed=3)
    frame = apply_quality(joined([first, later, other]))
    assert not frame["qf_overlaps_earlier_workout"].any()


def test_overlap_decision_ignores_later_workouts():
    a, b = make_hr(wid=1, seed=1), make_hr(wid=2, seed=2, start=START + 30)
    later = make_hr(wid=3, seed=3, start=START + 60)
    two = apply_quality(joined([a, b])).set_index("id")["qf_overlaps_earlier_workout"]
    three = apply_quality(joined([a, b, later])).set_index("id")["qf_overlaps_earlier_workout"]
    assert two.to_dict() == {k: three[k] for k in two.index}


def test_corrupt_copy_cannot_displace_a_good_one():
    bad = make_hr(wid=1, seed=1, heart_rate=[0] * 500)
    good = make_hr(wid=2, seed=2, start=START + 30)
    frame = apply_quality(joined([bad, good])).set_index("id")
    assert frame.loc[2, "is_core_usable"] and not frame.loc[1, "is_core_usable"]


def test_interval_disagreement_between_files_flagged():
    a = make_hr()
    changed = make_meta(a)
    changed["timestamp"] = changed["timestamp"][:100] + [iso_shift for iso_shift in changed["timestamp"][99:-1]]
    frame = apply_quality(joined([a], [changed]))
    assert frame["qf_timestamp_files_disagree"].iloc[0]


def quality_with_ascent(record, ascent):
    return apply_quality(joined([record], [make_meta(record, ascent=ascent)])).iloc[0]


@pytest.mark.parametrize("ascent, status", [(10.0, "present"), (None, "missing"), (0.0, "zero"), (1e9, "implausible")])
def test_meta_ascent_status(ascent, status):
    assert quality_with_ascent(make_hr(), ascent)["ascent_meta_status"] == status


def test_trace_ascent_status():
    assert quality_with_ascent(make_hr(), 10.0)["ascent_trace_status"] == "present"
    assert quality_with_ascent(make_hr(altitude=[100.0] * 500), 10.0)["ascent_trace_status"] == "flat"


def test_ascent_sources_are_kept_separate_and_never_rescaled():
    row = quality_with_ascent(make_hr(), 10.0)
    assert row["meta_ascent"] == 10.0
    assert row["ascent_meta_m_per_km"] == pytest.approx(10.0 / row["gps_path_km_nojump"])
    assert row["ascent_trace_m_per_km"] == pytest.approx(row["alt_raw_gain"] / row["gps_path_km_nojump"])


def test_primary_requires_usable_metadata_ascent():
    gentle = make_hr()
    assert quality_with_ascent(gentle, 10.0)["comparable_primary"]
    for unusable in (0.0, None, 1e9):
        row = quality_with_ascent(gentle, unusable)
        assert not row["comparable_primary"] and not row["comparable_loose"] and not row["comparable_strict"]


def test_trace_fallback_only_for_missing_or_zero_metadata():
    gentle = make_hr()
    for ascent in (0.0, None):
        row = quality_with_ascent(gentle, ascent)
        assert row["ascent_fallback_source"] == "trace" and row["comparable_primary_meta_or_trace_ascent"]
    corrupt = quality_with_ascent(gentle, 1e9)
    assert corrupt["ascent_fallback_source"] == "none" and not corrupt["comparable_primary_meta_or_trace_ascent"]
    assert quality_with_ascent(gentle, 10.0)["ascent_fallback_source"] == "meta"


def test_flat_trace_never_counts_as_flat_terrain():
    flat_trace = make_hr(altitude=[100.0] * 500)
    row = quality_with_ascent(flat_trace, 0.0)
    assert not row["comparable_primary_meta_or_trace_ascent"] and not row["comparable_primary_trace_ascent"]
    assert row["comparable_primary_none_ascent"]


def test_hilly_trace_fails_trace_tiers_but_not_meta_tier():
    hilly = make_hr(altitude=[float(i % 2) * 40 for i in range(500)])
    row = quality_with_ascent(hilly, 10.0)
    assert row["comparable_primary"] and not row["comparable_primary_trace_ascent"]


def test_ascent_sensitivity_tiers_nest():
    flat, hilly = [100.0] * 500, [float(i % 2) * 40 for i in range(500)]
    records = [make_hr(wid=1, seed=1), make_hr(wid=2, seed=2, altitude=flat),
               make_hr(wid=3, seed=3, altitude=hilly), make_hr(wid=4, seed=4)]
    meta = [make_meta(r, ascent=a) for r, a in zip(records, [10.0, 0.0, None, 400.0])]
    frame = apply_quality(joined(records, meta))
    primary, fallback, none = (frame[c] for c in (
        "comparable_primary", "comparable_primary_meta_or_trace_ascent", "comparable_primary_none_ascent"))
    assert (primary <= fallback).all() and (fallback <= none).all() and (frame["comparable_primary_trace_ascent"] <= none).all()


def test_filters_never_change_measurements_or_drop_rows():
    records = [make_hr(wid=1), make_hr(wid=2, n=10, seed=3), make_hr(wid=3, heart_rate=[0] * 500, seed=4)]
    before = joined(records)
    after = apply_quality(before)
    assert len(after) == len(before)
    for column in ("hr_mean_samples", "gps_path_km", "span_s", "meta_distance"):
        np.testing.assert_array_equal(after[column].to_numpy(dtype=float), before[column].to_numpy(dtype=float))


def test_every_exclusion_has_a_tracked_reason():
    records = [make_hr(wid=1), make_hr(wid=2, n=10, seed=3), make_hr(wid=3, heart_rate=[0] * 500, seed=4)]
    frame = apply_quality(joined(records))
    table = exclusion_table(frame)
    assert set(table["id"]) == set(frame.loc[frame["n_exclusion_reasons"] > 0, "id"])
    assert table["rule"].isin(ALL_RULES).all()
    assert table.groupby("id")["is_first_reason"].sum().eq(1).all()
    assert (table.groupby("id").size() == frame.set_index("id")["n_exclusion_reasons"][table["id"].unique()]).all()


def test_rule_thresholds_are_configurable():
    strict = QualityConfig(min_samples=1000)
    assert flag(make_hr(), "too_few_samples", cfg=strict)


def test_comparable_tiers_are_nested_on_a_mixed_population():
    records = [make_hr(wid=i, seed=i, speed_kmh=s, n=n) for i, (s, n) in enumerate(
        [(10, 500), (10, 200), (5.5, 500), (10, 250), (6.5, 500), (21, 500)])]
    frame = apply_quality(joined(records))
    loose, primary, strict = (frame[f"comparable_{t.name}"] for t in COMPARABLE_TIERS)
    assert (primary <= loose).all() and (strict <= primary).all()


def test_comparable_criteria_each_exclude():
    base = make_hr()
    assert apply_quality(joined([base]))["comparable_primary"].iloc[0]
    assert not apply_quality(joined([base], [make_meta(base, ascent=None)]))["comparable_primary"].iloc[0]
    assert not apply_quality(joined([base], [make_meta(base, ascent=0.0)]))["comparable_primary"].iloc[0]
    assert not apply_quality(joined([base], [make_meta(base, ascent=5000.0)]))["comparable_primary"].iloc[0]
    assert not apply_quality(joined([make_hr(n=120)]))["comparable_primary"].iloc[0]
    assert not apply_quality(joined([make_hr(speed_kmh=4.0)]))["comparable_primary"].iloc[0]


def test_config_is_immutable():
    with pytest.raises(dataclasses.FrozenInstanceError):
        QualityConfig().min_samples = 1
