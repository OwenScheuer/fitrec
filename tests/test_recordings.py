import numpy as np
import pandas as pd
import pytest

from conftest import START, make_hr
from fitrec.recordings import annotate, classify, compare_recordings, recording_pairs, stream_hashes, strict_violations


def shifted(record, hr_offset=0.0, lat_offset=0.0, time_offset=0, **changes):
    out = dict(record)
    out["heart_rate"] = [v + hr_offset for v in record["heart_rate"]]
    out["latitude"] = [v + lat_offset for v in record["latitude"]]
    out["timestamp"] = [t + time_offset for t in record["timestamp"]]
    out.update(changes)
    return out


def test_identical_recordings_compare_as_identical():
    a = make_hr()
    assert compare_recordings(a, a) == (1.0, 0.0, 0.0)


def test_comparison_aligns_in_time_rather_than_by_index():
    a = make_hr(seed=1)
    resampled = {k: v[::2] for k, v in a.items() if isinstance(v, list)}
    overlap, track_m, hr_mad = compare_recordings(a, resampled)
    assert overlap == pytest.approx(1.0, abs=0.02) and track_m < 5 and hr_mad < 3


def test_no_time_overlap_gives_no_comparison():
    a = make_hr()
    overlap, track_m, hr_mad = compare_recordings(a, shifted(a, time_offset=10_000))
    assert overlap == 0 and np.isnan(track_m) and np.isnan(hr_mad)


def relation(a, b, **sources):
    overlap, track_m, hr_mad = compare_recordings(a, b)
    row = {"overlap": overlap, "track_m": track_m, "hr_mad_bpm": hr_mad,
           "same_content": False, "same_hr_stream": False, "same_gps_stream": False, **sources}
    return classify(pd.DataFrame([row])).iloc[0]


def test_relations():
    a = make_hr()
    assert relation(a, shifted(a, hr_offset=1.0)) == "near_identical"
    assert relation(a, shifted(a, hr_offset=15.0)) == "together"
    assert relation(a, shifted(a, lat_offset=0.01)) == "colocated"  # about 1.1 km apart
    assert relation(a, shifted(a, lat_offset=0.01), same_hr_stream=True) == "identical"


def write_sequences(directory, records):
    directory.mkdir(parents=True, exist_ok=True)
    columns = ["userId", "id", "timestamp", "heart_rate", "latitude", "longitude"]
    pd.DataFrame([{k: r[k] for k in columns} for r in records]).to_parquet(directory / "part-00000.parquet")


def workout_frame(records):
    return pd.DataFrame({
        "userId": [r["userId"] for r in records], "id": [r["id"] for r in records],
        "start_ts_utc": [r["timestamp"][0] for r in records],
        "gps_lat_first": [r["latitude"][0] for r in records], "gps_lon_first": [r["longitude"][0] for r in records],
        "seq_fingerprint": [f"fp{r['id']}" for r in records],
        "is_usable_run": True, "eligible": True,
    })


def test_stream_hashes_ignore_timestamps_and_skip_constant_heart_rate(tmp_path):
    a = make_hr(user=1, wid=1)
    later = shifted(a, time_offset=86_400, userId=2, id=2)
    flat = make_hr(user=3, wid=3, heart_rate=[120] * 500)
    write_sequences(tmp_path / "seq", [a, later, flat])
    hashes = stream_hashes(tmp_path / "seq").set_index("id")
    assert hashes.loc[1, "hr_hash"] == hashes.loc[2, "hr_hash"] and hashes.loc[1, "gps_hash"] == hashes.loc[2, "gps_hash"]
    assert pd.isna(hashes.loc[3, "hr_hash"])


@pytest.fixture
def audit_records():
    base = make_hr(user=1, wid=1)
    return [
        base,
        shifted(base, hr_offset=1.0, lat_offset=0.00005, userId=2, id=2),          # near-identical: ~6 m, 1 bpm
        shifted(base, hr_offset=15.0, lat_offset=0.0002, userId=3, id=3),          # together: ~22 m, 15 bpm
        shifted(base, time_offset=30 * 86_400, lat_offset=1.0, userId=4, id=4),     # same HR stream, elsewhere, later
        make_hr(user=5, wid=5, start=START + 90 * 86_400, seed=9),                  # unrelated
    ]


def test_recording_pairs_find_every_kind_of_match(tmp_path, audit_records):
    write_sequences(tmp_path / "seq", audit_records)
    pairs = recording_pairs(workout_frame(audit_records), tmp_path / "seq")
    found = {(a, b): rel for a, b, rel in pairs[["user_a", "user_b", "relation"]].itertuples(index=False)}
    assert found[(1, 2)] == "near_identical"
    assert found[(1, 3)] == "together"
    assert found[(1, 4)] == "identical"
    assert not any(5 in key for key in found)
    exact_track = shifted(audit_records[0], hr_offset=15.0, userId=6, id=6)  # bit-identical GPS is a copy
    write_sequences(tmp_path / "seq2", [audit_records[0], exact_track])
    pairs = recording_pairs(workout_frame([audit_records[0], exact_track]), tmp_path / "seq2")
    assert pairs["relation"].tolist() == ["identical"] and pairs["same_gps_stream"].all()


def test_strict_violation_detected_only_for_identical_or_near_identical(tmp_path, audit_records):
    write_sequences(tmp_path / "seq", audit_records)
    df = workout_frame(audit_records)
    pairs = recording_pairs(df, tmp_path / "seq")
    accounts = pd.DataFrame({"userId": [1, 2, 3, 4, 5], "link_group": [1, 2, 3, 4, 5],
                             "split": ["train", "test", "test", "train", "train"], "cv_fold": [0, -1, -1, 0, 1]})
    bad = strict_violations(annotate(pairs, df, accounts))
    assert set(zip(bad["user_a"], bad["user_b"])) == {(1, 2)}
    accounts.loc[accounts["userId"].eq(4), "cv_fold"] = 1
    bad = strict_violations(annotate(pairs, df, accounts))
    assert set(zip(bad["user_a"], bad["user_b"])) == {(1, 2), (1, 4)}
