"""Audit the split for identical or near-identical recordings held by different accounts.

Candidate pairs come from three sources, independent of the linkage threshold:
workouts with co-located starts, identical full content, and identical heart-rate
or GPS streams (which also catch copies whose timestamps or other fields differ).
Each pair is compared sample by sample after time alignment and given a relation:

  identical       same full content, or same HR or GPS stream
  near_identical  nearly the same track and heart rate
  together        nearly the same track, different heart rate (side by side)
  colocated       a shared start only

Identical and near-identical pairs must never cross the test boundary or two
folds; the pipeline stops if they do. Together and colocated pairs may cross,
and are counted in the report.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from .config import LinkConfig, RecordingAuditConfig
from .sequences import haversine_km
from .splits import colocated_workout_pairs

PAIR_KEYS = ["user_a", "id_a", "user_b", "id_b"]
STRICT_RELATIONS = ("identical", "near_identical")


def _list_hashes(column, keep) -> list:
    """Hash of each list in an Arrow list column, or None where `keep` is False."""
    offsets = column.offsets.to_numpy()
    values = column.values.to_numpy(zero_copy_only=False)
    return [
        hashlib.blake2b(values[offsets[i]:offsets[i + 1]].tobytes(), digest_size=12).hexdigest() if keep[i] else None
        for i in range(len(offsets) - 1)
    ]


def stream_hashes(sequence_dir: Path, cfg: RecordingAuditConfig | None = None) -> pd.DataFrame:
    """Per workout: hash of the HR stream and of the GPS track, ignoring timestamps.

    Streams too uninformative to identify a recording (HR with few distinct values,
    a GPS track that never moves) get no hash, so they can't match trivially.
    """
    cfg = cfg or RecordingAuditConfig()
    table = ds.dataset(sequence_dir).to_table(columns=["userId", "id", "heart_rate", "latitude", "longitude"])
    hr = table.column("heart_rate").combine_chunks()
    lat = table.column("latitude").combine_chunks()
    lon = table.column("longitude").combine_chunks()
    hr_off, hr_val = hr.offsets.to_numpy(), hr.values.to_numpy(zero_copy_only=False)
    hr_keep = [len(np.unique(hr_val[hr_off[i]:hr_off[i + 1]])) >= cfg.min_distinct_hr for i in range(len(hr_off) - 1)]
    lat_off, lat_val = lat.offsets.to_numpy(), lat.values.to_numpy(zero_copy_only=False)
    lon_val = lon.values.to_numpy(zero_copy_only=False)
    gps_keep = [
        lat_off[i + 1] > lat_off[i] and np.ptp(lat_val[lat_off[i]:lat_off[i + 1]]) + np.ptp(lon_val[lat_off[i]:lat_off[i + 1]]) > 0
        for i in range(len(lat_off) - 1)
    ]
    lat_hash, lon_hash = _list_hashes(lat, gps_keep), _list_hashes(lon, gps_keep)
    return pd.DataFrame({
        "userId": table.column("userId").to_numpy(), "id": table.column("id").to_numpy(),
        "hr_hash": _list_hashes(hr, hr_keep),
        "gps_hash": [None if a is None else a + b for a, b in zip(lat_hash, lon_hash)],
    })


def shared_value_pairs(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Workout pairs by different accounts sharing a non-null value of `column`."""
    known = frame.dropna(subset=[column])
    shared = known.groupby(column)["userId"].transform("nunique") > 1
    rows = []
    for _, group in known[shared].groupby(column):
        members = group[["userId", "id"]].sort_values(["userId", "id"]).to_numpy()
        rows += [(*members[i], *members[j]) for i in range(len(members)) for j in range(i + 1, len(members))
                 if members[i][0] != members[j][0]]
    return pd.DataFrame(rows, columns=PAIR_KEYS)


def compare_recordings(a: dict, b: dict) -> tuple[float, float, float]:
    """(overlap, median track distance in m, mean absolute HR difference) after time alignment.

    `a` and `b` hold timestamp, heart_rate, latitude, and longitude arrays. B is
    interpolated onto A's timestamps over the shared time range. Overlap is that
    range as a share of the shorter recording. NaN where nothing overlaps.
    """
    ta, tb = np.asarray(a["timestamp"], float), np.asarray(b["timestamp"], float)
    if ta.size < 2 or tb.size < 2:
        return 0.0, np.nan, np.nan
    start, end = max(ta[0], tb[0]), min(ta[-1], tb[-1])
    shorter = min(ta[-1] - ta[0], tb[-1] - tb[0])
    inside = (ta >= start) & (ta <= end)
    if end <= start or shorter <= 0 or not inside.any():
        return 0.0, np.nan, np.nan
    t = ta[inside]
    distance_m = 1000 * haversine_km(
        np.asarray(a["latitude"], float)[inside], np.asarray(a["longitude"], float)[inside],
        np.interp(t, tb, np.asarray(b["latitude"], float)), np.interp(t, tb, np.asarray(b["longitude"], float)),
    )
    hr_diff = np.abs(np.asarray(a["heart_rate"], float)[inside] - np.interp(t, tb, np.asarray(b["heart_rate"], float)))
    return (end - start) / shorter, float(np.nanmedian(distance_m)), float(np.nanmean(hr_diff))


def classify(pairs: pd.DataFrame, cfg: RecordingAuditConfig | None = None) -> pd.Series:
    cfg = cfg or RecordingAuditConfig()
    near = (
        (pairs["overlap"] >= cfg.near_identical_min_overlap)
        & (pairs["track_m"] <= cfg.near_identical_max_track_m)
        & (pairs["hr_mad_bpm"] <= cfg.near_identical_max_hr_mad_bpm)
    )
    together = (pairs["overlap"] >= cfg.together_min_overlap) & (pairs["track_m"] <= cfg.together_max_track_m)
    identical = pairs["same_content"] | pairs["same_hr_stream"] | pairs["same_gps_stream"]
    relation = np.select([identical, near, together], ["identical", "near_identical", "together"], "colocated")
    return pd.Series(relation, index=pairs.index, dtype="string")


def recording_pairs(
    df: pd.DataFrame, sequence_dir: Path,
    link_cfg: LinkConfig | None = None, cfg: RecordingAuditConfig | None = None,
) -> pd.DataFrame:
    """Every candidate cross-account workout pair, its evidence, comparison, and relation."""
    cfg = cfg or RecordingAuditConfig()
    hashes = stream_hashes(sequence_dir, cfg).merge(df[["userId", "id", "seq_fingerprint"]], on=["userId", "id"])
    sources = {
        "colocated_start": colocated_workout_pairs(df, link_cfg),
        "same_content": shared_value_pairs(hashes, "seq_fingerprint"),
        "same_hr_stream": shared_value_pairs(hashes, "hr_hash"),
        "same_gps_stream": shared_value_pairs(hashes, "gps_hash"),
    }
    found = pd.concat([p.assign(source=name) for name, p in sources.items()], ignore_index=True)
    pairs = found[PAIR_KEYS].drop_duplicates().sort_values(PAIR_KEYS, ignore_index=True)
    for name in sources:
        hit = found.loc[found["source"].eq(name), PAIR_KEYS].assign(**{name: True})
        pairs = pairs.merge(hit.drop_duplicates(), on=PAIR_KEYS, how="left")
        pairs[name] = pairs[name].astype("boolean").fillna(False).astype(bool)

    ids = np.unique(np.r_[pairs["id_a"], pairs["id_b"]]) if len(pairs) else np.empty(0, dtype=np.int64)
    columns = ["userId", "id", "timestamp", "heart_rate", "latitude", "longitude"]
    seqs = ds.dataset(sequence_dir).to_table(columns=columns, filter=ds.field("id").isin(ids)).to_pylist()
    by_key = {(s["userId"], s["id"]): s for s in seqs}
    compared = [
        compare_recordings(by_key[(ua, ia)], by_key[(ub, ib)])
        for ua, ia, ub, ib in pairs[PAIR_KEYS].itertuples(index=False)
    ]
    metrics = pd.DataFrame(compared, index=pairs.index, columns=["overlap", "track_m", "hr_mad_bpm"], dtype="float64")
    pairs[metrics.columns] = metrics
    pairs["relation"] = classify(pairs, cfg)
    return pairs


def annotate(pairs: pd.DataFrame, df: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    """Add each side's group, split, fold, and usability, and whether the pair crosses."""
    side = accounts[["userId", "link_group", "split", "cv_fold"]]
    flags = df[["userId", "id", "is_usable_run", "eligible"]]
    out = pairs
    for s in ("a", "b"):
        out = out.merge(
            side.rename(columns={"userId": f"user_{s}", "link_group": f"group_{s}", "split": f"split_{s}", "cv_fold": f"fold_{s}"}),
            on=f"user_{s}", how="left", validate="many_to_one",
        ).merge(
            flags.rename(columns={"userId": f"user_{s}", "id": f"id_{s}", "is_usable_run": f"usable_{s}", "eligible": f"eligible_{s}"}),
            on=[f"user_{s}", f"id_{s}"], how="left", validate="many_to_one",
        )
    out["same_group"] = out["group_a"].eq(out["group_b"])
    out["crosses_test"] = out["split_a"].ne(out["split_b"])
    out["crosses_folds"] = out["split_a"].eq("train") & out["split_b"].eq("train") & out["fold_a"].ne(out["fold_b"])
    return out


def strict_violations(annotated: pd.DataFrame) -> pd.DataFrame:
    """Identical or near-identical pairs that cross the test boundary or two folds."""
    crosses = annotated["crosses_test"] | annotated["crosses_folds"]
    return annotated[annotated["relation"].isin(STRICT_RELATIONS) & crosses]
