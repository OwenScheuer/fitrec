"""Join HR workouts to metadata on (userId, id), keeping every HR row."""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["userId", "id"]
META_COLUMNS = [
    "sport", "gender", "url", "meta_n_timestamp", "meta_ts_first", "meta_ts_last",
    "meta_ts_delta_hash", "meta_ts_parse_failures", "duration", "distance", "ascent", "descent",
    "calories", "hydration", "weather_json", "weather_type", "weather_temperature",
    "weather_humidity", "weather_wind_speed", "weather_wind_direction",
]
RENAME = {
    "sport": "meta_sport", "gender": "meta_gender", "url": "meta_url", "duration": "meta_duration",
    "distance": "meta_distance", "ascent": "meta_ascent", "descent": "meta_descent",
    "calories": "meta_calories", "hydration": "meta_hydration",
}


def join_hr_meta(hr: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Left join. Row count and order of `hr` are preserved.

    A repeated metadata key resolves to its first occurrence in the file, and
    the number of occurrences is kept in `meta_key_count`. Metadata fields are
    prefixed so they can't be confused with HR fields.
    """
    counts = meta.groupby(KEY, dropna=False).size().rename("meta_key_count").reset_index()
    first = meta.drop_duplicates(KEY, keep="first")[KEY + META_COLUMNS + ["source_line"]].rename(
        columns={**RENAME, "source_line": "meta_source_line"}
    )
    first = first.merge(counts, on=KEY, how="left", validate="1:1")
    merged = hr.merge(first, on=KEY, how="left", validate="m:1", indicator="_merge")
    merged["has_meta"] = merged.pop("_merge").eq("both")
    merged["meta_key_count"] = merged["meta_key_count"].fillna(0).astype("int64")
    if len(merged) != len(hr):
        raise AssertionError(f"join changed the row count: {len(hr)} -> {len(merged)}")
    return add_cross_checks(merged)


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    out = numerator / denominator.where(denominator > 0)
    return out.replace([np.inf, -np.inf], np.nan)


def add_cross_checks(df: pd.DataFrame) -> pd.DataFrame:
    """Add HR-versus-metadata comparisons. Measurements are left untouched."""
    df = df.copy()
    df["sport_agrees"] = df["sport"].eq(df["meta_sport"])
    df["gender_agrees"] = df["gender"].eq(df["meta_gender"])
    df["n_timestamp_agrees"] = df["n_timestamp"].eq(df["meta_n_timestamp"])
    df["ts_intervals_agree"] = df["ts_delta_hash"].eq(df["meta_ts_delta_hash"])
    df["meta_minus_hr_start_s"] = df["meta_ts_first"].astype("Float64") - df["ts_first"].astype("Float64")
    # Inferred true UTC start; docs/assumptions.md and the report give the evidence.
    df["start_ts_utc"] = df["meta_ts_first"]
    df["span_to_duration"] = _ratio(df["span_s"], df["meta_duration"])
    df["meta_distance_to_gps"] = _ratio(df["meta_distance"], df["gps_path_km_nojump"])
    df["speed_integral_to_gps"] = _ratio(df["speed_field_integral_per_hour"], df["gps_path_km_nojump"])
    return df
