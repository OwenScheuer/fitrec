"""Per-workout measurements computed from one raw record.

Pure functions, no I/O. Each result uses only that workout's own samples, so
nothing here can leak information between workouts. Sampling is irregular, so
all rates use the observed timestamp differences.

Units: `distance` and `speed` in the raw files are undocumented. Column names
here reflect what was computed, e.g. `gps_path_km` is a haversine path in km.
The raw fields keep their source names and are tested in the report.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np

from .config import CoverageConfig, QualityConfig

EARTH_RADIUS_KM = 6371.0088
SEQUENCE_FIELDS = ("timestamp", "heart_rate", "latitude", "longitude", "altitude", "speed")
REQUIRED_ALIGNED_FIELDS = ("timestamp", "heart_rate", "latitude", "longitude", "altitude")
META_SCALARS = ("duration", "distance", "ascent", "descent", "calories", "hydration")


def to_float_array(values) -> np.ndarray | None:
    """List to float64 array; None if absent. Non-numeric elements become NaN."""
    if not isinstance(values, (list, tuple)):
        return None
    try:
        return np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        out = np.full(len(values), np.nan)
        for i, value in enumerate(values):
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                out[i] = value
        return out


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def delta_hash(epochs: np.ndarray) -> str:
    """Hash of inter-sample intervals: equal for sequences differing by a constant offset."""
    return hashlib.blake2b(np.diff(epochs.astype(np.int64)).tobytes(), digest_size=8).hexdigest()


def timestamp_stats(ts: np.ndarray | None) -> dict:
    out = {
        "ts_first": None, "ts_last": None, "ts_min": None, "ts_max": None,
        "span_s": None, "n_dt_zero": None, "n_dt_negative": None,
        "dt_median_s": None, "dt_p95_s": None, "dt_max_s": None,
        "n_ts_nonfinite": None, "ts_delta_hash": None,
    }
    if ts is None or ts.size == 0:
        return out
    finite = np.isfinite(ts)
    out["n_ts_nonfinite"] = int((~finite).sum())
    if not finite.all():
        return out
    out.update(
        ts_first=int(ts[0]), ts_last=int(ts[-1]), ts_min=int(ts.min()), ts_max=int(ts.max()),
        span_s=float(ts[-1] - ts[0]), ts_delta_hash=delta_hash(ts),
    )
    if ts.size >= 2:
        diffs = np.diff(ts)
        out.update(
            n_dt_zero=int((diffs == 0).sum()), n_dt_negative=int((diffs < 0).sum()),
            dt_median_s=float(np.median(diffs)), dt_p95_s=float(np.percentile(diffs, 95)),
            dt_max_s=float(diffs.max()),
        )
    return out


def heart_rate_stats(hr: np.ndarray | None, ts: np.ndarray | None, cfg: QualityConfig) -> dict:
    out = {
        "hr_n_nonfinite": None, "hr_n_zero": None, "hr_n_below_min": None, "hr_n_above_max": None,
        "hr_invalid_fraction": None, "hr_min": None, "hr_max": None, "hr_mean_samples": None,
        "hr_mean_time_weighted": None, "hr_n_unique": None, "hr_n_noninteger": None,
    }
    if hr is None or hr.size == 0:
        return out
    finite = np.isfinite(hr)
    below = finite & (hr < cfg.hr_min_bpm)
    above = finite & (hr > cfg.hr_max_bpm)
    valid = finite & ~below & ~above
    out.update(
        hr_n_nonfinite=int((~finite).sum()), hr_n_zero=int((hr == 0).sum()),
        hr_n_below_min=int(below.sum()), hr_n_above_max=int(above.sum()),
        hr_invalid_fraction=float(1 - valid.mean()),
        hr_n_noninteger=int((finite & (hr != np.round(hr))).sum()),
    )
    if not valid.any():
        return out
    good = hr[valid]
    out.update(
        hr_min=float(good.min()), hr_max=float(good.max()), hr_mean_samples=float(good.mean()),
        hr_n_unique=int(np.unique(good).size),
    )
    if ts is not None and ts.size == hr.size and ts.size >= 2:
        diffs = np.diff(ts)
        use = valid[:-1] & valid[1:] & (diffs > 0) & np.isfinite(diffs)
        if use.any():
            out["hr_mean_time_weighted"] = float(
                np.sum((hr[:-1][use] + hr[1:][use]) / 2 * diffs[use]) / diffs[use].sum()
            )
    return out


def binned_speed_cv(
    elapsed_s: np.ndarray, distance_km: np.ndarray, seconds: np.ndarray, cov: CoverageConfig
) -> float | None:
    """Coefficient of variation of speed in fixed elapsed-time bins, after a warm-up.

    Bins hold time-weighted totals, which absorbs the irregular sampling. The
    warm-up skip uses elapsed time only. Returns None with under 5 adequate bins.
    """
    keep = elapsed_s >= cov.warmup_exclude_s
    if not keep.any():
        return None
    bins = (elapsed_s[keep] // cov.speed_bin_s).astype(np.int64)
    bins = bins - bins.min()
    total_km = np.bincount(bins, weights=distance_km[keep])
    total_s = np.bincount(bins, weights=seconds[keep])
    ok = total_s >= cov.speed_bin_s / 2
    if ok.sum() < 5:
        return None
    speeds = total_km[ok] / total_s[ok] * 3600
    mean = speeds.mean()
    return float(speeds.std() / mean) if mean > 0 else None


def gps_stats(lat, lon, ts, sport: str, cfg: QualityConfig, cov: CoverageConfig) -> dict:
    out = {
        "gps_n_invalid": None, "gps_n_zero_zero": None, "gps_invalid_fraction": None,
        "gps_n_segments": None, "gps_n_jump_segments": None, "gps_jump_fraction": None,
        "gps_path_km": None, "gps_path_km_nojump": None, "gps_speed_overall_kmh": None,
        "gps_speed_moving_kmh": None, "gps_moving_s": None, "pause_fraction": None,
        "gps_speed_cv": None, "gps_lat_first": None, "gps_lon_first": None,
    }
    if lat is None or lon is None or lat.size == 0 or lat.size != lon.size:
        return out
    zero = (lat == 0) & (lon == 0)
    valid = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180) & ~zero
    out.update(
        gps_n_invalid=int((~valid).sum()), gps_n_zero_zero=int(zero.sum()),
        gps_invalid_fraction=float(1 - valid.mean()),
    )
    if valid.any():
        first = int(np.argmax(valid))
        out.update(gps_lat_first=float(lat[first]), gps_lon_first=float(lon[first]))
    if ts is None or ts.size != lat.size or ts.size < 2 or not np.isfinite(ts).all():
        return out
    diffs = np.diff(ts)
    use = valid[:-1] & valid[1:] & (diffs > 0)
    out["gps_n_segments"] = int(use.sum())
    if not use.any():
        return out
    idx = np.flatnonzero(use)
    km = haversine_km(lat[idx], lon[idx], lat[idx + 1], lon[idx + 1])
    seconds = diffs[idx]
    kmh = km / seconds * 3600
    limit = cfg.jump_speed_kmh.get(sport, cfg.jump_speed_kmh["default"])
    jump = kmh > limit
    # Sequences are capped at about 500 samples, so intervals grow with duration.
    # A fixed limit alone would mark most of a long workout as paused.
    pause_dt = max(cov.pause_dt_s, cov.pause_dt_median_multiple * float(np.median(seconds)))
    moving = ~jump & (seconds <= pause_dt) & (kmh >= cov.pause_speed_kmh)
    span = float(ts[-1] - ts[0])
    path_nojump = float(km[~jump].sum())
    moving_s = float(seconds[moving].sum())
    out.update(
        gps_n_jump_segments=int(jump.sum()), gps_jump_fraction=float(jump.mean()),
        gps_path_km=float(km.sum()), gps_path_km_nojump=path_nojump, gps_moving_s=moving_s,
    )
    if span > 0:
        out["gps_speed_overall_kmh"] = path_nojump / span * 3600
        out["pause_fraction"] = float(np.clip(1 - moving_s / span, 0, 1))
    if moving_s > 0:
        out["gps_speed_moving_kmh"] = float(km[moving].sum()) / moving_s * 3600
        out["gps_speed_cv"] = binned_speed_cv(
            (ts[idx] - ts[0])[moving], km[moving], seconds[moving], cov
        )
    return out


def altitude_stats(alt: np.ndarray | None, cfg: QualityConfig) -> dict:
    out = {
        "alt_n_invalid": None, "alt_invalid_fraction": None, "alt_min": None, "alt_max": None,
        "alt_raw_gain": None, "alt_net": None,
    }
    if alt is None or alt.size == 0:
        return out
    valid = np.isfinite(alt) & (alt >= cfg.altitude_min_m) & (alt <= cfg.altitude_max_m)
    out.update(alt_n_invalid=int((~valid).sum()), alt_invalid_fraction=float(1 - valid.mean()))
    if valid.any():
        good = alt[valid]
        out.update(
            alt_min=float(good.min()), alt_max=float(good.max()), alt_net=float(good[-1] - good[0]),
            alt_raw_gain=float(np.clip(np.diff(good), 0, None).sum()),
        )
    return out


def speed_field_stats(speed: np.ndarray | None, ts: np.ndarray | None) -> dict:
    """Stats on the raw `speed` field, whose unit is undocumented.

    `speed_field_integral_per_hour` integrates speed over hours. It equals the
    distance in km only if speed is in km/h; the report tests that hypothesis.
    """
    out = {
        "speed_n_nonfinite": None, "speed_n_negative": None, "speed_field_min": None,
        "speed_field_max": None, "speed_field_mean_samples": None,
        "speed_field_integral_per_hour": None,
    }
    if speed is None or speed.size == 0:
        return out
    finite = np.isfinite(speed)
    out.update(speed_n_nonfinite=int((~finite).sum()), speed_n_negative=int((speed[finite] < 0).sum()))
    if finite.any():
        out.update(
            speed_field_min=float(speed[finite].min()), speed_field_max=float(speed[finite].max()),
            speed_field_mean_samples=float(speed[finite].mean()),
        )
    if ts is not None and ts.size == speed.size and ts.size >= 2:
        diffs = np.diff(ts)
        use = finite[:-1] & finite[1:] & (diffs > 0)
        if use.any():
            out["speed_field_integral_per_hour"] = float(
                np.sum((speed[:-1][use] + speed[1:][use]) / 2 * diffs[use]) / 3600
            )
    return out


def content_fingerprint(arrays: dict) -> str:
    """Hash of the raw measurements, used to detect re-uploads under another id."""
    digest = hashlib.blake2b(digest_size=16)
    for name in ("timestamp", "heart_rate", "latitude", "longitude", "altitude"):
        value = arrays.get(name)
        digest.update(name.encode())
        if value is not None:
            digest.update(value.tobytes())
    return digest.hexdigest()


def summarize_hr_record(record: dict, cfg: QualityConfig, cov: CoverageConfig) -> tuple[dict, dict]:
    """Return (summary row, float arrays) for one HR record."""
    arrays = {name: to_float_array(record.get(name)) for name in SEQUENCE_FIELDS}
    lengths = {name: (None if a is None else int(a.size)) for name, a in arrays.items()}
    required = [lengths[name] for name in REQUIRED_ALIGNED_FIELDS]
    sport = record.get("sport")
    ts = arrays["timestamp"]
    row = {
        "userId": record.get("userId"),
        "id": record.get("id"),
        "sport": sport,
        "gender": record.get("gender"),
        "has_speed": arrays["speed"] is not None,
        "lengths_aligned": None not in required and len(set(required)) == 1,
        "speed_length_aligned": lengths["speed"] is None or lengths["speed"] == lengths["timestamp"],
        "seq_fingerprint": content_fingerprint(arrays),
        "extra_keys": ",".join(sorted(set(record) - set(HR_KNOWN_KEYS))) or None,
    }
    row.update({f"n_{name}": n for name, n in lengths.items()})
    row.update(timestamp_stats(ts))
    row.update(heart_rate_stats(arrays["heart_rate"], ts, cfg))
    row.update(gps_stats(arrays["latitude"], arrays["longitude"], ts, sport, cfg, cov))
    row.update(altitude_stats(arrays["altitude"], cfg))
    row.update(speed_field_stats(arrays["speed"], ts))
    return row, arrays


HR_KNOWN_KEYS = SEQUENCE_FIELDS + ("userId", "id", "sport", "gender", "url")
META_KNOWN_KEYS = META_SCALARS + ("userId", "id", "sport", "gender", "url", "timestamp", "weather")


def iso_to_epochs(values: list) -> tuple[np.ndarray, int]:
    """Parse ISO-8601 strings to float epochs, as written and ignoring any label's truth.

    Returns (epochs, n_failures); failed elements are NaN.
    """
    epochs = np.full(len(values), np.nan)
    failures = 0
    utc = dt.timezone.utc
    for i, value in enumerate(values):
        try:
            parsed = dt.datetime.fromisoformat(value)
            epochs[i] = (parsed if parsed.tzinfo else parsed.replace(tzinfo=utc)).timestamp()
        except (TypeError, ValueError):
            failures += 1
    return epochs, failures


def summarize_meta_record(record: dict) -> dict:
    """Scalar metadata plus a timestamp digest; the sequence itself isn't retained here."""
    values = record.get("timestamp")
    row = {
        "userId": record.get("userId"),
        "id": record.get("id"),
        "sport": record.get("sport"),
        "gender": record.get("gender"),
        "url": record.get("url"),
        "meta_n_timestamp": None, "meta_ts_first": None, "meta_ts_last": None,
        "meta_ts_delta_hash": None, "meta_ts_parse_failures": None,
    }
    for name in META_SCALARS:
        value = record.get(name)
        row[name] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    weather = record.get("weather")
    row["weather_json"] = json.dumps(weather, sort_keys=True) if weather is not None else None
    weather_dict = weather if isinstance(weather, dict) else {}
    for key in ("type", "temperature", "humidity", "wind_speed", "wind_direction"):
        value = weather_dict.get(key)
        row[f"weather_{key}"] = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None
    if isinstance(values, list):
        epochs, failures = iso_to_epochs(values)
        row.update(meta_n_timestamp=len(values), meta_ts_parse_failures=failures)
        if values and failures == 0:
            row.update(
                meta_ts_first=int(epochs[0]), meta_ts_last=int(epochs[-1]),
                meta_ts_delta_hash=delta_hash(epochs),
            )
    row["extra_keys"] = ",".join(sorted(set(record) - set(META_KNOWN_KEYS))) or None
    return row
