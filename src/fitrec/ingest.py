"""Stream the raw gzip files into Parquet without loading them into memory."""

from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .config import CoverageConfig, Paths, QualityConfig
from .parsing import RecordParseError, bounded_map, iter_line_chunks, parse_record
from .sequences import summarize_hr_record, summarize_meta_record

COMPRESSION = "zstd"
_S, _I, _F, _B = pa.string(), pa.int64(), pa.float64(), pa.bool_()


def _schema(**columns) -> pa.Schema:
    return pa.schema(list(columns.items()))


META_SCHEMA = _schema(
    source_line=_I, userId=_I, id=_I, sport=_S, gender=_S, url=_S,
    meta_n_timestamp=_I, meta_ts_first=_I, meta_ts_last=_I, meta_ts_delta_hash=_S,
    meta_ts_parse_failures=_I, duration=_F, distance=_F, ascent=_F, descent=_F, calories=_F,
    hydration=_F, weather_json=_S, weather_type=_F, weather_temperature=_F, weather_humidity=_F,
    weather_wind_speed=_F, weather_wind_direction=_F, extra_keys=_S,
)

HR_SUMMARY_SCHEMA = _schema(
    source_line=_I, seq_shard=_S, userId=_I, id=_I, sport=_S, gender=_S, has_speed=_B,
    lengths_aligned=_B, speed_length_aligned=_B, seq_fingerprint=_S, extra_keys=_S,
    n_timestamp=_I, n_heart_rate=_I, n_latitude=_I, n_longitude=_I, n_altitude=_I, n_speed=_I,
    ts_first=_I, ts_last=_I, ts_min=_I, ts_max=_I, span_s=_F, n_dt_zero=_I, n_dt_negative=_I,
    dt_median_s=_F, dt_p95_s=_F, dt_max_s=_F, n_ts_nonfinite=_I, ts_delta_hash=_S,
    hr_n_nonfinite=_I, hr_n_zero=_I, hr_n_below_min=_I, hr_n_above_max=_I, hr_invalid_fraction=_F,
    hr_min=_F, hr_max=_F, hr_mean_samples=_F, hr_mean_time_weighted=_F, hr_n_unique=_I,
    hr_n_noninteger=_I, gps_n_invalid=_I, gps_n_zero_zero=_I, gps_invalid_fraction=_F,
    gps_n_segments=_I, gps_n_jump_segments=_I, gps_jump_fraction=_F, gps_path_km=_F,
    gps_path_km_nojump=_F, gps_speed_overall_kmh=_F, gps_speed_moving_kmh=_F, gps_moving_s=_F,
    pause_fraction=_F, gps_speed_cv=_F, gps_lat_first=_F, gps_lon_first=_F, alt_n_invalid=_I,
    alt_invalid_fraction=_F, alt_min=_F, alt_max=_F, alt_raw_gain=_F, alt_net=_F,
    speed_n_nonfinite=_I, speed_n_negative=_I, speed_field_min=_F, speed_field_max=_F,
    speed_field_mean_samples=_F, speed_field_integral_per_hour=_F,
)

# Raw measurements, stored exactly as parsed. A missing channel is null, not empty.
SEQUENCE_SCHEMA = _schema(
    userId=_I, id=_I, source_line=_I, sport=_S, gender=_S, url=_S,
    timestamp=pa.list_(_I), heart_rate=pa.list_(_F), latitude=pa.list_(_F),
    longitude=pa.list_(_F), altitude=pa.list_(_F), speed=pa.list_(_F),
)
PARSE_ERROR_SCHEMA = _schema(source_file=_S, source_line=_I, error=_S)


def _parse_lines(first_line: int, lines: list[str]):
    """Yield (line_number, record); a None record carries a parse error instead."""
    for offset, line in enumerate(lines):
        try:
            yield first_line + offset, parse_record(line), None
        except RecordParseError as exc:
            yield first_line + offset, None, str(exc)


def process_meta_chunk(first_line: int, lines: list[str]):
    rows, errors, keys = [], [], Counter()
    for line_number, record, error in _parse_lines(first_line, lines):
        if record is None:
            errors.append((line_number, error))
            continue
        keys.update(record.keys())
        rows.append({"source_line": line_number, **summarize_meta_record(record)})
    return rows, errors, keys


def process_hr_chunk(
    chunk_index: int, first_line: int, lines: list[str], shard_dir: str,
    cfg: QualityConfig, cov: CoverageConfig,
):
    """Summarize one chunk and write its raw sequences as a Parquet shard."""
    rows, errors, keys = [], [], Counter()
    sequence_rows = []
    shard = f"part-{chunk_index:05d}.parquet"
    for line_number, record, error in _parse_lines(first_line, lines):
        if record is None:
            errors.append((line_number, error))
            continue
        keys.update(record.keys())
        summary, _ = summarize_hr_record(record, cfg, cov)
        rows.append({"source_line": line_number, "seq_shard": shard, **summary})
        sequence_rows.append({
            "source_line": line_number,
            **{name: record.get(name) for name in SEQUENCE_SCHEMA.names if name != "source_line"},
        })
    table = pa.Table.from_pylist(sequence_rows, schema=SEQUENCE_SCHEMA)
    pq.write_table(table, Path(shard_dir) / shard, compression=COMPRESSION, compression_level=6)
    return rows, errors, keys


def _write_stream(results, out_path: Path, schema: pa.Schema, source_file: str) -> dict:
    """Consume chunk results into one Parquet file; returns counts and error rows."""
    tmp = out_path.with_suffix(".parquet.tmp")
    n_rows = 0
    errors: list[dict] = []
    keys: Counter = Counter()
    with pq.ParquetWriter(tmp, schema, compression=COMPRESSION) as writer:
        for rows, chunk_errors, chunk_keys in results:
            if rows:
                writer.write_table(pa.Table.from_pylist(rows, schema=schema))
            n_rows += len(rows)
            keys.update(chunk_keys)
            errors.extend(
                {"source_file": source_file, "source_line": line, "error": message}
                for line, message in chunk_errors
            )
    tmp.replace(out_path)
    return {"records": n_rows, "parse_errors": errors, "key_counts": dict(keys)}


def ingest_meta(paths: Paths, workers: int, chunk_size: int = 4_000) -> dict:
    items = (
        (first, lines) for _, first, lines in iter_line_chunks(paths.meta_gz, chunk_size)
    )
    out = paths.interim / "meta_all.parquet"
    if workers <= 1:
        return _write_stream(bounded_map(None, process_meta_chunk, items, 1), out, META_SCHEMA, paths.meta_gz.name)
    with ProcessPoolExecutor(workers) as pool:
        results = bounded_map(pool, process_meta_chunk, items, workers + 2)
        return _write_stream(results, out, META_SCHEMA, paths.meta_gz.name)


def ingest_hr(paths: Paths, workers: int, chunk_size: int = 2_000) -> dict:
    # Remove shards from any earlier run so a shorter input can't leave stale data.
    for stale in paths.sequences.glob("part-*.parquet"):
        stale.unlink()
    cfg, cov = QualityConfig(), CoverageConfig()
    items = (
        (index, first, lines, str(paths.sequences), cfg, cov)
        for index, first, lines in iter_line_chunks(paths.hr_gz, chunk_size)
    )
    out = paths.interim / "hr_workout_summary.parquet"
    if workers <= 1:
        return _write_stream(bounded_map(None, process_hr_chunk, items, 1), out, HR_SUMMARY_SCHEMA, paths.hr_gz.name)
    with ProcessPoolExecutor(workers) as pool:
        results = bounded_map(pool, process_hr_chunk, items, workers + 2)
        return _write_stream(results, out, HR_SUMMARY_SCHEMA, paths.hr_gz.name)
