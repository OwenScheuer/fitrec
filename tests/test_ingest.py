import gzip
import hashlib

import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pandas as pd
import pytest

from conftest import joined, make_hr, make_meta
from fitrec.config import CoverageConfig, QualityConfig
from fitrec.ingest import HR_SUMMARY_SCHEMA, META_SCHEMA, ingest_hr, ingest_meta
from fitrec.parsing import parse_record
from fitrec.pipeline import build_outputs
from fitrec.quality import apply_quality
from fitrec.report import build_report, clock_evidence, unit_population
from fitrec.sequences import summarize_hr_record, summarize_meta_record


def test_schemas_cover_every_computed_column():
    """from_pylist silently ignores unknown keys, so check they match exactly."""
    hr_row, _ = summarize_hr_record(make_hr(), QualityConfig(), CoverageConfig())
    assert set(hr_row) | {"source_line", "seq_shard"} == set(HR_SUMMARY_SCHEMA.names)
    meta_row = summarize_meta_record(make_meta(make_hr()))
    assert set(meta_row) | {"source_line"} == set(META_SCHEMA.names)


def test_malformed_lines_are_counted_and_located_not_executed(raw_paths, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = ingest_hr(raw_paths, workers=1)
    assert result["records"] == 9
    assert [e["source_line"] for e in result["parse_errors"]] == [9, 10]
    assert not (tmp_path / "hacked").exists()


def test_sequences_round_trip_exactly(raw_paths):
    ingest_hr(raw_paths, workers=1, chunk_size=4)
    table = ds.dataset(raw_paths.sequences).to_table().to_pylist()
    with gzip.open(raw_paths.hr_gz, "rt") as handle:
        lines = handle.read().splitlines()
    by_line = {row["source_line"]: row for row in table}
    expected = parse_record(lines[8])
    stored = by_line[8]
    for name in ("timestamp", "heart_rate", "latitude", "longitude", "altitude", "speed"):
        assert stored[name] == expected[name]
    assert by_line[0]["speed"] is None  # absent stays absent


def test_parallel_and_serial_outputs_are_identical(raw_paths):
    ingest_hr(raw_paths, workers=1)
    ingest_meta(raw_paths, workers=1)
    serial_hr = pd.read_parquet(raw_paths.interim / "hr_workout_summary.parquet")
    serial_meta = pd.read_parquet(raw_paths.interim / "meta_all.parquet")
    ingest_hr(raw_paths, workers=2, chunk_size=3)
    ingest_meta(raw_paths, workers=2, chunk_size=3)
    parallel_hr = pd.read_parquet(raw_paths.interim / "hr_workout_summary.parquet")
    parallel_meta = pd.read_parquet(raw_paths.interim / "meta_all.parquet")
    pd.testing.assert_frame_equal(serial_hr.drop(columns="seq_shard"), parallel_hr.drop(columns="seq_shard"))
    pd.testing.assert_frame_equal(serial_meta, parallel_meta)


def test_reingest_removes_stale_shards(raw_paths):
    ingest_hr(raw_paths, workers=1, chunk_size=2)
    many = len(list(raw_paths.sequences.glob("*.parquet")))
    ingest_hr(raw_paths, workers=1, chunk_size=100)
    assert many > 1 and len(list(raw_paths.sequences.glob("*.parquet"))) == 1


def test_end_to_end_keeps_all_hr_rows_and_leaves_raw_untouched(raw_paths):
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    before = digest(raw_paths.hr_gz), digest(raw_paths.meta_gz)
    ingest_hr(raw_paths, workers=1)
    ingest_meta(raw_paths, workers=1)
    outputs = build_outputs(raw_paths)
    assert (digest(raw_paths.hr_gz), digest(raw_paths.meta_gz)) == before
    workouts = pd.read_parquet(raw_paths.processed / "workouts.parquet")
    assert outputs["workouts"] == len(workouts) == 9
    assert workouts["has_meta"].all()
    assert workouts["is_usable_run"].sum() == 8
    coverage = pd.read_parquet(raw_paths.processed / "coverage_athlete_sport.parquet")
    run_row = coverage[(coverage["population"] == "is_usable_run") & (coverage["userId"] == 1)].iloc[0]
    assert run_row["n_workouts"] == 8
    assert run_row["span_days"] > 182.625
    splits = pd.read_parquet(raw_paths.processed / "athlete_splits.parquet")
    assert set(splits["userId"]) == set(workouts["userId"])
    assert workouts.groupby("link_group")["split"].nunique().eq(1).all()


def test_report_builds_with_aggregates_only(raw_paths):
    ingest_hr(raw_paths, workers=1)
    ingest_meta(raw_paths, workers=1)
    raw_paths.interim.joinpath("parse_errors.parquet")
    pd.DataFrame(columns=["source_file", "source_line", "error"]).astype({"source_line": "int64"}).to_parquet(
        raw_paths.interim / "parse_errors.parquet"
    )
    build_outputs(raw_paths)
    report = build_report(raw_paths, {})
    text = report.read_text()
    assert "How many athletes" in text
    for table in (raw_paths.report_dir / "tables").glob("*.csv"):
        columns = pd.read_csv(table, nrows=0).columns
        assert not {"userId", "id", "url", "link_group", "a", "b"} & set(columns), table.name


def test_clock_evidence_detects_pacific_conversion():
    records = [make_hr(wid=i, seed=i, start=1_400_000_000 + i * 86_400) for i in range(3)]
    frame = joined(records)
    result = clock_evidence(frame)
    assert result["n_exact"] == 3 and result["n_mismatch"] == 0


def test_unit_checks_are_not_conditioned_on_quality_filters():
    """A workout with a mile-like ratio fails the filters but must stay in the unit test."""
    normal = make_hr(wid=1, seed=1)
    outlier = make_hr(wid=2, seed=2, start=1_500_000_000)
    meta = [make_meta(normal), make_meta(outlier, distance=0.1)]
    frame = apply_quality(joined([normal, outlier], meta))
    assert frame.set_index("id").loc[2, "qf_distance_disagrees"]
    assert set(unit_population(frame)["id"]) == {1, 2}
