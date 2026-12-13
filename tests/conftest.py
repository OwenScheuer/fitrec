"""Synthetic raw records. No real athlete data is used in tests."""

from __future__ import annotations

import datetime as dt
import gzip

import numpy as np
import pandas as pd
import pytest

from fitrec.config import CoverageConfig, Paths, QualityConfig
from fitrec.join import join_hr_meta
from fitrec.sequences import summarize_hr_record, summarize_meta_record

START = 1_400_000_000
PACIFIC_OFFSET_S = -7 * 3600


def make_hr(user=1, wid=100, start=START, n=500, seed=0, sport="run", speed_kmh=10.0, with_speed=False, **overrides):
    """A workout moving north at about `speed_kmh`, irregularly sampled."""
    rng = np.random.default_rng(seed)
    dts = rng.integers(5, 10, size=n - 1)
    ts = start + np.r_[0, np.cumsum(dts)]
    km = np.r_[0, np.cumsum(dts * speed_kmh * rng.uniform(0.95, 1.05, size=n - 1) / 3600)]
    record = {
        "userId": user, "id": wid, "sport": sport, "gender": "male",
        "url": f"https://www.endomondo.com/users/{user}/workouts/{wid}",
        "timestamp": [int(t) for t in ts],
        "heart_rate": [int(v) for v in 140 + 10 * np.sin(np.arange(n) / 20) + rng.integers(-2, 3, size=n)],
        "latitude": [float(v) for v in 50 + km / 111.19],
        "longitude": [8.0] * n,
        "altitude": [float(v) for v in 100 + np.sin(np.arange(n) / 50)],
    }
    if with_speed:
        record["speed"] = [speed_kmh] * n
    record.update(overrides)
    return record


def iso(epoch: int) -> str:
    moment = dt.datetime.fromtimestamp(epoch + PACIFIC_OFFSET_S, tz=dt.timezone.utc)
    return moment.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def make_meta(hr: dict, **overrides):
    """Metadata matching an HR record, with the 7h clock offset seen in the real files."""
    ts = hr["timestamp"]
    km = hr.get("_km", None)
    lat = np.asarray(hr["latitude"])
    record = {
        "userId": hr["userId"], "id": hr["id"], "sport": hr["sport"], "gender": hr["gender"],
        "url": hr["url"], "timestamp": [iso(t) for t in ts],
        "duration": float(ts[-1] - ts[0]),
        "distance": km if km is not None else float(abs(lat[-1] - lat[0]) * 111.19),
        "ascent": 10.0, "descent": 10.0, "calories": 500.0, "hydration": None,
        "weather": {"type": 3},
    }
    record.update(overrides)
    return record


def write_gz(path, records):
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for record in records:
            handle.write((record if isinstance(record, str) else repr(record)) + "\n")


def build_frames(hr_records, meta_records):
    cfg, cov = QualityConfig(), CoverageConfig()
    hr_rows = []
    for line, record in enumerate(hr_records):
        row, _ = summarize_hr_record(record, cfg, cov)
        hr_rows.append({"source_line": line, "seq_shard": "part-00000.parquet", **row})
    meta_rows = [{"source_line": line, **summarize_meta_record(record)} for line, record in enumerate(meta_records)]
    return pd.DataFrame(hr_rows), pd.DataFrame(meta_rows)


def joined(hr_records, meta_records=None):
    if meta_records is None:
        meta_records = [make_meta(r) for r in hr_records]
    return join_hr_meta(*build_frames(hr_records, meta_records))


@pytest.fixture
def raw_paths(tmp_path):
    runs = [make_hr(user=1, wid=100 + i, start=START + i * 30 * 86_400, seed=i) for i in range(8)]
    other = make_hr(user=2, wid=500, sport="bike", speed_kmh=25.0, with_speed=True, seed=50)
    corrupt = "{'userId': 3, 'id': not_a_literal}"
    code = "__import__('os').system('touch hacked')"
    hr_records = runs + [other, corrupt, code]
    meta_only = make_meta(make_hr(user=9, wid=900, seed=99))
    meta_records = [make_meta(r) for r in runs + [other]] + [meta_only]
    raw = tmp_path / "raw"
    raw.mkdir()
    write_gz(raw / "endomondoHR.json.gz", hr_records)
    write_gz(raw / "endomondoMeta.json.gz", meta_records)
    paths = Paths(raw, tmp_path / "out", tmp_path / "reports")
    paths.ensure()
    return paths
