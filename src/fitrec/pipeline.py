"""Pipeline stages and the provenance manifest."""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import threading
import time
from contextlib import contextmanager
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
import psutil

from .config import (
    ALL_TIERS, EXPECTED_HR_ATHLETES, EXPECTED_HR_WORKOUTS, EXPECTED_META_RECORDS,
    PRIMARY_TIER, RUN_SPORT, EligibilityConfig, Paths, QualityConfig, config_snapshot,
)
from .coverage import athlete_coverage, history_features, prior_eligibility
from .recordings import annotate, recording_pairs, strict_violations
from .splits import athlete_splits
from .ingest import ingest_hr, ingest_meta
from .join import join_hr_meta
from .quality import apply_quality, exclusion_table

log = logging.getLogger("fitrec")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


class PeakMemory:
    """Samples resident memory of this process and its workers."""

    def __init__(self, interval_s: float = 1.0):
        self.interval_s = interval_s
        self.peak_bytes = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        me = psutil.Process()
        while not self._stop.wait(self.interval_s):
            total = 0
            for proc in [me, *me.children(recursive=True)]:
                try:
                    total += proc.memory_info().rss
                except psutil.Error:
                    pass
            self.peak_bytes = max(self.peak_bytes, total)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()


@contextmanager
def _stage(manifest: dict, name: str):
    start = time.perf_counter()
    log.info("stage %s: start", name)
    with PeakMemory() as memory:
        yield
    seconds = time.perf_counter() - start
    manifest["stages"][name] = {"seconds": round(seconds, 1), "peak_rss_gb": round(memory.peak_bytes / 1e9, 2)}
    log.info("stage %s: done in %.1fs, peak RSS %.2f GB", name, seconds, memory.peak_bytes / 1e9)


def _git_commit(cwd: Path) -> str | None:
    result = subprocess.run(["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def _save_parse_errors(paths: Paths, *stage_results: dict) -> None:
    rows = [e for result in stage_results for e in result["parse_errors"]]
    frame = pd.DataFrame(rows, columns=["source_file", "source_line", "error"])
    frame.to_parquet(paths.interim / "parse_errors.parquet", index=False)


def recorded_run_history(joined: pd.DataFrame, meta: pd.DataFrame) -> pd.Series:
    """For each joined workout, the athlete's strictly earlier runs in the metadata file."""
    cfg = QualityConfig()
    in_range = meta["meta_ts_first"].between(cfg.epoch_min, cfg.epoch_max - 1)
    runs = meta.loc[meta["sport"].eq(RUN_SPORT) & in_range, ["userId", "meta_ts_first"]]
    starts_by_user = {u: np.sort(g.to_numpy(np.int64)) for u, g in runs.groupby("userId")["meta_ts_first"]}
    out = pd.Series(np.nan, index=joined.index, dtype="float64")
    known = joined.dropna(subset=["start_ts_utc"])
    for user, group in known.groupby("userId")["start_ts_utc"]:
        starts = starts_by_user.get(user, np.empty(0, dtype=np.int64))
        out.loc[group.index] = np.searchsorted(starts, group.to_numpy(np.int64), side="left")
    return out


def build_outputs(paths: Paths, manifest: dict | None = None) -> dict:
    """Join, flag, and derive coverage tables from the ingested Parquet files."""
    hr = pd.read_parquet(paths.interim / "hr_workout_summary.parquet")
    meta = pd.read_parquet(paths.interim / "meta_all.parquet").drop(columns="extra_keys")
    joined = join_hr_meta(hr, meta)
    # The HR file holds a subset of each athlete's workouts. Count every recorded
    # earlier run, with or without HR, so history isn't understated.
    recorded_prior = recorded_run_history(joined, meta)
    del hr, meta
    flagged = apply_quality(joined)
    del joined

    # Causal history features: only usable, strictly earlier workouts are counted.
    history_core = history_features(flagged.loc[flagged["is_core_usable"]], ["userId", "sport"], "sport")
    runs = flagged.loc[flagged["is_usable_run"]]
    history_run = history_features(runs, ["userId"], "usable_run")
    primary = f"comparable_{PRIMARY_TIER}"
    history_comparable = history_features(flagged.loc[flagged[primary]], ["userId"], "comparable_run")
    elig_cfg = EligibilityConfig()
    eligibility = prior_eligibility(flagged.loc[flagged[f"comparable_{elig_cfg.tier}"]], elig_cfg)
    flagged = flagged.join([history_core, history_run, history_comparable, eligibility])
    flagged["eligible"] = flagged["eligible"].astype("boolean").fillna(False).astype(bool)
    flagged["recorded_runs_prior_n"] = recorded_prior

    accounts, links = athlete_splits(flagged)
    flagged = flagged.merge(accounts[["userId", "link_group", "split", "cv_fold"]], on="userId", how="left", validate="many_to_one")
    accounts.to_parquet(paths.processed / "athlete_splits.parquet", index=False)
    links.to_parquet(paths.processed / "account_links.parquet", index=False)

    # Audit: no identical or near-identical recording may sit on both sides of a split.
    pairs = annotate(recording_pairs(flagged, paths.sequences), flagged, accounts)
    pairs.to_parquet(paths.processed / "recording_pairs.parquet", index=False)
    violations = strict_violations(pairs)
    if len(violations):
        raise RuntimeError(f"{len(violations)} identical or near-identical recording pairs cross a split")

    flagged.to_parquet(paths.processed / "workouts.parquet", index=False, compression="zstd")
    exclusion_table(flagged).to_parquet(paths.processed / "exclusions.parquet", index=False, compression="zstd")

    # Compact training-ready index of usable runs, with no raw sequences.
    keep = [c for c in flagged.columns if not c.startswith("qf_") and c not in {"meta_url", "weather_json"}]
    flagged.loc[flagged["is_usable_run"], keep].to_parquet(
        paths.processed / "usable_runs.parquet", index=False, compression="zstd"
    )

    frames = [athlete_coverage(flagged.loc[flagged[flag]], ["userId", "sport"]).assign(population=name)
              for name, flag in (("core_usable", "is_core_usable"), ("gps_usable", "is_gps_usable"))]
    run_only = [athlete_coverage(flagged.loc[flagged[flag] & flagged["sport"].eq(RUN_SPORT)], ["userId", "sport"]).assign(population=flag)
                for flag in ["is_usable_run"] + [f"comparable_{t.name}" for t in ALL_TIERS]]
    pd.concat(frames + run_only, ignore_index=True).to_parquet(
        paths.processed / "coverage_athlete_sport.parquet", index=False, compression="zstd"
    )
    return {
        "workouts": len(flagged),
        "core_usable": int(flagged["is_core_usable"].sum()),
        "usable_runs": int(flagged["is_usable_run"].sum()),
        "comparable_primary": int(flagged[f"comparable_{PRIMARY_TIER}"].sum()),
        "eligible": int(flagged["eligible"].sum()),
        "link_groups": int(accounts["link_group"].nunique()),
        "recording_pairs": len(pairs),
    }


def run_pipeline(paths: Paths, workers: int, skip_ingest: bool = False, skip_report: bool = False) -> dict:
    paths.ensure()
    manifest_path = paths.out_dir / "manifest.json"
    manifest: dict = {
        "started_unix": time.time(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "packages": {p: metadata.version(p) for p in ("numpy", "pandas", "pyarrow", "matplotlib")},
        "git_commit": _git_commit(Path.cwd()),
        "workers": workers,
        "config": config_snapshot(),
        "stages": {},
    }
    if skip_ingest and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        manifest["stages"].update({k: v for k, v in previous["stages"].items() if k.startswith(("hash", "ingest"))})
        for key in ("raw_sha256_before", "ingest"):
            manifest[key] = previous.get(key)

    if not skip_ingest:
        with _stage(manifest, "hash_raw_before"):
            manifest["raw_sha256_before"] = {p.name: sha256(p) for p in (paths.hr_gz, paths.meta_gz)}
        with _stage(manifest, "ingest_meta"):
            meta_result = ingest_meta(paths, workers)
        with _stage(manifest, "ingest_hr"):
            hr_result = ingest_hr(paths, workers)
        _save_parse_errors(paths, meta_result, hr_result)
        manifest["ingest"] = {
            "meta_records": meta_result["records"],
            "meta_parse_errors": len(meta_result["parse_errors"]),
            "meta_key_counts": meta_result["key_counts"],
            "hr_records": hr_result["records"],
            "hr_parse_errors": len(hr_result["parse_errors"]),
            "hr_key_counts": hr_result["key_counts"],
            "expected": {
                "hr_workouts": EXPECTED_HR_WORKOUTS, "hr_athletes": EXPECTED_HR_ATHLETES,
                "meta_records": EXPECTED_META_RECORDS,
            },
        }
        log.info("parsed %s meta, %s HR records", meta_result["records"], hr_result["records"])

    with _stage(manifest, "build_outputs"):
        manifest["outputs"] = build_outputs(paths)

    if not skip_report:
        from .report import build_report

        with _stage(manifest, "report"):
            build_report(paths, manifest)

    with _stage(manifest, "hash_raw_after"):
        manifest["raw_sha256_after"] = {p.name: sha256(p) for p in (paths.hr_gz, paths.meta_gz)}
    manifest["raw_unchanged"] = manifest["raw_sha256_after"] == manifest.get("raw_sha256_before")
    if not manifest["raw_unchanged"]:
        raise RuntimeError("raw files changed during the pipeline run")
    manifest["total_seconds"] = round(sum(s["seconds"] for s in manifest["stages"].values()), 1)
    manifest_path.write_text(json.dumps(manifest, indent=2, default=_json_default))
    log.info("total %.1fs; manifest at %s", manifest["total_seconds"], manifest_path)
    return manifest


def _json_default(value):
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return str(value)
