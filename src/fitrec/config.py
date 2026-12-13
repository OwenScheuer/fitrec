"""Pipeline configuration.

Every threshold lives here, is fixed a priori, and is recorded in the run
manifest. None is estimated from the data: a data-derived cut-off would leak
information from later workouts into earlier ones. Rationale: docs/assumptions.md.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

HR_FILE = "endomondoHR.json.gz"
META_FILE = "endomondoMeta.json.gz"

# Counts published on the FitRec dataset page. Compared, not assumed.
EXPECTED_HR_WORKOUTS = 253_020
EXPECTED_HR_ATHLETES = 1_104
EXPECTED_META_RECORDS = 962_190

# Filters are frozen at this version. Any change to a threshold or definition must
# bump it, update docs/filters.md, and update the hash in tests/test_frozen.py.
FILTER_VERSION = "v2 (2026-11-07)"

RUN_SPORT = "run"
SECONDS_PER_DAY = 86_400
SIX_MONTHS_DAYS = 182.625  # 365.25 / 2


def _epoch(year: int) -> int:
    return int(dt.datetime(year, 1, 1, tzinfo=dt.timezone.utc).timestamp())


@dataclass(frozen=True)
class QualityConfig:
    """Workout-level exclusion thresholds, applied to every sport."""

    min_samples: int = 100
    # Endomondo launched in 2007; the dataset was published in 2019.
    epoch_min: int = _epoch(2007)
    epoch_max: int = _epoch(2019)
    max_nonpositive_dt_fraction: float = 0.05
    max_gap_s: float = 3_600.0
    max_span_s: float = 24 * 3_600.0
    min_span_s: float = 60.0
    # Instrument plausibility bounds, not physiological statements about a person.
    hr_min_bpm: float = 30.0
    hr_max_bpm: float = 230.0
    max_hr_invalid_fraction: float = 0.10
    min_hr_unique_values: int = 5
    max_gps_invalid_fraction: float = 0.10
    max_gps_jump_fraction: float = 0.05
    max_altitude_invalid_fraction: float = 0.10
    altitude_min_m: float = -500.0
    altitude_max_m: float = 9_000.0
    # Average climb above this, over the whole run, is treated as a corrupt value.
    max_plausible_ascent_m_per_km: float = 500.0
    min_span_to_duration_ratio: float = 0.5
    min_distance_ratio: float = 0.5
    max_distance_ratio: float = 2.0
    # A workout sharing at least this share of its span with an earlier workout by
    # the same athlete is treated as a second recording of the same activity.
    max_overlap_fraction: float = 0.5
    # Segment-speed ceiling per sport (km/h); anything above is treated as a GPS jump.
    jump_speed_kmh: dict = field(
        default_factory=lambda: {"run": 45.0, "default": 200.0}
    )


@dataclass(frozen=True)
class RunUsabilityConfig:
    """Extra requirements for a 'usable' running workout."""

    min_span_s: float = 600.0
    min_mean_speed_kmh: float = 3.0
    max_mean_speed_kmh: float = 25.0


@dataclass(frozen=True)
class ComparableTier:
    """A definition of a structurally similar run, within one athlete.

    Comparable means similar recording structure and terrain. It does NOT mean
    equal effort or conditions: intensity, heat, wind, surface, fatigue and
    similar factors are not controlled.
    """

    name: str
    min_duration_s: float
    max_duration_s: float
    min_speed_kmh: float
    max_speed_kmh: float
    max_ascent_m_per_km: float
    max_speed_cv: float
    max_pause_fraction: float
    max_hr_invalid_fraction: float
    # Where the ascent rate comes from (see ASCENT_SOURCES). The two sources are on
    # different scales and are never rescaled to match each other.
    ascent_source: str = "meta"


ASCENT_SOURCES = ("meta", "meta_or_trace", "trace", "none")

COMPARABLE_TIERS = (
    ComparableTier("loose", 900, 7_200, 5.0, 22.0, 25.0, 0.40, 0.20, 0.10),
    ComparableTier("primary", 1_200, 5_400, 6.0, 20.0, 15.0, 0.30, 0.10, 0.05),
    ComparableTier("strict", 1_800, 3_600, 7.0, 18.0, 10.0, 0.20, 0.05, 0.02),
)
PRIMARY_TIER = "primary"
# The primary tier with other ascent sources, for sensitivity analysis only.
ASCENT_SENSITIVITY_TIERS = tuple(
    replace(COMPARABLE_TIERS[1], name=f"primary_{source}_ascent", ascent_source=source)
    for source in ("meta_or_trace", "trace", "none")
)
ALL_TIERS = COMPARABLE_TIERS + ASCENT_SENSITIVITY_TIERS


@dataclass(frozen=True)
class EligibilityConfig:
    """When a comparable run can serve as a prediction point, from earlier runs only.

    Prior runs count only once they have ended, and only within the window.
    """

    tier: str = PRIMARY_TIER
    window_days: float = SIX_MONTHS_DAYS
    min_prior_in_window: int = 10
    max_days_since_prior: float = 60.0


@dataclass(frozen=True)
class LinkConfig:
    """Accounts are linked if they share a workout start in time and place, or exact content.

    Links are transitive: linked accounts form one group.
    """

    max_start_diff_s: float = 300.0
    max_start_distance_km: float = 0.25
    min_shared_starts: int = 5


@dataclass(frozen=True)
class RecordingAuditConfig:
    """How two time-aligned recordings by different accounts are compared.

    Used to audit the split, not to link accounts. Near-identical: nearly the same
    track and heart rate, which two different people are very unlikely to produce.
    Together: nearly the same track only, as when people run side by side.
    """

    min_distinct_hr: int = 5  # streams with fewer distinct values match trivially
    near_identical_min_overlap: float = 0.8
    near_identical_max_track_m: float = 25.0
    near_identical_max_hr_mad_bpm: float = 3.0
    together_min_overlap: float = 0.5
    together_max_track_m: float = 50.0


@dataclass(frozen=True)
class SplitConfig:
    """A group-disjoint final test set, and grouped cross-validation folds within train.

    Both are balanced on eligible athletes (accounts with any eligible workout).
    """

    test_fraction: float = 0.15
    cv_folds: int = 5
    salt: str = "fitrec-split-v2"


@dataclass(frozen=True)
class CoverageConfig:
    six_month_days: float = SIX_MONTHS_DAYS
    # Longest gap allowed inside a 'continuous' stretch of workouts.
    continuous_max_gap_days: float = 60.0
    min_workouts_thresholds: tuple = (2, 5, 10, 20, 30, 50, 100)
    # A segment is paused if slower than the floor, or longer than the larger of
    # pause_dt_s and this multiple of the workout's own median interval.
    pause_dt_s: float = 30.0
    pause_dt_median_multiple: float = 3.0
    pause_speed_kmh: float = 2.0
    speed_bin_s: int = 60
    warmup_exclude_s: int = 300


@dataclass(frozen=True)
class Paths:
    raw_dir: Path
    out_dir: Path
    report_dir: Path

    @property
    def hr_gz(self) -> Path:
        return self.raw_dir / HR_FILE

    @property
    def meta_gz(self) -> Path:
        return self.raw_dir / META_FILE

    @property
    def interim(self) -> Path:
        return self.out_dir / "interim"

    @property
    def processed(self) -> Path:
        return self.out_dir / "processed"

    @property
    def sequences(self) -> Path:
        return self.interim / "hr_sequences"

    def ensure(self) -> None:
        for p in (self.interim, self.processed, self.sequences, self.report_dir):
            p.mkdir(parents=True, exist_ok=True)


def config_snapshot() -> dict:
    return {
        "filter_version": FILTER_VERSION,
        "quality": asdict(QualityConfig()),
        "run_usability": asdict(RunUsabilityConfig()),
        "comparable_tiers": [asdict(t) for t in ALL_TIERS],
        "primary_tier": PRIMARY_TIER,
        "coverage": asdict(CoverageConfig()),
        "eligibility": asdict(EligibilityConfig()),
        "links": asdict(LinkConfig()),
        "recording_audit": asdict(RecordingAuditConfig()),
        "splits": asdict(SplitConfig()),
    }
