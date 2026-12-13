"""Quality rules. Each rule sets a flag, and no row or measurement is ever removed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALL_TIERS, RUN_SPORT, ComparableTier, QualityConfig, RunUsabilityConfig

# Order sets the exclusion waterfall: the first failed rule is a workout's primary reason.
CORE_RULES = (
    "no_meta_match", "duplicate_key", "duplicate_content", "duplicate_across_athletes",
    "sport_disagrees", "too_few_samples",
    "lengths_misaligned", "timestamp_invalid", "timestamp_out_of_range", "timestamp_nonmonotonic",
    "timestamp_repeats", "timestamp_files_disagree", "span_too_short", "span_too_long",
    "gap_too_large", "span_short_vs_duration", "hr_invalid_fraction", "hr_low_variability",
    "overlaps_earlier_workout",
)
GPS_RULES = ("gps_invalid_fraction", "gps_jump_fraction", "altitude_invalid_fraction", "distance_disagrees")
RUN_RULES = ("run_too_short", "run_speed_out_of_range")
ALL_RULES = CORE_RULES + GPS_RULES + RUN_RULES


def mark_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Flag repeats.

    Within an athlete, the first file occurrence of a key and the lowest id per
    content are kept. Content under several athletes can't be attributed to any
    one of them, so all of its copies are flagged.
    """
    df = df.copy()
    athletes_per_content = df.groupby("seq_fingerprint")["userId"].transform("nunique")
    df["dup_across_athletes"] = athletes_per_content > 1
    df["dup_key"] = df.duplicated(["userId", "id"], keep="first")
    order = df.sort_values(["userId", "seq_fingerprint", "id", "source_line"]).index
    repeated = df.loc[order].duplicated(["userId", "seq_fingerprint"], keep="first")
    df["dup_content"] = repeated.reindex(df.index) & ~df["dup_key"]
    return df


def _nullsafe(series: pd.Series) -> pd.Series:
    return series.fillna(False).astype(bool)


def core_flags(df: pd.DataFrame, cfg: QualityConfig) -> dict[str, pd.Series]:
    n_dt = (df["n_timestamp"] - 1).where(lambda s: s > 0)
    return {
        "no_meta_match": ~df["has_meta"],
        "duplicate_key": df["dup_key"],
        "duplicate_content": df["dup_content"],
        "duplicate_across_athletes": df["dup_across_athletes"],
        "sport_disagrees": df["has_meta"] & ~df["sport_agrees"],
        "too_few_samples": df["n_heart_rate"].fillna(0) < cfg.min_samples,
        "lengths_misaligned": ~df["lengths_aligned"],
        "timestamp_invalid": df["ts_first"].isna() | (df["n_ts_nonfinite"].fillna(0) > 0),
        "timestamp_out_of_range": (df["ts_min"] < cfg.epoch_min) | (df["ts_max"] >= cfg.epoch_max),
        "timestamp_nonmonotonic": df["n_dt_negative"].fillna(0) > 0,
        "timestamp_repeats": (df["n_dt_zero"] / n_dt) > cfg.max_nonpositive_dt_fraction,
        # Intervals differ between files, e.g. a workout crossing a DST change in the HR clock.
        "timestamp_files_disagree": df["has_meta"] & ~df["ts_intervals_agree"],
        "span_too_short": df["span_s"] < cfg.min_span_s,
        "span_too_long": df["span_s"] > cfg.max_span_s,
        "gap_too_large": df["dt_max_s"] > cfg.max_gap_s,
        # Too little of the recorded duration is covered, as with a cut-off recording.
        "span_short_vs_duration": df["span_to_duration"] < cfg.min_span_to_duration_ratio,
        "hr_invalid_fraction": ~(df["hr_invalid_fraction"] <= cfg.max_hr_invalid_fraction),
        "hr_low_variability": df["hr_n_unique"].fillna(0) < cfg.min_hr_unique_values,
    }


def overlap_flags(df: pd.DataFrame, candidates: pd.Series, cfg: QualityConfig) -> pd.Series:
    """Flag candidates that mostly overlap an earlier retained workout by the same athlete.

    Scans in start order and compares only with earlier workouts, so the outcome
    for a workout never depends on later ones. Only otherwise-acceptable workouts
    are candidates, so a corrupt copy can't displace a good one.
    """
    flagged = pd.Series(False, index=df.index)
    subset = df.loc[candidates, ["userId", "start_ts_utc", "span_s", "id"]].sort_values(["userId", "start_ts_utc", "id"])
    users = subset["userId"].to_numpy()
    starts = subset["start_ts_utc"].to_numpy(dtype=np.float64)
    spans = subset["span_s"].to_numpy(dtype=np.float64)
    hits = []
    current_user, latest_end = None, -np.inf
    for position, (user, start, span) in enumerate(zip(users, starts, spans)):
        if user != current_user:
            current_user, latest_end = user, -np.inf
        shared = min(start + span, latest_end) - start
        if shared > 0 and shared >= cfg.max_overlap_fraction * span:
            hits.append(position)
        else:
            latest_end = max(latest_end, start + span)
    flagged.loc[subset.index[hits]] = True
    return flagged


def gps_flags(df: pd.DataFrame, cfg: QualityConfig) -> dict[str, pd.Series]:
    ratio = df["meta_distance_to_gps"]
    return {
        "gps_invalid_fraction": ~(df["gps_invalid_fraction"] <= cfg.max_gps_invalid_fraction),
        "gps_jump_fraction": ~(df["gps_jump_fraction"] <= cfg.max_gps_jump_fraction),
        "altitude_invalid_fraction": ~(df["alt_invalid_fraction"] <= cfg.max_altitude_invalid_fraction),
        # A missing distance is not a disagreement.
        "distance_disagrees": (ratio < cfg.min_distance_ratio) | (ratio > cfg.max_distance_ratio),
    }


def run_flags(df: pd.DataFrame, cfg: RunUsabilityConfig) -> dict[str, pd.Series]:
    is_run = df["sport"].eq(RUN_SPORT)
    speed = df["gps_speed_moving_kmh"]
    return {
        "run_too_short": is_run & (df["span_s"] < cfg.min_span_s),
        "run_speed_out_of_range": is_run
        & ~((speed >= cfg.min_mean_speed_kmh) & (speed <= cfg.max_mean_speed_kmh)),
    }


def ascent_columns(df: pd.DataFrame, cfg: QualityConfig) -> pd.DataFrame:
    """Metadata and altitude-trace ascent, kept separate, each with a status.

    The two are on different scales (raw trace gain includes altitude noise), and
    no conversion between them has been validated, so neither is rescaled.
    Status is one of: present, missing, zero, no_distance, implausible, and for
    the trace also flat (no altitude signal). A metadata zero often means 'not recorded'.
    """
    km = df["gps_path_km_nojump"].where(lambda s: s > 0)
    meta_rate = df["meta_ascent"] / km
    trace_rate = df["alt_raw_gain"] / km
    meta_status = np.select(
        [df["meta_ascent"].isna(), df["meta_ascent"].eq(0), km.isna(),
         df["meta_ascent"].lt(0) | meta_rate.gt(cfg.max_plausible_ascent_m_per_km)],
        ["missing", "zero", "no_distance", "implausible"], "present",
    )
    flat = df["alt_max"].isna() | df["alt_max"].eq(df["alt_min"])
    trace_status = np.select(
        [df["alt_raw_gain"].isna(), flat, km.isna(), trace_rate.gt(cfg.max_plausible_ascent_m_per_km)],
        ["missing", "flat", "no_distance", "implausible"], "present",
    )
    out = pd.DataFrame({
        "ascent_meta_m_per_km": meta_rate,
        "ascent_meta_status": pd.Series(meta_status, index=df.index, dtype="string"),
        "ascent_trace_m_per_km": trace_rate,
        "ascent_trace_status": pd.Series(trace_status, index=df.index, dtype="string"),
    })
    # Provenance for the meta-or-trace sensitivity tier: which source it used, if any.
    meta_ok = out["ascent_meta_status"].eq("present")
    fallback = out["ascent_meta_status"].isin(["missing", "zero"]) & out["ascent_trace_status"].eq("present")
    out["ascent_fallback_source"] = pd.Series(
        np.select([meta_ok, fallback], ["meta", "trace"], "none"), index=df.index, dtype="string"
    )
    return out


def ascent_rate(df: pd.DataFrame, source: str) -> tuple[pd.Series, pd.Series]:
    """(rate in m/km, whether it is known) for one ascent source. Needs `ascent_columns`."""
    meta_ok = df["ascent_meta_status"].eq("present")
    trace_ok = df["ascent_trace_status"].eq("present")
    if source == "meta":
        return df["ascent_meta_m_per_km"], meta_ok
    if source == "trace":
        return df["ascent_trace_m_per_km"], trace_ok
    if source == "meta_or_trace":
        use_trace = df["ascent_fallback_source"].eq("trace")
        return df["ascent_meta_m_per_km"].where(~use_trace, df["ascent_trace_m_per_km"]), meta_ok | use_trace
    if source == "none":
        return pd.Series(0.0, index=df.index), pd.Series(True, index=df.index)
    raise ValueError(f"unknown ascent source: {source}")


def comparable_failures(df: pd.DataFrame, tier: ComparableTier) -> dict[str, pd.Series]:
    """Per-criterion failures. A value that is missing counts as a failure."""
    speed = df["gps_speed_moving_kmh"]
    rate, known = ascent_rate(df, tier.ascent_source)
    return {
        "duration": ~df["span_s"].between(tier.min_duration_s, tier.max_duration_s),
        "speed": ~speed.between(tier.min_speed_kmh, tier.max_speed_kmh),
        "ascent_unknown": ~_nullsafe(known),
        "ascent": _nullsafe(known) & (rate > tier.max_ascent_m_per_km),
        "speed_variability": ~(df["gps_speed_cv"] <= tier.max_speed_cv),
        "pauses": ~(df["pause_fraction"] <= tier.max_pause_fraction),
        "hr_validity": ~(df["hr_invalid_fraction"] <= tier.max_hr_invalid_fraction),
    }


def apply_quality(
    df: pd.DataFrame, cfg: QualityConfig | None = None, run_cfg: RunUsabilityConfig | None = None
) -> pd.DataFrame:
    cfg, run_cfg = cfg or QualityConfig(), run_cfg or RunUsabilityConfig()
    df = mark_duplicates(df)
    core = {name: _nullsafe(series) for name, series in core_flags(df, cfg).items()}
    others_pass = ~pd.DataFrame(core, index=df.index).any(axis=1)
    core["overlaps_earlier_workout"] = overlap_flags(df, others_pass, cfg)
    flags = {**core, **gps_flags(df, cfg), **run_flags(df, run_cfg)}
    new = {f"qf_{name}": _nullsafe(flags[name]) for name in ALL_RULES}
    out = pd.concat([df, pd.DataFrame(new, index=df.index), ascent_columns(df, cfg)], axis=1)

    def passes(rules) -> pd.Series:
        return ~out[[f"qf_{r}" for r in rules]].any(axis=1)

    out["is_core_usable"] = passes(CORE_RULES)
    out["is_gps_usable"] = out["is_core_usable"] & passes(GPS_RULES)
    out["is_usable_run"] = out["is_gps_usable"] & out["sport"].eq(RUN_SPORT) & passes(RUN_RULES)

    matrix = out[[f"qf_{r}" for r in ALL_RULES]].to_numpy()
    any_failed = matrix.any(axis=1)
    first = np.array(ALL_RULES, dtype=object)[matrix.argmax(axis=1)]
    out["first_exclusion_reason"] = pd.Series(np.where(any_failed, first, None), index=out.index, dtype="string")
    out["n_exclusion_reasons"] = matrix.sum(axis=1).astype("int16")

    for tier in ALL_TIERS:
        failed = pd.DataFrame(
            {k: _nullsafe(v) for k, v in comparable_failures(out, tier).items()}, index=out.index
        )
        out[f"comparable_{tier.name}"] = out["is_usable_run"] & ~failed.any(axis=1)
    return out


def exclusion_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (workout, failed rule), including each rule's group."""
    groups = {**dict.fromkeys(CORE_RULES, "core"), **dict.fromkeys(GPS_RULES, "gps"), **dict.fromkeys(RUN_RULES, "run")}
    frames = []
    for rule in ALL_RULES:
        hit = df.loc[df[f"qf_{rule}"], ["userId", "id", "source_line", "sport", "first_exclusion_reason"]]
        frames.append(
            hit.assign(rule=rule, rule_group=groups[rule], is_first_reason=hit["first_exclusion_reason"].eq(rule))
            .drop(columns="first_exclusion_reason")
        )
    return pd.concat(frames, ignore_index=True)
