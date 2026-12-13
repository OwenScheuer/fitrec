"""Build the data-quality report: tables, figures, and one Markdown file.

Every number in the report text is computed here from the Parquet outputs, so
rerunning the pipeline regenerates it. Tables hold aggregates only: no athlete
identifiers or workout rows are written to the report directory.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .config import (
    ALL_TIERS, COMPARABLE_TIERS, EXPECTED_HR_ATHLETES, EXPECTED_HR_WORKOUTS, EXPECTED_META_RECORDS,
    FILTER_VERSION, PRIMARY_TIER, RUN_SPORT, SIX_MONTHS_DAYS, CoverageConfig, EligibilityConfig,
    LinkConfig, Paths, RecordingAuditConfig, SplitConfig,
)
from .coverage import athlete_coverage, distribution
from .quality import ALL_RULES, CORE_RULES, GPS_RULES, comparable_failures
from .splits import active_links, link_groups

INK, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
SURFACE, BLUE, ORANGE = "#fcfcfb", "#2a78d6", "#eb6834"
LONGITUDE_BANDS = (("Americas", -130, -30), ("Europe and Africa", -15, 45), ("Asia-Pacific", 60, 180))
COUNT_THRESHOLDS = (5, 10, 20, 30, 50, 100)
PACIFIC = "America/Los_Angeles"


def clock_evidence(frame: pd.DataFrame) -> dict:
    """Test how the HR epochs relate to the metadata clock.

    Reads each metadata clock value as Los Angeles wall time and compares with
    the HR epoch. That shows the relation, not which clock is right; the solar
    hour distributions in `solar_hours` address the direction.
    """
    known = frame.dropna(subset=["meta_ts_first", "ts_first"])
    wall = pd.to_datetime(known["meta_ts_first"], unit="s")
    pacific = wall.dt.tz_localize(PACIFIC, ambiguous="NaT", nonexistent="NaT")
    resolvable = pacific.notna()
    epochs = (pacific[resolvable] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    return {
        "n": len(known),
        "n_exact": int((epochs == known.loc[resolvable, "ts_first"]).sum()),
        "n_dst_unresolvable": int((~resolvable).sum()),
        "n_mismatch": int((epochs != known.loc[resolvable, "ts_first"]).sum()),
    }


def solar_hours(frame: pd.DataFrame) -> pd.DataFrame:
    """Share of workout starts per approximate solar hour, by clock and longitude band."""
    rows = []
    usable = frame.dropna(subset=["gps_lon_first", "ts_first", "meta_ts_first"])
    for band, low, high in LONGITUDE_BANDS:
        sub = usable[usable["gps_lon_first"].between(low, high)]
        for label, column in (("HR epoch", "ts_first"), ("Metadata string", "meta_ts_first")):
            hours = (sub[column] % 86_400 / 3600 + sub["gps_lon_first"] / 15) % 24
            counts, _ = np.histogram(hours, bins=np.arange(25))
            total = max(counts.sum(), 1)
            rows += [
                {"band": band, "clock": label, "solar_hour": h, "share": c / total, "n_band": len(sub)}
                for h, c in enumerate(counts)
            ]
    return pd.DataFrame(rows)


def sport_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("sport")
    table = pd.DataFrame({
        "workouts": grouped.size(),
        "athletes": grouped["userId"].nunique(),
        "core_usable": grouped["is_core_usable"].sum(),
        "gps_usable": grouped["is_gps_usable"].sum(),
        "has_speed_pct": grouped["has_speed"].mean() * 100,
        "n_500_samples_pct": grouped["n_timestamp"].apply(lambda s: (s == 500).mean() * 100),
        "median_span_min": grouped["span_s"].median() / 60,
        "median_interval_s": grouped["dt_median_s"].median(),
        "median_meta_distance": grouped["meta_distance"].median(),
        "median_gps_speed_kmh": grouped["gps_speed_moving_kmh"].median(),
        "median_hr": grouped["hr_mean_time_weighted"].median(),
        "median_meta_ascent": grouped["meta_ascent"].median(),
    })
    return table.sort_values("workouts", ascending=False).round(1).reset_index()


def sport_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Longitudinal coverage of core-usable workouts by sport (retrospective)."""
    coverage = athlete_coverage(df.loc[df["is_core_usable"]], ["userId", "sport"])
    grouped = coverage.groupby("sport")
    table = pd.DataFrame({
        "athletes": grouped.size(),
        "median_workouts_per_athlete": grouped["n_workouts"].median(),
        "median_span_days": grouped["span_days"].median(),
        "athletes_span_6mo": grouped["span_days"].apply(lambda s: (s >= SIX_MONTHS_DAYS).sum()),
        "athletes_continuous_6mo": grouped["longest_continuous_span_days"].apply(lambda s: (s >= SIX_MONTHS_DAYS).sum()),
        "median_gap_days": grouped["median_gap_days"].median(),
    })
    return table.sort_values("athletes", ascending=False).round(1).reset_index()


def answer_table(df: pd.DataFrame, cov: CoverageConfig | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Athletes with six months of usable runs, and comparable runs per athlete.

    Returns (cohort table across definitions and tiers, per-athlete frame without ids
    being written anywhere). Cohort definitions:
      span:       first to last usable run is at least six months.
      continuous: a stretch of at least six months with no gap above the limit.
      comparable_continuous: as continuous, measured on comparable runs alone.
    """
    cov = cov or CoverageConfig()
    runs = df.loc[df["is_usable_run"]]
    base = athlete_coverage(runs, ["userId"], cov).set_index("userId")
    rows = []
    per_athlete = base[["n_workouts", "span_days", "longest_continuous_span_days", "n_in_longest_continuous"]].copy()
    for tier in ALL_TIERS:
        flag = f"comparable_{tier.name}"
        comparable = runs.loc[runs[flag], ["userId", "start_ts_utc"]]
        total = comparable.groupby("userId").size().reindex(base.index, fill_value=0)
        merged = comparable.join(base[["continuous_start_ts", "continuous_end_ts"]], on="userId")
        inside = merged[merged["start_ts_utc"].between(merged["continuous_start_ts"], merged["continuous_end_ts"])]
        in_stretch = inside.groupby("userId").size().reindex(base.index, fill_value=0)
        own = athlete_coverage(comparable, ["userId"], cov).set_index("userId").reindex(base.index)
        own_stretch = own["longest_continuous_span_days"].fillna(0)
        own_count = own["n_in_longest_continuous"].fillna(0)
        per_athlete[f"{flag}_total"] = total
        per_athlete[f"{flag}_in_stretch"] = in_stretch
        cohorts = {
            "span": (base["span_days"] >= cov.six_month_days, total),
            "continuous": (base["longest_continuous_span_days"] >= cov.six_month_days, in_stretch),
            "comparable_continuous": (own_stretch >= cov.six_month_days, own_count),
        }
        for cohort, (member, counts) in cohorts.items():
            values = counts[member]
            row = {"tier": tier.name, "cohort": cohort, "athletes": int(member.sum()), **distribution(values)}
            row.update({f"athletes_ge_{k}": int((values >= k).sum()) for k in COUNT_THRESHOLDS})
            row["total_comparable_runs"] = int(values.sum())
            rows.append(row)
    return pd.DataFrame(rows), per_athlete


def waterfall(df: pd.DataFrame) -> pd.DataFrame:
    """Rule counts: primary (first-failed) and any-failed, for all workouts and runs."""
    runs = df[df["sport"].eq(RUN_SPORT)]
    rows = []
    for rule in ALL_RULES:
        group = "core" if rule in CORE_RULES else "gps" if rule in GPS_RULES else "run"
        rows.append({
            "rule": rule, "group": group,
            "all_any": int(df[f"qf_{rule}"].sum()),
            "all_primary": int(df["first_exclusion_reason"].eq(rule).sum()),
            "run_any": int(runs[f"qf_{rule}"].sum()),
            "run_primary": int(runs["first_exclusion_reason"].eq(rule).sum()),
        })
    return pd.DataFrame(rows)


def comparable_funnel(df: pd.DataFrame) -> pd.DataFrame:
    """How many usable runs each criterion removes, per tier (criteria can overlap)."""
    runs = df.loc[df["is_usable_run"]]
    rows = []
    for tier in ALL_TIERS:
        failures = comparable_failures(runs, tier)
        row = {"tier": tier.name, "ascent_source": tier.ascent_source, "usable_runs": len(runs)}
        row.update({name: int(series.fillna(False).astype(bool).sum()) for name, series in failures.items()})
        row["comparable"] = int(runs[f"comparable_{tier.name}"].sum())
        row["athletes"] = int(runs.loc[runs[f"comparable_{tier.name}"], "userId"].nunique())
        rows.append(row)
    return pd.DataFrame(rows)


def ascent_provenance(df: pd.DataFrame) -> pd.DataFrame:
    """Usable runs by metadata-ascent status (rows) and altitude-trace status (columns)."""
    runs = df.loc[df["is_usable_run"]]
    table = pd.crosstab(runs["ascent_meta_status"], runs["ascent_trace_status"], margins=True, margins_name="all")
    return table.rename_axis(index="meta_status", columns=None).reset_index()


def eligibility_summary(df: pd.DataFrame, cfg: EligibilityConfig | None = None) -> pd.DataFrame:
    cfg = cfg or EligibilityConfig()
    pool = df.loc[df[f"comparable_{cfg.tier}"]]
    enough = pool["elig_prior_n_window"] >= cfg.min_prior_in_window
    stages = {
        f"comparable runs ({cfg.tier})": pool.index == pool.index,
        f"at least {cfg.min_prior_in_window} prior comparable runs ended in the last {cfg.window_days:g} days": enough,
        f"and the latest ended at most {cfg.max_days_since_prior:g} days before (eligible)": pool["eligible"],
    }
    return pd.DataFrame([
        {"stage": name, "workouts": int(mask.sum()), "athletes": int(pool.loc[mask, "userId"].nunique())}
        for name, mask in stages.items()
    ])


def split_summary(df: pd.DataFrame, accounts: pd.DataFrame, cfg: SplitConfig | None = None) -> pd.DataFrame:
    """Counts for the final test set, each training fold, all of train, and everything."""
    cfg = cfg or SplitConfig()
    parts = {"test": accounts["split"].eq("test")}
    parts.update({f"train fold {k}": accounts["cv_fold"].eq(k) for k in range(cfg.cv_folds)})
    parts["train (all folds)"] = accounts["split"].eq("train")
    parts["all"] = accounts["userId"].notna()
    rows = []
    for name, member in parts.items():
        acc = accounts[member]
        sub = df[df["userId"].isin(acc["userId"])]
        runs = sub[sub["is_usable_run"]]
        eligible = sub[sub["eligible"]]
        rows.append({
            "part": name, "link_groups": acc["link_group"].nunique(),
            "multi_account_groups": acc.loc[acc["group_size"] > 1, "link_group"].nunique(),
            "largest_group": int(acc["group_size"].max()) if len(acc) else 0,
            "accounts": len(acc), "athletes_with_usable_runs": runs["userId"].nunique(),
            "usable_runs": len(runs), f"comparable_{PRIMARY_TIER}": int(runs[f"comparable_{PRIMARY_TIER}"].sum()),
            "eligible_workouts": len(eligible), "eligible_athletes": eligible["userId"].nunique(),
        })
    table = pd.DataFrame(rows)
    table["eligible_athlete_share"] = (table["eligible_athletes"] / table["eligible_athletes"].iloc[-1]).round(3)
    return table


def recording_audit(pairs: pd.DataFrame) -> pd.DataFrame:
    """Cross-account workout pairs by relation, and how many cross the test boundary or folds."""
    relations = ["identical", "near_identical", "together", "colocated"]
    rows = []
    for relation in relations:
        sub = pairs[pairs["relation"].eq(relation)]
        crossing = sub[sub["crosses_test"] | sub["crosses_folds"]]
        rows.append({
            "relation": relation, "pairs": len(sub), "account_pairs": len(sub[["user_a", "user_b"]].drop_duplicates()),
            "same_link_group": int(sub["same_group"].sum()), "below_threshold": int((~sub["same_group"]).sum()),
            "cross_test": int(sub["crosses_test"].sum()), "cross_folds": int(sub["crosses_folds"].sum()),
            "crossing_both_usable_runs": int((crossing["usable_a"] & crossing["usable_b"]).sum()),
            "crossing_either_eligible": int((crossing["eligible_a"] | crossing["eligible_b"]).sum()),
        })
    return pd.DataFrame(rows)


def link_sensitivity(links: pd.DataFrame, accounts: pd.DataFrame, cfg: LinkConfig | None = None) -> pd.DataFrame:
    """Group structure under other minimum numbers of shared starts. Exact content always links."""
    cfg = cfg or LinkConfig()
    rows = []
    for minimum in sorted({1, 2, 3, 5, cfg.min_shared_starts}):
        groups = link_groups(accounts["userId"], active_links(links, replace(cfg, min_shared_starts=minimum)))
        sizes = groups.groupby("link_group").size()
        rows.append({
            "min_shared_starts": minimum, "in_use": "yes" if minimum == cfg.min_shared_starts else "",
            "multi_account_groups": int((sizes > 1).sum()), "accounts_in_them": int(sizes[sizes > 1].sum()),
            "largest_group": int(sizes.max()),
        })
    return pd.DataFrame(rows)


def missingness(df: pd.DataFrame) -> pd.DataFrame:
    columns = {
        "HR: speed sequence": df["has_speed"].eq(False),
        "Meta: distance": df["meta_distance"].isna(),
        "Meta: duration": df["meta_duration"].isna(),
        "Meta: ascent": df["meta_ascent"].isna(),
        "Meta: descent": df["meta_descent"].isna(),
        "Meta: calories": df["meta_calories"].isna(),
        "Meta: hydration": df["meta_hydration"].isna(),
        "Meta: weather (any)": df["weather_json"].isna(),
        "Meta: temperature": df["weather_temperature"].isna(),
        "Meta: humidity": df["weather_humidity"].isna(),
        "Meta: wind speed": df["weather_wind_speed"].isna(),
    }
    runs = df["sport"].eq(RUN_SPORT)
    return pd.DataFrame([
        {"field": name, "missing_all": int(miss.sum()), "missing_all_pct": round(miss.mean() * 100, 1),
         "missing_run_pct": round(miss[runs].mean() * 100, 1)}
        for name, miss in columns.items()
    ])


def invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    checks = {
        "HR: any sample of 0": df["hr_n_zero"] > 0,
        "HR: any sample below 30": df["hr_n_below_min"] > 0,
        "HR: any sample above 230": df["hr_n_above_max"] > 0,
        "GPS: any (0, 0) coordinate": df["gps_n_zero_zero"] > 0,
        "GPS: any invalid coordinate": df["gps_n_invalid"] > 0,
        "GPS: any jump segment": df["gps_n_jump_segments"] > 0,
        "Altitude: any sample out of bounds": df["alt_n_invalid"] > 0,
        "Altitude: flat trace": df["alt_min"].eq(df["alt_max"]),
        "Meta: negative distance": df["meta_distance"] < 0,
        "Meta: zero distance": df["meta_distance"].eq(0),
        "Meta: duration of 0": df["meta_duration"].eq(0),
        "Meta: duration over one week": df["meta_duration"] > 7 * 86_400,
        "Meta: ascent over 20,000 (sentinel-like)": df["meta_ascent"] > 20_000,
        "Meta: ascent of 0": df["meta_ascent"].eq(0),
        "Timestamps: any negative interval": df["n_dt_negative"] > 0,
        "Timestamps: any repeated second": df["n_dt_zero"] > 0,
        "Timestamps: outside 2007-2018": df["qf_timestamp_out_of_range"],
    }
    return pd.DataFrame([
        {"check": name, "workouts": int(hit.fillna(False).astype(bool).sum()),
         "pct": round(hit.fillna(False).astype(bool).mean() * 100, 3)}
        for name, hit in checks.items()
    ])


def sampling_by_duration(df: pd.DataFrame) -> pd.DataFrame:
    full = df[df["n_timestamp"].eq(500) & (df["span_s"] > 0)]
    edges = [0, 15, 30, 45, 60, 90, 120, 180, 240, 360, 720, 1440]
    bins = pd.cut(full["span_s"] / 60, edges)
    table = full.groupby(bins, observed=True).agg(
        workouts=("id", "size"), median_interval_s=("dt_median_s", "median"),
        span_to_duration=("span_to_duration", "median"), pause_fraction=("pause_fraction", "median"),
    ).reset_index()
    table["span_min"] = table.pop("span_s").astype(str)
    return table[["span_min", "workouts", "median_interval_s", "span_to_duration", "pause_fraction"]].round(3)


def length_table(df: pd.DataFrame) -> pd.DataFrame:
    labels = ["1", "2-99", "100-399", "400-499", "500"]
    bins = pd.cut(df["n_timestamp"], [0, 1, 99, 399, 499, 500], labels=labels)
    runs = df["sport"].eq(RUN_SPORT)
    table = pd.DataFrame({"all_workouts": bins.value_counts().reindex(labels), "runs": bins[runs].value_counts().reindex(labels)})
    table["median_span_min_runs"] = (df[runs].groupby(bins[runs], observed=True)["span_s"].median() / 60).reindex(labels).round(1)
    return table.rename_axis("samples").reset_index()


def unit_population(df: pd.DataFrame) -> pd.DataFrame:
    """Workouts for unit tests: only repeats removed.

    Quality-filtered workouts would be circular, because the rules themselves
    bound these ratios and could hide a separate group of athletes using other units.
    """
    return df[~df["dup_key"] & ~df["dup_content"]]


def unit_checks(df: pd.DataFrame) -> pd.DataFrame:
    usable = unit_population(df)
    rows = []
    def add(name, series):
        s = series.dropna()
        rows.append({
            "test": name, "n": len(s), "p01": s.quantile(.01), "p25": s.quantile(.25), "median": s.median(),
            "p75": s.quantile(.75), "p99": s.quantile(.99),
        })
    add("meta distance / GPS km (workouts)", usable["meta_distance_to_gps"])
    add("meta distance / GPS km (athlete medians)", usable.groupby("userId")["meta_distance_to_gps"].median())
    add("integral of speed over hours / GPS km (workouts)", usable["speed_integral_to_gps"])
    add("integral of speed over hours / GPS km (athlete medians)", usable.groupby("userId")["speed_integral_to_gps"].median())
    add("HR span / meta duration in seconds (workouts)", usable["span_to_duration"])
    ascent = usable[(usable["meta_ascent"] > 20) & (usable["alt_raw_gain"] > 20)]
    add("meta ascent / raw altitude gain (workouts)", ascent["meta_ascent"] / ascent["alt_raw_gain"])
    return pd.DataFrame(rows).round(3)


# Figures --------------------------------------------------------------------

def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_exclusions(table: pd.DataFrame, n_runs: int, n_usable: int, path: Path) -> None:
    rows = table[table["run_primary"] > 0].sort_values("run_primary")
    fig, ax = plt.subplots(figsize=(8, max(2.5, 0.32 * len(rows) + 1)))
    ax.barh(rows["rule"].str.replace("_", " "), rows["run_primary"], color=BLUE, height=0.65)
    for y, value in enumerate(rows["run_primary"]):
        ax.text(value, y, f"  {value:,}", va="center", color=INK, fontsize=9)
    ax.set_xlabel("Runs (each counted under its first failed rule)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Why runs were excluded: {n_usable:,} of {n_runs:,} remain usable")
    ax.margins(x=0.12)
    _save(fig, path)


def fig_clock(solar: pd.DataFrame, path: Path) -> None:
    bands = [b for b, _, _ in LONGITUDE_BANDS]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, band in zip(axes, bands):
        sub = solar[solar["band"].eq(band)]
        for label, color in (("Metadata string", BLUE), ("HR epoch", ORANGE)):
            line = sub[sub["clock"].eq(label)]
            ax.plot(line["solar_hour"] + 0.5, line["share"] * 100, color=color, linewidth=2, label=label)
        n_band = int(sub["n_band"].iloc[0]) if len(sub) else 0
        ax.set_title(f"{band} (n={n_band:,})")
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlabel("Approximate solar hour at start")
    axes[0].set_ylabel("Share of workouts (%)")
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Only the metadata clock gives a day-night pattern in every region", x=0.01, ha="left", fontweight="bold", color=INK)
    _save(fig, path)


def fig_units(df: pd.DataFrame, path: Path) -> None:
    usable = unit_population(df)
    panels = (
        ("Meta distance / GPS path km", usable["meta_distance_to_gps"]),
        ("Integrated speed (per hour) / GPS path km", usable["speed_integral_to_gps"]),
    )
    bins = np.arange(0, 2.01, 0.02)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, (title, values) in zip(axes, panels):
        ax.hist(values.dropna().clip(0, 2), bins=bins, color=BLUE)
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Ratio")
        ax.set_ylabel("Workouts (log scale)")
        top = ax.get_ylim()[1]
        for x, label, height, align, nudge in (
            (0.621, "0.62 if miles", 0.45, "right", -0.015),
            (1.0, "1 if km", 0.45, "left", 0.015),
            (1.609, "1.61 if km read as miles", 0.08, "center", 0),
        ):
            ax.axvline(x, color=MUTED, linewidth=0.9, linestyle=":")
            ax.text(x + nudge, top * height, label, fontsize=8, color=MUTED, ha=align, backgroundcolor=SURFACE)
    _save(fig, path)


def fig_sampling(lengths: pd.DataFrame, sampling: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    axes[0].bar(lengths["samples"], lengths["all_workouts"], color=BLUE, width=0.65)
    for x, value in enumerate(lengths["all_workouts"]):
        axes[0].text(x, value, f"{int(value):,}", ha="center", va="bottom", fontsize=9, color=INK)
    axes[0].set_title("Sequence length is capped at 500, not fixed")
    axes[0].set_xlabel("Samples per workout")
    axes[0].set_ylabel("Workouts")
    axes[0].grid(axis="x", visible=False)
    axes[1].plot(range(len(sampling)), sampling["median_interval_s"], color=BLUE, linewidth=2, marker="o", markersize=5)
    axes[1].set_xticks(range(len(sampling)), sampling["span_min"], rotation=45, ha="right", fontsize=8)
    axes[1].set_title("Longer workouts have coarser samples")
    axes[1].set_xlabel("Workout span in minutes (500-sample workouts)")
    axes[1].set_ylabel("Median interval (s)")
    _save(fig, path)


def fig_sports(sports: pd.DataFrame, path: Path) -> None:
    top = sports.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    excluded = top["workouts"] - top["core_usable"]
    ax.barh(top["sport"], top["core_usable"], color=BLUE, height=0.65, label="Core usable")
    ax.barh(top["sport"], excluded, left=top["core_usable"], color=ORANGE, height=0.65, label="Excluded")
    ax.set_xlabel("Workouts")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    ax.set_title("Workouts in the 10 largest sports")
    _save(fig, path)


def fig_longitudinal(per_athlete: pd.DataFrame, path: Path, cov: CoverageConfig) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    spans = per_athlete["span_days"].clip(upper=2200)
    axes[0].hist(spans, bins=np.arange(0, 2201, 60), color=BLUE)
    axes[0].axvline(cov.six_month_days, color=INK, linewidth=1, linestyle=":")
    axes[0].text(cov.six_month_days + 25, axes[0].get_ylim()[1] * 0.9, "six months", fontsize=9, color=INK)
    axes[0].set_title("First-to-last usable run per athlete")
    axes[0].set_xlabel("Span in days")
    axes[0].set_ylabel("Athletes")
    members = per_athlete[per_athlete["longest_continuous_span_days"] >= cov.six_month_days]
    counts = members[f"comparable_{PRIMARY_TIER}_in_stretch"]
    axes[1].hist(counts[counts > 0], bins=np.logspace(0, np.log10(max(counts.max(), 2) + 1), 25), color=BLUE)
    axes[1].set_xscale("log")
    axes[1].set_title(f"Comparable runs in the continuous stretch ({int((counts == 0).sum())} athletes with 0 not shown)", fontsize=10)
    axes[1].set_xlabel(f"Comparable runs per athlete ({PRIMARY_TIER} tier, log scale)")
    axes[1].set_ylabel("Athletes")
    _save(fig, path)


def fig_calendar(df: pd.DataFrame, path: Path) -> None:
    runs = df.loc[df["is_usable_run"], "start_ts_utc"]
    if runs.empty:
        return
    months = pd.to_datetime(runs, unit="s").dt.to_period("M").value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.bar(months.index.to_timestamp(), months.values, width=25, color=BLUE)
    ax.set_title("Usable runs per calendar month (inferred UTC)")
    ax.set_ylabel("Runs")
    ax.grid(axis="x", visible=False)
    _save(fig, path)


# Report ---------------------------------------------------------------------

def _md(frame: pd.DataFrame) -> str:
    def fmt(value):
        if isinstance(value, (float, np.floating)):
            if np.isnan(value):
                return ""
            return f"{value:,.0f}" if float(value).is_integer() else f"{value:,.3g}" if abs(value) < 100 else f"{value:,.1f}"
        if isinstance(value, (int, np.integer)):
            return f"{value:,}"
        return str(value)
    header = "| " + " | ".join(str(c).replace("_", " ") for c in frame.columns) + " |"
    rule = "|" + "|".join(" --- " for _ in frame.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def build_report(paths: Paths, manifest: dict | None = None) -> Path:
    manifest = manifest or {}
    cov = CoverageConfig()
    _style()
    tables_dir = paths.report_dir / "tables"
    figures_dir = paths.report_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(paths.processed / "workouts.parquet")
    meta = pd.read_parquet(paths.interim / "meta_all.parquet", columns=["userId", "id", "sport"])
    parse_errors = pq.read_table(paths.interim / "parse_errors.parquet").num_rows
    runs = df[df["sport"].eq(RUN_SPORT)]
    usable_runs = df[df["is_usable_run"]]

    clock = clock_evidence(df)
    solar = solar_hours(df)
    sports = sport_summary(df)
    coverage_sports = sport_coverage(df)
    answers, per_athlete = answer_table(df, cov)
    falls = waterfall(df)
    funnel = comparable_funnel(df)
    missing = missingness(df)
    invalid = invalid_values(df)
    sampling = sampling_by_duration(df)
    lengths = length_table(df)
    units = unit_checks(df)
    accounts = pd.read_parquet(paths.processed / "athlete_splits.parquet")
    links = pd.read_parquet(paths.processed / "account_links.parquet")
    ascent = ascent_provenance(df)
    eligibility = eligibility_summary(df)
    splits = split_summary(df, accounts)
    linking = link_sensitivity(links, accounts)
    audit = recording_audit(pd.read_parquet(paths.processed / "recording_pairs.parquet"))

    meta_sports = meta.groupby("sport").size().rename("meta_records").reset_index()
    meta_vs_hr = meta_sports.merge(sports[["sport", "workouts"]].rename(columns={"workouts": "hr_workouts"}), on="sport", how="left")
    meta_vs_hr["hr_workouts"] = meta_vs_hr["hr_workouts"].fillna(0).astype(int)
    meta_vs_hr["hr_share_pct"] = (meta_vs_hr["hr_workouts"] / meta_vs_hr["meta_records"] * 100).round(1)
    meta_vs_hr = meta_vs_hr.sort_values("meta_records", ascending=False)

    for name, table in {
        "answer_six_month_cohorts": answers, "sport_workout_summary": sports,
        "sport_longitudinal_coverage": coverage_sports, "exclusion_waterfall": falls,
        "comparable_funnel": funnel, "missingness": missing, "invalid_values": invalid,
        "sampling_by_duration": sampling, "sequence_lengths": lengths, "unit_checks": units,
        "solar_hour_shares": solar, "meta_vs_hr_by_sport": meta_vs_hr,
        "ascent_provenance": ascent, "eligibility": eligibility, "split_summary": splits,
        "link_sensitivity": linking, "recording_audit": audit,
    }.items():
        table.to_csv(tables_dir / f"{name}.csv", index=False)

    fig_exclusions(falls, len(runs), len(usable_runs), figures_dir / "exclusions_runs.png")
    fig_clock(solar, figures_dir / "clock_solar_hours.png")
    fig_units(df, figures_dir / "unit_checks.png")
    fig_sampling(lengths, sampling, figures_dir / "sampling.png")
    fig_sports(sports, figures_dir / "sports.png")
    fig_longitudinal(per_athlete, figures_dir / "longitudinal.png", cov)
    fig_calendar(df, figures_dir / "calendar.png")

    path = paths.report_dir / "data_quality_report.md"
    path.write_text(_render(df, runs, usable_runs, meta, parse_errors, clock, solar, sports, coverage_sports,
                            answers, falls, funnel, missing, invalid, sampling, lengths, units, meta_vs_hr, manifest, cov,
                            ascent, eligibility, splits, linking, audit))
    return path


def _render(df, runs, usable_runs, meta, parse_errors, clock, solar, sports, coverage_sports, answers, falls, funnel,
            missing, invalid, sampling, lengths, units, meta_vs_hr, manifest, cov,
            ascent, eligibility, splits, linking, audit) -> str:
    pick = lambda tier, cohort: answers[(answers["tier"].eq(tier)) & (answers["cohort"].eq(cohort))].iloc[0]
    span_row, cont_row, own_row = (pick(PRIMARY_TIER, c) for c in ("span", "continuous", "comparable_continuous"))
    columns = ["tier", "cohort", "athletes", "p25", "median", "p75", "max", "athletes_ge_10", "athletes_ge_20", "athletes_ge_30", "athletes_ge_50"]
    primary = next(t for t in COMPARABLE_TIERS if t.name == PRIMARY_TIER)
    n_runs_meta = int(meta["sport"].eq(RUN_SPORT).sum())
    stages = pd.DataFrame([{"stage": k, **v} for k, v in manifest.get("stages", {}).items()])
    hashes = manifest.get("raw_sha256_before") or {}
    hash_lines = "\n".join(f"- `{name}`: `{value}`" for name, value in hashes.items())
    offset = (df["meta_minus_hr_start_s"] / 3600).round(0).value_counts()
    n_offset_7, n_offset_8 = int(offset.get(-7, 0)), int(offset.get(-8, 0))
    tiers_table = pd.DataFrame([
        {"tier": t.name, "span_min": f"{t.min_duration_s / 60:.0f}-{t.max_duration_s / 60:.0f}",
         "speed_kmh": f"{t.min_speed_kmh:.0f}-{t.max_speed_kmh:.0f}", "ascent_source": t.ascent_source,
         "max_ascent_m_per_km": t.max_ascent_m_per_km if t.ascent_source != "none" else np.nan,
         "max_speed_cv": t.max_speed_cv, "max_pause_fraction": t.max_pause_fraction,
         "max_hr_invalid_fraction": t.max_hr_invalid_fraction}
        for t in ALL_TIERS
    ])
    elig = EligibilityConfig()
    eligible = df[df["eligible"]]
    per_athlete_eligible = distribution(eligible.groupby("userId").size())
    both = usable_runs[usable_runs["ascent_meta_status"].eq("present") & usable_runs["ascent_trace_status"].eq("present")]
    trace_to_meta = (both["ascent_trace_m_per_km"] / both["ascent_meta_m_per_km"]).median()
    links_used = linking[linking["in_use"].eq("yes")].iloc[0]
    split_cfg, audit_cfg = SplitConfig(), RecordingAuditConfig()
    return f"""# FitRec data-quality report

Generated by `python -m fitrec.cli run`. All figures come from the pipeline outputs.
This report describes data coverage and quality. It makes no statement about any
person's fitness, health, or performance, and no model was trained.

Filters are frozen at **{FILTER_VERSION}**; definitions and rationale are in `docs/filters.md`.

## 1. Answer

**How many athletes have at least six months of usable running workouts, and how many
comparable workouts are available per athlete?**

"Six months" and "comparable" are research choices, so both are stated explicitly and
varied in section 8. These six-month cohorts are **descriptive only**: they are chosen
using each athlete's whole history. Prediction points are selected causally instead
(section 9).

| Six-month definition | Athletes | Comparable runs per athlete, {PRIMARY_TIER} tier (p25 / median / p75) | With at least 20 comparable runs |
| --- | --- | --- | --- |
| **Span:** first to last usable run at least {cov.six_month_days:.1f} days apart | **{span_row.athletes:,}** | {span_row.p25:g} / {span_row['median']:g} / {span_row.p75:g} | {span_row.athletes_ge_20:,} |
| **Continuous:** a stretch of that length with no gap over {cov.continuous_max_gap_days:.0f} days (counts inside the stretch) | **{cont_row.athletes:,}** | {cont_row.p25:g} / {cont_row['median']:g} / {cont_row.p75:g} | {cont_row.athletes_ge_20:,} |
| **Comparable-continuous:** the same, on comparable runs alone | **{own_row.athletes:,}** | {own_row.p25:g} / {own_row['median']:g} / {own_row.p75:g} | {own_row.athletes_ge_20:,} |

The continuous definition is the most defensible for tracking change over time: a span
alone can be met by two runs six months apart.

**Comparable means similar recording structure and terrain within one athlete. It does
not mean equal effort or conditions.** Intensity, heat, wind, surface, fatigue, and
health are not controlled. This dataset has no laboratory VO2 max values, so nothing
here can validate a fitness estimate, and a change in heart rate against speed can't be
read as a change in VO2 max.

Funnel: {len(df):,} HR workouts, {len(runs):,} labelled `run`, {len(usable_runs):,} usable,
{int(usable_runs[f'comparable_{PRIMARY_TIER}'].sum()):,} comparable ({PRIMARY_TIER}), from {usable_runs['userId'].nunique():,} athletes with any usable run.

## 2. Corrections to prior assumptions about this dataset

| Assumption | What the data shows |
| --- | --- |
| Sequences contain 500 samples | {int(df['n_timestamp'].eq(500).sum()):,} workouts ({df['n_timestamp'].eq(500).mean() * 100:.1f}%) have 500. The rest have 1 to 499. 500 is a cap. |
| Sequences include speed | Only {int(df['has_speed'].sum()):,} workouts ({df['has_speed'].mean() * 100:.1f}%) have a `speed` field. |
| HR `timestamp` is true UTC | It isn't. See section 4: it carries a +7/+8 hour shift relative to the metadata clock. |
| Metadata covers the same workouts | {len(meta):,} metadata records from {meta['userId'].nunique():,} athletes; {n_runs_meta:,} are runs, and {len(runs):,} of those have HR. |

## 3. Inputs, join, and missing data

Records parsed: {len(df):,} HR (expected {EXPECTED_HR_WORKOUTS:,}), {len(meta):,} metadata (expected {EXPECTED_META_RECORDS:,}). Athletes in HR: {df['userId'].nunique():,} (expected {EXPECTED_HR_ATHLETES:,}). Parse errors: {parse_errors:,}.

Join on `(userId, id)`: {len(df):,} rows retained, {int(df['has_meta'].sum()):,} matched, {int((~df['has_meta']).sum()):,} unmatched. `sport` agrees in {int(df['sport_agrees'].sum()):,} and `gender` in {int(df['gender_agrees'].sum()):,}. Repeated keys: {int(df['dup_key'].sum()):,} in HR, {int(meta.duplicated(['userId', 'id']).sum()):,} in metadata.

{_md(missing)}

Weather is too sparse to act as a control: temperature is missing for {df['weather_temperature'].isna().mean() * 100:.1f}% of workouts. Missing values stay null and nothing is imputed.

Metadata and HR coverage for the largest sports:

{_md(meta_vs_hr.head(10))}

## 4. Timestamps

**Clock.** The two files give different start times for the same workout: the metadata string minus the HR epoch is -7 h for {n_offset_7:,} workouts and -8 h for {n_offset_8:,}, with no other values.

- *Relation:* reading the metadata time as Los Angeles wall-clock time reproduces the HR epoch exactly for {clock['n_exact']:,} of {clock['n']:,} workouts. {clock['n_dst_unresolvable']:,} fall in hours that don't resolve uniquely at a DST change, and {clock['n_mismatch']:,} disagree.
- *Direction:* starts expressed in approximate solar time show a plausible overnight trough only under the metadata clock, in all three longitude bands.

![Solar hour](figures/clock_solar_hours.png)

**Conclusion, inferred and undocumented:** the metadata strings are true UTC, and the HR epochs appear to be those values converted as if they were US Pacific local time. The pipeline keeps both unchanged and uses `start_ts_utc` (metadata) across workouts. Within-workout intervals are unaffected except for workouts crossing a US DST change: {int((~df['ts_intervals_agree']).sum()):,} workouts have intervals that disagree between files, and all are excluded. Athlete local time remains unknown.

**Irregular sampling.** Intervals are never assumed. Workouts at the 500 cap span the whole session rather than being cut off (span/duration is near 1), and their interval grows with duration, so the time resolution differs between short and long workouts.

![Sampling](figures/sampling.png)

{_md(lengths)}

{_md(sampling)}

## 5. Units

The [dataset page](https://mcauleylab.ucsd.edu/public_datasets/gdrive/fitrec/FitRec-Project.html) does not state units, so these are empirical inferences. The tests use all workouts apart from exact repeats, because quality rules bound these same ratios and would make the check circular.

{_md(units)}

![Units](figures/unit_checks.png)

| Field | Inference | Confidence |
| --- | --- | --- |
| `distance` | km: ratio to haversine path is near 1, and no group of athletes sits near the 0.62 a mile unit would give | High |
| `speed` | km/h: its integral over hours is near the km path; about 2% high at the median | High, for the {df['has_speed'].mean() * 100:.0f}% that have it |
| `duration` | seconds: ratio to the timestamp span is near 1 | High |
| `heart_rate` | beats per minute: values and ranges fit | High, not documented |
| `altitude`, `ascent` | Same unit as each other, probably metres; a metres-versus-feet error would not be detectable from this ratio alone | Moderate |
| `temperature` | Probably Celsius from its range (-26 to 42) | Moderate, unused here |
| `calories`, `hydration` | Unknown | Unused here |

`speed` availability changes over time, so GPS-derived speed is the consistent choice across a history. It is stored separately (`gps_*` columns) from the raw field, and it is itself affected by GPS noise and by sampling coarseness.

## 6. Invalid values and duplicates

{_md(invalid)}

Exact content repeats (same athlete, different id): {int(df['dup_content'].sum()):,}, keeping the lowest id. Content under more than one athlete: {int(df['dup_across_athletes'].sum()):,} workouts from {df.loc[df['dup_across_athletes'], 'userId'].nunique():,} accounts, all excluded because they can't be attributed to one person. Further recordings overlapping an earlier workout by at least half their span: {int(df['qf_overlaps_earlier_workout'].sum()):,}.

Sessions separated by a short gap (for example intervals or warm-up files) are not merged or excluded.

## 7. Exclusions

Every workout stays in `workouts.parquet` with one `qf_*` flag per rule, and `exclusions.parquet` has one row per failed rule. `primary` is the first failed rule in order, and `any` counts every failure.

![Exclusions](figures/exclusions_runs.png)

{_md(falls)}

Core usable: {int(df['is_core_usable'].sum()):,}. GPS usable: {int(df['is_gps_usable'].sum()):,}. Usable runs: {len(usable_runs):,}.

## 8. Comparable runs and sensitivity

Tier definitions (fixed in `config.py`, not fitted to the data). The `primary_*_ascent`
tiers are the primary tier with a different ascent source, kept for sensitivity analysis only:

{_md(tiers_table)}

**Ascent provenance.** Metadata ascent and altitude-trace ascent are stored separately
(`ascent_meta_*`, `ascent_trace_*`), each with a status, and neither is rescaled. Where
both are present, trace ascent is a median {trace_to_meta:.2f} times the metadata value,
so the two aren't interchangeable. The primary, loose, and strict tiers require metadata
ascent with status `present`. A metadata zero is not usable, because it often means not
recorded. Usable runs by status (rows: metadata, columns: trace):

{_md(ascent)}

Usable runs failing each criterion (criteria overlap):

{_md(funnel)}

Six-month cohorts across tiers. Counts are comparable runs per athlete: all of them for `span`, inside the stretch for `continuous` and `comparable_continuous`.

{_md(answers[columns])}

![Longitudinal](figures/longitudinal.png)

![Calendar](figures/calendar.png)

## 9. Prediction eligibility and athlete splits

**Eligibility uses only earlier workouts.** A `{elig.tier}` comparable run starting at
time t is an eligible prediction point if at least {elig.min_prior_in_window} of the
athlete's earlier `{elig.tier}` comparable runs *ended* within the {elig.window_days:g} days
before t, and the latest of them ended at most {elig.max_days_since_prior:g} days before t.
Later workouts never affect it.

{_md(eligibility)}

Eligible prediction points per athlete: p25 {per_athlete_eligible['p25']:g}, median {per_athlete_eligible['median']:g}, p75 {per_athlete_eligible['p75']:g}, max {per_athlete_eligible['max']:g}.

**Linked accounts.** Two accounts are linked if they share identical workout content or
have at least {links_used.min_shared_starts} workout(s) starting within {LinkConfig().max_start_diff_s:g} s and
{LinkConfig().max_start_distance_km * 1000:g} m of each other. Links are transitive and every workout is
considered, whatever its quality. Such accounts may be one person, a shared device, or
people running together, and the data can't tell these apart. Group structure under
other thresholds:

{_md(linking)}

**Splits.** Whole link groups go to a final test set ({split_cfg.test_fraction:.0%}) or to
train, and train groups are then divided into {split_cfg.cv_folds} cross-validation folds.
Both steps balance eligible athletes (accounts with any eligible workout). Groups are placed
largest first into the part furthest below target, with ties ordered by a salted hash.
No link group crosses the test boundary or a fold.

{_md(splits)}

**Recording audit.** Independently of the linkage threshold, every cross-account pair of
workouts with a co-located start, identical full content, or an identical HR or GPS
stream (ignoring timestamps) is compared sample by sample after time alignment.
*Near-identical* means at least {audit_cfg.near_identical_min_overlap:.0%} overlap, median track
distance at most {audit_cfg.near_identical_max_track_m:g} m, and mean absolute HR difference at most
{audit_cfg.near_identical_max_hr_mad_bpm:g} bpm. *Together* means at least {audit_cfg.together_min_overlap:.0%} overlap and track
within {audit_cfg.together_max_track_m:g} m with different HR. The pipeline stops if any identical or
near-identical pair crosses the test boundary or two folds.

{_md(audit)}

Pairs below the threshold that cross a split are recordings of different people at the
same time and place (`together`, `colocated`). They share route and conditions, not physiology.

## 10. Summaries by sport

Workout-level (sport as labelled; `treadmill running` and `orienteering` are separate from `run`):

{_md(sports.head(20))}

Longitudinal coverage of core-usable workouts, retrospective:

{_md(coverage_sports.head(20))}

Full tables, including all sports, are in `reports/tables/`.

![Sports](figures/sports.png)

## 11. Limitations

- **No ground truth.** No lab VO2 max, body mass, age, or maximum heart rate, so absolute VO2 max can't be validated from this data alone.
- **Selection.** Only athletes and workouts with recorded HR appear, in a dataset assembled for a different purpose. {len(runs):,} of {n_runs_meta:,} metadata runs have HR, for reasons not documented. Results don't generalize to a wider population, and {(df['gender'].eq('male').mean() * 100):.0f}% of workouts are labelled male.
- **Survivorship.** A six-month criterion selects people who kept training and recording, so those cohorts are descriptive only. Causal eligibility avoids using the future, but it still requires a recent history of comparable runs, so prediction points come from people already training regularly.
- **Linking is approximate.** Shared starts can't separate one person from a training partner, one person on two devices can look like two people running together, and accounts with no GPS or no overlapping workouts can't be linked at all. Full list: `docs/filters.md`, section 7.
- **Comparable is structural.** Effort, heat, wind, surface, fatigue, illness, and medication are uncontrolled, and sport labels are user-entered.
- **Device effects.** HR straps, GPS units, and apps change over time and aren't recorded. Altitude noise differs by device, so ascent is uneven as a terrain measure.
- **Time resolution varies** with workout duration because of the 500-sample cap.
- **Thresholds are judgement calls.** They are fixed in advance and varied only through the tiers shown; the pause and ascent rules were corrected after an audit found faults in the first version, as described in `docs/assumptions.md`.
- **The clock explanation is inferred.** The match is exact, but no source documents it.
- **Retrospective tables.** Coverage tables use later data and must not be used as model features. The `*_prior_*` and `recorded_runs_prior_n` columns only look backward.
- **Weather** is mostly missing and of unknown origin.

## 12. Provenance

Raw SHA-256:

{hash_lines}

Runtime by stage (workers: {manifest.get('workers', 'n/a')}). The final hash check and totals are in `data/manifest.json`.

{_md(stages) if len(stages) else 'Not available.'}

Packages: {manifest.get('packages', {})}. Python {manifest.get('python', 'n/a')}.
"""
