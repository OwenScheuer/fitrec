# Assumptions and uncertainties

Results are in `reports/data_quality_report.md`, and thresholds in `src/fitrec/config.py`.

## Findings that differ from the project brief

- **500 samples is a cap, not a constant.** About 26% of workouts have fewer, and some have 1.
- **`speed` is absent from about 80% of workouts**, and its availability rises over time.
  GPS-derived speed is stored separately, in `gps_*` columns.
- **The HR `timestamp` is not true UTC.** See the next section.
- **HR workouts are a subset.** About a third of the runs in the metadata have HR, and the
  reason isn't documented.

## Inferred, not documented

| Claim | Evidence | Remaining doubt |
| --- | --- | --- |
| HR epochs equal the metadata clock converted as if it were US Pacific local time | Exact for every workout whose time resolves uniquely; no mismatches | Mechanism is a deduction |
| Metadata strings are true UTC | Plausible overnight trough in solar time across three longitude bands; HR epochs have none | Solar time is approximate, and comes from longitude |
| `distance` is km | Ratio to haversine path is about 1, with no separate group of athletes near 0.62 | Low |
| `speed` is km/h | Its integral over hours is about 1.02 times the km path | Low; only tested where present |
| `duration` is seconds | Ratio to timestamp span is about 1 | Low |
| `altitude` and `ascent` are metres | Same unit as each other, by their ratio | Metres versus feet isn't distinguishable this way |
| `temperature` is Celsius | Range only | Moderate; not used |
| `calories`, `hydration` units | None | Unknown; not used |
| 500-sample sequences span the whole workout | Span/duration about 1; interval grows with duration | The decimation method is unknown |

## Time

- `start_ts_utc` (metadata clock) is the axis across workouts. Raw values in both files are
  kept unchanged.
- Within a workout, intervals come from HR timestamps and are never assumed fixed. They
  match the metadata intervals except where a workout crosses a US DST change, and those
  workouts are excluded.
- Athlete local time is unknown, so no time-of-day feature is derived.

## No use of future information

- Thresholds are constants. None is a dataset quantile or per-athlete statistic.
- Per-workout measurements use only that workout's samples.
- `*_prior_*`, `*_days_since_*`, and `recorded_runs_prior_n` count strictly earlier workouts.
  A test confirms that adding later workouts doesn't change them.
- `overlaps_earlier_workout` compares only with earlier workouts, and has the same test.
- **Retrospective, descriptive only:** `coverage_athlete_sport.parquet` and the report's
  six-month cohorts. They must not select training or evaluation data. Prediction points
  are selected by `eligible`, which counts only runs that ended before the prediction time.
- **Splits** keep linked accounts together, and an audit confirms no identical or near-identical
  recording crosses the test boundary or a fold (`docs/filters.md`, sections 6 and 7). Linking uses
  whole histories, which is acceptable for designing a split, but link groups are not features.
- `duplicate_content` keeps the lowest id and `duplicate_across_athletes` looks across all
  workouts. Both use the full file, which is acceptable for removing repeats but wouldn't
  be available to a live system.

## Definitions chosen

Frozen at v2; full definitions, rationale, and counts are in [`filters.md`](filters.md).

- **Usable run:** sport label is exactly `run`; passes every core and GPS rule; at least
  10 minutes; moving speed of 3 to 25 km/h. `treadmill running` and `orienteering` are
  excluded and reported separately.
- **Six months:** 182.625 days, either first to last run (`span`) or as a stretch with no gap
  over 60 days (`continuous`). Descriptive only.
- **Comparable:** three tiers on span, speed, metadata ascent rate, speed variability, pauses,
  and HR validity, plus three ascent-sensitivity variants of the primary tier. **This is
  structural similarity. It doesn't establish equal effort or conditions, and changes in HR
  versus speed among comparable runs don't imply changes in VO2 max.**
- **Ascent:** metadata and altitude-trace ascent are kept separate with status columns.
  Trace ascent is about 1.8 times metadata ascent where both exist; that ratio is not
  validated and is never applied.
- **Eligible prediction point:** see `filters.md`, section 5.

HR limits (30 to 230) are bounds on plausible sensor readings, not statements about anyone's
physiology. Rationale for other limits:

| Threshold | Rationale |
| --- | --- |
| 100 samples minimum | Runs below this have a median span of about 3 minutes |
| 45 km/h run segment limit | Above peak human sprint speed, so treated as a GPS error |
| 3 to 25 km/h run speed | Below is likely walking or stationary; above exceeds sustained elite pace, likely a mislabelled ride |
| 1 hour maximum gap, 24 hour maximum span | Likely separate activities, or a device left recording |
| 0.5 to 2 distance ratio | Wide on purpose, to catch gross conflicts only |
| 50% overlap | A second recording of one activity; short overlaps are kept |

## Changes made after inspecting the data

The rules were corrected after an audit of the first full run. These are listed so that
readers can judge the risk of data-dependent choices. Tier thresholds were not changed, and
none of these changes was chosen by its effect on the cohort counts.

1. **Pause rule.** A fixed 30 s limit marked long, coarsely sampled workouts as paused. The
   limit is now the larger of 30 s and three times the workout's median interval.
2. **Time axis.** Moved from HR epochs to the metadata clock, after the clock analysis.
3. **New rules.** `duplicate_across_athletes`, `overlaps_earlier_workout`, and
   `timestamp_files_disagree`.
4. **Ascent.** A value of 0 is often 'not recorded'. At first it fell back to the altitude
   trace, but the trace runs about 1.8 times higher, so v1 keeps the sources separate and
   the main tiers require metadata ascent. The fallback survives only as a sensitivity tier.
5. **Unit checks.** First run on filtered data, which was circular; now on all non-repeated workouts.

## Known limitations

- No lab VO2 max, body mass, age, or maximum heart rate.
- Effort, heat, wind, surface, fatigue, illness, and medication aren't controlled.
- Sport labels are user-entered. Devices change over time and aren't recorded.
- Time resolution depends on workout duration, which may affect GPS-derived measures.
- GPS-derived speed variability includes GPS noise.
- Raw altitude gain is noisy, and differs by device, so ascent is an imperfect terrain measure.
- The overlap rule keeps the earlier recording, which isn't necessarily the better one.
- Accounts sharing content may be one person, or a shared device. All copies are excluded.
