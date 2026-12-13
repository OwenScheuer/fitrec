# Data dictionary

Column reference for `data/processed/workouts.parquet`. `usable_runs.parquet` holds the same
columns for usable runs, without `qf_*`, `meta_url`, and `weather_json`. Missing values are null.

## Identity and source

| Column | Meaning |
| --- | --- |
| `userId`, `id` | Athlete and workout ids; together, the join key |
| `sport`, `gender` | From the HR file, as labelled |
| `source_line`, `meta_source_line` | 0-based line in each raw file |
| `seq_shard` | File in `data/interim/hr_sequences/` holding the raw sequences |
| `seq_fingerprint` | Hash of raw timestamps, HR, GPS, and altitude |
| `has_meta`, `meta_key_count` | Join result, and occurrences of the key in the metadata |

## Sequences and time

| Column | Meaning |
| --- | --- |
| `n_timestamp`, `n_heart_rate`, `n_latitude`, `n_longitude`, `n_altitude`, `n_speed` | Lengths; `n_speed` is null when absent |
| `has_speed`, `lengths_aligned`, `speed_length_aligned` | Presence and alignment |
| `start_ts_utc` | **Use this across workouts.** Inferred true UTC start (metadata clock), epoch s |
| `ts_first`, `ts_last`, `ts_min`, `ts_max` | Raw HR epochs (+7/+8 h shift; see assumptions) |
| `span_s`, `dt_median_s`, `dt_p95_s`, `dt_max_s` | Observed span and intervals, s |
| `n_dt_zero`, `n_dt_negative`, `n_ts_nonfinite` | Timestamp problems |
| `meta_minus_hr_start_s` | Metadata start minus HR start, s |
| `ts_intervals_agree`, `n_timestamp_agrees`, `sport_agrees`, `gender_agrees` | File agreement |

## Heart rate

Fractions and counts use the instrument bounds in `config.py`.

| Column | Meaning |
| --- | --- |
| `hr_min`, `hr_max`, `hr_mean_samples`, `hr_n_unique` | From valid samples |
| `hr_mean_time_weighted` | Trapezoidal mean over actual intervals |
| `hr_invalid_fraction` | Share of samples that are invalid |
| `hr_n_zero`, `hr_n_below_min`, `hr_n_above_max`, `hr_n_nonfinite`, `hr_n_noninteger` | Counts |

## GPS-derived (computed here, not recorded by the device)

| Column | Meaning |
| --- | --- |
| `gps_path_km`, `gps_path_km_nojump` | Haversine path, km; the second drops jump segments |
| `gps_speed_overall_kmh`, `gps_speed_moving_kmh` | Over the whole span; over moving segments only |
| `gps_moving_s`, `pause_fraction` | Moving time; share of span not moving |
| `gps_speed_cv` | Variation of speed in 60 s bins after 5 minutes; null if under 5 bins |
| `gps_invalid_fraction`, `gps_n_invalid`, `gps_n_zero_zero` | Invalid coordinates |
| `gps_jump_fraction`, `gps_n_jump_segments`, `gps_n_segments` | Segments above the sport's limit |
| `gps_lat_first`, `gps_lon_first` | First valid position. **Potentially identifying** |

## Altitude and raw speed

| Column | Meaning |
| --- | --- |
| `alt_min`, `alt_max`, `alt_net`, `alt_raw_gain` | Source units, probably metres. Gain is unsmoothed and noisy |
| `alt_invalid_fraction`, `alt_n_invalid` | Outside the plausible bounds |
| `speed_field_min`, `speed_field_max`, `speed_field_mean_samples` | Raw `speed` field |
| `speed_field_integral_per_hour` | Integral of speed over hours; km only if speed is km/h |
| `speed_n_negative`, `speed_n_nonfinite` | Counts |

## Metadata

| Column | Meaning |
| --- | --- |
| `meta_duration` | Probably seconds (see assumptions) |
| `meta_distance` | Probably km |
| `meta_ascent`, `meta_descent` | Probably metres. 0 often means not recorded; sentinel-like values exist |
| `meta_calories`, `meta_hydration` | Units unknown |
| `weather_json` | Weather as recorded, lossless |
| `weather_type`, `weather_temperature`, `weather_humidity`, `weather_wind_speed`, `weather_wind_direction` | Parsed values, mostly null; units undocumented |
| `meta_n_timestamp`, `meta_ts_first`, `meta_ts_last`, `meta_ts_delta_hash`, `meta_ts_parse_failures` | Metadata timestamp digest |
| `span_to_duration`, `meta_distance_to_gps`, `speed_integral_to_gps` | Cross-check ratios |

## Quality

| Column | Meaning |
| --- | --- |
| `qf_<rule>` | True if the workout fails that rule; rules are listed in `quality.py` |
| `first_exclusion_reason`, `n_exclusion_reasons` | First failed rule, and how many failed |
| `dup_key`, `dup_content`, `dup_across_athletes` | Duplicate markers |
| `is_core_usable` | Passes timestamp, HR, and duplicate rules, for any sport |
| `is_gps_usable` | Also passes GPS rules |
| `is_usable_run` | Also labelled `run` and passes run rules |
| `comparable_loose`, `comparable_primary`, `comparable_strict` | Usable run meeting that tier; all require metadata ascent |
| `comparable_primary_meta_or_trace_ascent`, `comparable_primary_trace_ascent`, `comparable_primary_none_ascent` | Primary tier with another ascent source; sensitivity analysis only |
| `ascent_meta_m_per_km`, `ascent_meta_status` | Metadata ascent over GPS path km; status `present`, `missing`, `zero`, `no_distance`, or `implausible` |
| `ascent_trace_m_per_km`, `ascent_trace_status` | Altitude-trace gain over GPS path km, unscaled; status as above plus `flat` |
| `ascent_fallback_source` | Source the meta-or-trace tier used: `meta`, `trace`, or `none` |

## History (causal: strictly earlier workouts only)

| Column | Meaning |
| --- | --- |
| `sport_prior_n`, `sport_days_since_prior`, `sport_days_since_first`, `sport_prior_n_90d` | Among core-usable workouts of the same sport |
| `usable_run_*` | Same, among usable runs |
| `comparable_run_*` | Same, among primary-tier comparable runs |
| `recorded_runs_prior_n` | Earlier runs in the metadata, with or without HR |
| `elig_prior_n_window` | Primary-tier comparable runs that ended in the 182.625 days before this run started (primary-tier runs only) |
| `elig_days_since_prior_end` | Days from the latest such run's end to this run's start |
| `eligible` | Eligible prediction point (`filters.md`, section 5) |

## Splits

| Column | Meaning |
| --- | --- |
| `link_group` | Lowest `userId` among transitively linked accounts; the account's own id if unlinked |
| `split` | `train` or `test` (final, group-disjoint), the same for a whole link group |
| `cv_fold` | Grouped CV fold 0 to 4 within train; -1 in test |

`account_links.parquet` lists candidate account pairs (`a` < `b`) with `n_colocated_starts`
and `n_identical_workouts`; `athlete_splits.parquet` has `userId`, `link_group`, `group_size`, `split`, `cv_fold`.
`recording_pairs.parquet` has one row per cross-account workout pair: evidence (`colocated_start`,
`same_content`, `same_hr_stream`, `same_gps_stream`), `overlap`, `track_m`, `hr_mad_bpm`, `relation`,
and each side's group, split, fold, usability, and eligibility.
