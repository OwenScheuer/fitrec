# Frozen filters: v2 (2026-11-07)

These definitions are frozen. Values live in `src/fitrec/config.py`, and
`tests/test_frozen.py` fails if any of them changes without a version bump. Every
threshold is a judgement call made before modelling. None was fitted to an outcome,
but all were chosen after inspecting this dataset (see `assumptions.md`, "Changes made
after inspecting the data"). Counts come from the run of 2026-11-07, and
`reports/data_quality_report.md` regenerates them.

To change a filter: bump `FILTER_VERSION`, add a section below saying what changed and
why, update the hash in `tests/test_frozen.py`, and rerun the pipeline.

## 1. Usable run

The sport label is exactly `run`. The run passes every core and GPS rule in
`quality.py`, spans at least 10 minutes, and has a moving speed of 3 to 25 km/h.

Result: **100,371 runs from 843 athletes** (of 117,902 labelled `run`).

## 2. Comparable tiers

Comparable means **structurally similar within one athlete**: similar duration, pace
range, terrain, steadiness, pauses, and signal quality. It does not mean equal effort
or conditions. A missing value fails its criterion.

| Criterion | Measure | Loose | **Primary** | Strict | Rationale for primary |
| --- | --- | --- | --- | --- | --- |
| Duration | Elapsed span, including pauses | 15-120 min | **20-90 min** | 30-60 min | Short runs are dominated by HR lag at the start; long runs by HR drift at constant pace. 90 min keeps the sampling interval at about 11 s or less under the 500-sample cap |
| Speed | Moving speed from GPS | 5-22 km/h | **6-20 km/h** | 7-18 km/h | Below is walking or run-walk; above is beyond sustained recreational pace. In practice a sanity bound: 98% of usable runs are 6.1-16.1 km/h |
| Ascent | Metadata ascent per GPS km | ≤ 25 | **≤ 15 m/km** | ≤ 10 | Climbing raises effort at a given speed. 15 m/km is about a 1.5% average climb |
| Ascent known | Metadata ascent status is `present` | required | **required** | required | See section 3 |
| Speed variability | CV of speed in 60 s bins, after the first 5 min | ≤ 0.40 | **≤ 0.30** | ≤ 0.20 | Removes interval sessions, where HR lags speed. Loose by design: 95% of runs are ≤ 0.26 |
| Pauses | Share of span not moving | ≤ 0.20 | **≤ 0.10** | ≤ 0.05 | HR recovers during stops |
| HR validity | Share of samples outside 30-230 bpm | ≤ 0.10 | **≤ 0.05** | ≤ 0.02 | Stricter than the core rule (0.10); in practice a sanity bound |

Results, from 100,371 usable runs:

| Tier | Runs | Athletes |
| --- | --- | --- |
| Loose | 65,924 | 808 |
| **Primary** | **45,715** | **777** |
| Strict | 18,877 | 677 |

## 3. Ascent provenance

Two ascent sources are stored side by side and never combined into one value:

- `ascent_meta_m_per_km` and `ascent_meta_status`: metadata `ascent` over the GPS path.
- `ascent_trace_m_per_km` and `ascent_trace_status`: summed altitude gain from the
  workout's own trace over the GPS path.

Status values: `present`, `missing`, `zero`, `no_distance`, `implausible` (above 500 m/km,
or negative), and for the trace `flat` (no altitude signal). The raw `meta_ascent` and
altitude samples are unchanged.

Where both sources are present, trace ascent is a median **1.80 times** metadata ascent,
probably because altitude noise adds to the raw gain. That ratio has not been validated
as a conversion, so **neither source is rescaled**.

**Primary, loose, and strict require metadata ascent with status `present`.** A metadata
zero is not usable, because it often means 'not recorded' and can't be told apart from
a flat route. This excludes 15,497 usable runs (15,022 zero, 243 missing, 232 implausible),
and may under-represent genuinely flat routes or devices that don't report ascent.

Sensitivity tiers, identical to primary except for the ascent source:

| Tier | Ascent source | Runs | Athletes |
| --- | --- | --- | --- |
| `primary` | Metadata only | 45,715 | 777 |
| `primary_meta_or_trace_ascent` | Metadata; the trace only where metadata is missing or zero, unscaled (`ascent_fallback_source` records which) | 54,284 | 791 |
| `primary_trace_ascent` | Trace only, unscaled | 42,999 | 730 |
| `primary_none_ascent` | No ascent criterion | 65,560 | 813 |

The two sources are on different scales, so the fallback tier mixes them. It is for
sensitivity analysis only.

## 4. Six-month cohorts: descriptive only

Each athlete's runs are split wherever two are more than 60 days apart. **Continuous**
means the longest stretch covers at least 182.625 days. These cohorts use the athlete's
whole history, including the future, so they describe the data and must not select
training or evaluation data.

With primary-tier comparable runs counted inside the stretch: **509 athletes**, median
53 per athlete (p25 22, p75 94), and 393 athletes with at least 20.

## 5. Prediction eligibility: causal

A primary-tier comparable run starting at time t is an **eligible prediction point** if:

- at least **10** of the athlete's earlier primary-tier comparable runs **ended** in the
  182.625 days before t; and
- the latest of them ended at most **60** days before t.

Only runs that have finished by t count, so a run still in progress at t doesn't.
Later workouts never change eligibility, and a test checks this. The 10-run minimum gives
a baseline of several comparable runs; the 60-day recency limit mirrors the gap used
for continuity. Both are judgement calls.

Result: **35,065 eligible workouts from 520 athletes**; per athlete p25 14, median 44,
p75 90.

Columns: `elig_prior_n_window`, `elig_days_since_prior_end`, `eligible`.

## 6. Linked accounts and splits

**Linking.** Two accounts are linked if either holds:

- they share identical workout content (same `seq_fingerprint`); or
- they have at least **5** pairs of workouts starting within **300 s** and **250 m** of
  each other.

Links are transitive (connected components), and every workout counts, whatever its
quality.

| Minimum shared starts | Multi-account groups | Accounts in them | Largest group |
| --- | --- | --- | --- |
| 1 | 45 | 436 | 289 |
| 2 | 44 | 247 | 88 |
| 3 | 40 | 169 | 31 |
| **5 (in use)** | **32** | **87** | **10** |

**Split.** First, whole link groups go to a **final test set (15%)** or to train. Then
train groups are divided into **5 grouped cross-validation folds**. Both steps balance
**eligible athletes** (accounts with at least one eligible workout). Groups are placed
largest first, each into the part furthest below its target; ties are ordered by a hash
salted with `fitrec-split-v2` (folds use `fitrec-split-v2:cv`). Groups with no eligible
athlete are placed by hash alone. The result doesn't depend on row order.

There is no separate validation set; model selection uses the folds. **The test set is
for a single final evaluation only.**

| Part | Link groups | Athletes with usable runs | Usable runs | Primary comparable | Eligible workouts | Eligible athletes |
| --- | --- | --- | --- | --- | --- | --- |
| **Test** | 154 | 129 | 13,716 | 6,697 | 5,149 | **78** |
| Fold 0 | 180 | 145 | 20,094 | 8,623 | 6,695 | 89 |
| Fold 1 | 180 | 145 | 18,018 | 8,209 | 6,366 | 89 |
| Fold 2 | 168 | 132 | 15,688 | 7,258 | 5,562 | 88 |
| Fold 3 | 187 | 145 | 17,913 | 7,966 | 6,187 | 88 |
| Fold 4 | 180 | 147 | 14,942 | 6,962 | 5,106 | 88 |
| Train (all folds) | 895 | 714 | 86,655 | 39,018 | 29,916 | 442 |

Columns: `split` (`train` or `test`) and `cv_fold` (0 to 4 in train, -1 in test), on
`athlete_splits.parquet`, `workouts.parquet`, and `usable_runs.parquet`.

## 7. Recording audit

Separately from linking, every cross-account workout pair with any of the following
is compared sample by sample after time alignment:

- a co-located start (any number, including below the linkage threshold);
- identical full content; or
- an identical HR stream or GPS track, ignoring timestamps. HR streams with fewer than 5
  distinct values, and GPS tracks that never move, are skipped because they match trivially.

| Relation | Rule | Pairs | Account pairs | In different link groups | Cross test | Cross folds |
| --- | --- | --- | --- | --- | --- | --- |
| Identical | Same content, HR stream, or GPS track | 427 | 7 | 0 | 0 | 0 |
| Near-identical | ≥ 80% time overlap, median track ≤ 25 m, mean HR difference ≤ 3 bpm | 208 | 5 | 0 | 0 | 0 |
| Together | ≥ 50% overlap, median track ≤ 50 m, HR differs | 612 | 85 | 65 | 9 | 45 |
| Co-located | Shared start, tracks diverge | 2,255 | 1,400 | 1,673 | 540 | 854 |

**The pipeline stops if any identical or near-identical pair crosses the test boundary
or two folds.** None does: every such pair is already inside one link group.
The thresholds sit in a gap in the data: among pairs with matching tracks, 631 differ
in HR by at most 1 bpm on average and only 68 more by up to 8 bpm.

Pairs that do cross are different heart rates at the same time and place. Of those
crossing, 24 `together` and 965 `co-located` pairs are both usable runs; 9 and 300
involve an eligible workout. They share route, weather, and possibly pace, not
physiology. This is a small exposure to shared conditions, which is accepted.

Output: `recording_pairs.parquet` (one row per pair, with evidence, metrics, relation,
and each side's group, split, and fold).

### Limitations of the linkage heuristic

- **Linkage needs overlap in time and place.** One person with two accounts used in
  different periods, or without GPS, is not linked unless content is copied.
- **The threshold is a count, not a probability.** Five shared starts separates
  regular training partners from race fields, but a household that runs together
  four times stays unlinked, and a large running club may link people with no other
  relationship.
- **HR difference can't separate people from devices.** One person recording one run
  on two devices (for example a chest strap and an optical sensor) into two accounts
  would show matching tracks with different HR, and be classed `together`, not
  `near_identical`.
- **Near-copies that alter both streams are missed.** A copy re-uploaded with a shifted
  clock *and* resampled HR and GPS matches no hash and no co-located start.
- **First GPS point and 500-sample decimation.** Starts use the first GPS fix, which can
  be late or wrong; comparisons interpolate decimated sequences, so short-lived
  differences are invisible.
- **Shared conditions remain.** Unlinked people who ran together share route and weather
  across splits.
- **Whole-history design.** Linking and the split use every account's full history.
  That is acceptable for designing the split, but `link_group`, `split`, and `cv_fold`
  must never be features.

## 8. Remaining leakage risks

- Account linking has the limitations listed in section 7.
- The cross-account duplicate rule excludes workouts using copies elsewhere in the file,
  which a live system wouldn't know about (716 workouts).
- The sampling interval is about duration / 500, so pause and variability measures
  depend on the whole run's length. That's fine looking back, but not for predicting
  during a run.
- Thresholds were set after inspecting the full dataset, including what is now the test
  set. No outcome was used, but the test set is not untouched by design decisions.

## Version history

- **v2 (2026-11-07):** linkage threshold raised from 1 to 5 shared starts; single 70/15/15
  split replaced by a 15% group-disjoint final test set plus 5 grouped CV folds within
  train; balancing on eligible athletes instead of athletes with usable runs; recording
  audit added, and the pipeline stops on a strict violation. Filters for usable runs,
  comparable tiers, ascent, and eligibility are unchanged from v1.

- **v1 (2026-11-07):** first frozen version. Compared with the unversioned rules:
  metadata and trace ascent kept separate, with status columns; main tiers require metadata
  ascent; sensitivity tiers added; causal eligibility; linked-account splits.
