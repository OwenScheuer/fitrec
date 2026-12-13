// Which uploaded runs the model may use: the frozen v2 quality rules and the primary
// "comparable run" tier, ported from src/fitrec/sequences.py, quality.py and config.py.
// Statistics are computed on the run after thinning to 500 points, as for the training data.
// demo/web/check-quality.mjs holds every decision to the Python pipeline on Owen's runs.
//
// Left out on purpose, because they only make sense for the Endomondo files:
//   timestamp_out_of_range (recorded 2007-2019: the model only sees time differences),
//   no_meta_match, sport_disagrees, timestamp_files_disagree, duplicate_across_athletes.
// The summary values (duration, distance, ascent) come from the .fit session message.

const Q = {
  minSamples: 100, maxNonpositiveDtFraction: 0.05, maxGapS: 3600, maxSpanS: 86400, minSpanS: 60,
  hrMin: 30, hrMax: 230, maxHrInvalid: 0.10, minHrUnique: 5,
  maxGpsInvalid: 0.10, maxGpsJump: 0.05, maxAltInvalid: 0.10, altMin: -500, altMax: 9000,
  maxPlausibleAscent: 500, minSpanToDuration: 0.5, minDistanceRatio: 0.5, maxDistanceRatio: 2.0,
  maxOverlapFraction: 0.5, jumpSpeedKmh: 45,
};
const RUN = { minSpanS: 600, minMeanSpeed: 3, maxMeanSpeed: 25 };
const PRIMARY = { minDuration: 1200, maxDuration: 5400, minSpeed: 6, maxSpeed: 20, maxAscent: 15,
  maxSpeedCv: 0.30, maxPause: 0.10, maxHrInvalid: 0.05 };
const COV = { pauseDtS: 30, pauseDtMedianMultiple: 3, pauseSpeedKmh: 2, speedBinS: 60, warmupExcludeS: 300 };
const EARTH_RADIUS_KM = 6371.0088;

const num = (v) => (v === null || v === undefined ? NaN : Number(v));
const rad = (d) => (d * Math.PI) / 180;
function haversineKm(lat1, lon1, lat2, lon2) {
  const p1 = rad(lat1), p2 = rad(lat2);
  let h = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin((rad(lon2) - rad(lon1)) / 2) ** 2;
  if (!Number.isNaN(h)) h = Math.min(Math.max(h, 0), 1);
  return 2 * EARTH_RADIUS_KM * Math.asin(Math.sqrt(h));
}
function median(a) {
  const s = [...a].sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
// "~(x <= limit)": a missing value fails, as in the pipeline.
const over = (x, limit) => !(x <= limit);

// binned_speed_cv: CV of speed in 60 s elapsed bins after a 5 min warm-up; null under 5 bins.
function binnedSpeedCv(elapsed, km, seconds) {
  const keep = elapsed.map((e) => e >= COV.warmupExcludeS);
  if (!keep.some(Boolean)) return null;
  const bins = [];
  elapsed.forEach((e, i) => { if (keep[i]) bins.push([Math.floor(e / COV.speedBinS), km[i], seconds[i]]); });
  const lo = Math.min(...bins.map((b) => b[0]));
  const totKm = new Map(), totS = new Map();
  for (const [b, k, s] of bins) {
    totKm.set(b - lo, (totKm.get(b - lo) ?? 0) + k);
    totS.set(b - lo, (totS.get(b - lo) ?? 0) + s);
  }
  const speeds = [];
  for (const [b, s] of [...totS.entries()].sort((x, y) => x[0] - y[0])) {
    if (s >= COV.speedBinS / 2) speeds.push((totKm.get(b) / s) * 3600);
  }
  if (speeds.length < 5) return null;
  const mean = speeds.reduce((a, v) => a + v, 0) / speeds.length;
  const sd = Math.sqrt(speeds.reduce((a, v) => a + (v - mean) ** 2, 0) / speeds.length);
  return mean > 0 ? sd / mean : null;
}

export function runStats(run) {
  const ts = run.ts.map(num), hr = run.hr.map(num), lat = run.lat.map(num), lon = run.lon.map(num), alt = run.alt.map(num);
  const n = ts.length, s = {};
  s.n = n;
  s.ts_ok = ts.every(Number.isFinite);
  const diffs = ts.slice(1).map((t, i) => t - ts[i]);
  s.span_s = n ? ts[n - 1] - ts[0] : NaN;
  s.n_dt_zero = diffs.filter((d) => d === 0).length;
  s.n_dt_negative = diffs.filter((d) => d < 0).length;
  s.dt_max_s = diffs.length ? Math.max(...diffs) : NaN;

  const validHr = hr.map((h) => Number.isFinite(h) && h >= Q.hrMin && h <= Q.hrMax);
  s.hr_invalid_fraction = n ? 1 - validHr.filter(Boolean).length / n : NaN;
  s.hr_n_unique = new Set(hr.filter((_, i) => validHr[i])).size;

  const zero = lat.map((v, i) => v === 0 && lon[i] === 0);
  const validGps = lat.map((v, i) => Number.isFinite(v) && Number.isFinite(lon[i]) && Math.abs(v) <= 90 &&
    Math.abs(lon[i]) <= 180 && !zero[i]);
  s.gps_invalid_fraction = n ? 1 - validGps.filter(Boolean).length / n : NaN;
  s.gps_jump_fraction = s.gps_path_km_nojump = s.pause_fraction = s.gps_speed_moving_kmh = s.gps_speed_cv = null;
  if (s.ts_ok && n >= 2) {
    const idx = [];
    for (let i = 0; i < n - 1; i++) if (validGps[i] && validGps[i + 1] && diffs[i] > 0) idx.push(i);
    if (idx.length) {
      const km = idx.map((i) => haversineKm(lat[i], lon[i], lat[i + 1], lon[i + 1]));
      const sec = idx.map((i) => diffs[i]);
      const kmh = km.map((k, j) => (k / sec[j]) * 3600);
      const jump = kmh.map((v) => v > Q.jumpSpeedKmh);
      const pauseDt = Math.max(COV.pauseDtS, COV.pauseDtMedianMultiple * median(sec));
      const moving = kmh.map((v, j) => !jump[j] && sec[j] <= pauseDt && v >= COV.pauseSpeedKmh);
      const movingS = sec.reduce((a, v, j) => a + (moving[j] ? v : 0), 0);
      s.gps_jump_fraction = jump.filter(Boolean).length / jump.length;
      s.gps_path_km_nojump = km.reduce((a, v, j) => a + (jump[j] ? 0 : v), 0);
      if (s.span_s > 0) s.pause_fraction = Math.min(Math.max(1 - movingS / s.span_s, 0), 1);
      if (movingS > 0) {
        s.gps_speed_moving_kmh = (km.reduce((a, v, j) => a + (moving[j] ? v : 0), 0) / movingS) * 3600;
        const mi = moving.map((m, j) => (m ? j : -1)).filter((j) => j >= 0);
        s.gps_speed_cv = binnedSpeedCv(mi.map((j) => ts[idx[j]] - ts[0]), mi.map((j) => km[j]), mi.map((j) => sec[j]));
      }
    }
  }
  const validAlt = alt.map((a) => Number.isFinite(a) && a >= Q.altMin && a <= Q.altMax);
  s.alt_invalid_fraction = n ? 1 - validAlt.filter(Boolean).length / n : NaN;
  return s;
}

// The first failed rule (pipeline order) or null, then the primary-tier comparable check.
// `summary`: {duration_s, distance_km, ascent_m} from the file's session message.
export function screen(run, summary) {
  const s = runStats(run);
  const nDt = s.n - 1 > 0 ? s.n - 1 : NaN;
  const spanToDuration = summary.duration_s > 0 ? s.span_s / summary.duration_s : NaN;
  const km = s.gps_path_km_nojump > 0 ? s.gps_path_km_nojump : NaN;
  const distRatio = km > 0 && summary.distance_km != null ? summary.distance_km / km : NaN;
  const rules = [
    ["too_few_samples", s.n < Q.minSamples],
    ["timestamp_invalid", !s.ts_ok],
    ["timestamp_nonmonotonic", s.n_dt_negative > 0],
    ["timestamp_repeats", s.n_dt_zero / nDt > Q.maxNonpositiveDtFraction],
    ["span_too_short", s.span_s < Q.minSpanS],
    ["span_too_long", s.span_s > Q.maxSpanS],
    ["gap_too_large", s.dt_max_s > Q.maxGapS],
    ["span_short_vs_duration", spanToDuration < Q.minSpanToDuration],
    ["hr_invalid_fraction", over(s.hr_invalid_fraction, Q.maxHrInvalid)],
    ["hr_low_variability", s.hr_n_unique < Q.minHrUnique],
    ["gps_invalid_fraction", over(s.gps_invalid_fraction, Q.maxGpsInvalid)],
    ["gps_jump_fraction", over(s.gps_jump_fraction ?? NaN, Q.maxGpsJump)],
    ["altitude_invalid_fraction", over(s.alt_invalid_fraction, Q.maxAltInvalid)],
    ["distance_disagrees", distRatio < Q.minDistanceRatio || distRatio > Q.maxDistanceRatio],
    ["run_too_short", s.span_s < RUN.minSpanS],
    ["run_speed_out_of_range", !(s.gps_speed_moving_kmh >= RUN.minMeanSpeed && s.gps_speed_moving_kmh <= RUN.maxMeanSpeed)],
  ];
  const failed = rules.find(([, bad]) => bad);
  const reason = failed ? failed[0] : null;

  // Primary tier. Ascent uses the summary value; zero or missing means "unknown" and fails.
  const a = summary.ascent_m, rate = a / km;
  const ascentKnown = a != null && Number.isFinite(a) && a > 0 && Number.isFinite(km) && !(rate > Q.maxPlausibleAscent);
  const tier = [
    ["duration", !(s.span_s >= PRIMARY.minDuration && s.span_s <= PRIMARY.maxDuration)],
    ["speed", !(s.gps_speed_moving_kmh >= PRIMARY.minSpeed && s.gps_speed_moving_kmh <= PRIMARY.maxSpeed)],
    ["ascent_unknown", !ascentKnown],
    ["ascent", ascentKnown && rate > PRIMARY.maxAscent],
    ["speed_variability", over(s.gps_speed_cv ?? NaN, PRIMARY.maxSpeedCv)],
    ["pauses", over(s.pause_fraction ?? NaN, PRIMARY.maxPause)],
    ["hr_validity", over(s.hr_invalid_fraction, PRIMARY.maxHrInvalid)],
  ].filter(([, bad]) => bad).map(([k]) => k);
  return { stats: s, reason, tierFailures: tier, comparable: reason === null && tier.length === 0 };
}

// Second recordings of the same activity: drop a run sharing at least half its span with an
// earlier kept run (quality.overlap_flags), scanning in start order. Input: screened runs.
export function dropOverlaps(runs) {
  const order = [...runs].sort((x, y) => x.start - y.start || (x.id ?? 0) - (y.id ?? 0));
  let latestEnd = -Infinity;
  for (const r of order) {
    if (r.reason !== null) continue;
    const shared = Math.min(r.start + r.span, latestEnd) - r.start;
    if (shared > 0 && shared >= Q.maxOverlapFraction * r.span) { r.reason = "overlaps_earlier_workout"; r.comparable = false; }
    else latestEnd = Math.max(latestEnd, r.start + r.span);
  }
  return runs;
}

// Human words for each reason, shown next to a run the model can't use.
export const REASON_TEXT = {
  too_few_samples: "too short a recording", timestamp_invalid: "broken timestamps",
  timestamp_nonmonotonic: "timestamps go backwards", timestamp_repeats: "too many repeated timestamps",
  span_too_short: "under a minute", span_too_long: "over a day", gap_too_large: "a gap of over an hour",
  span_short_vs_duration: "recording much shorter than the activity", hr_invalid_fraction: "too much missing heart rate",
  hr_low_variability: "heart rate barely changes", gps_invalid_fraction: "too much missing GPS",
  gps_jump_fraction: "GPS jumps", altitude_invalid_fraction: "broken altitude",
  distance_disagrees: "distance and GPS disagree", run_too_short: "under 10 minutes",
  run_speed_out_of_range: "too slow or fast for a run", overlaps_earlier_workout: "a second recording of the same run",
  duration: "not 20 to 90 minutes", speed: "average pace outside 6 to 20 km/h", ascent_unknown: "no climb recorded",
  ascent: "too hilly: over 15 m of climb per km", speed_variability: "pace too uneven (intervals or stops)",
  pauses: "too many pauses", hr_validity: "too much missing heart rate",
};
