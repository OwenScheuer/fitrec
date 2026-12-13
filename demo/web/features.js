// Display-only extras: heart-rate zones and hill/stop tags. None of this feeds the model.

// Five zones as % of max heart rate (the common 50/60/70/80/90 scheme).
export const ZONE_EDGES = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
// The usual watch colours: grey, blue, green, orange, red. The blue is lighter than the
// personalised line's so the two don't read as one thing.
export const ZONE_COLORS = ["#8e8e93", "#64d2ff", "#30d158", "#ff9f0a", "#ff453a"];

export function zoneOf(hr, max) {
  if (!(hr > 0) || !(max > 0)) return -1;
  const f = hr / max;
  if (f < ZONE_EDGES[0]) return -1;                  // below zone 1: resting / walking
  for (let z = 4; z >= 0; z--) if (f >= ZONE_EDGES[z]) return z;
  return -1;
}

export function zoneBands(max) {
  return ZONE_EDGES.slice(0, 5).map((lo, z) => ({ lo: lo * max, hi: ZONE_EDGES[z + 1] * max, color: ZONE_COLORS[z], label: `Z${z + 1}` }));
}

// Minutes in each zone, weighted by the time each sample covers.
export function timeInZones(t, hr, max) {
  const out = [0, 0, 0, 0, 0];
  for (let i = 1; i < t.length; i++) {
    const z = zoneOf(hr[i], max);
    if (z >= 0) out[z] += Math.max(t[i] - t[i - 1], 0);
  }
  return out;
}

// Hills: 60 s grade at least 3% for a minute or more, climbing at least 8 m.
// Stops and slowdowns: 30 s speed under 70% of the run's typical speed for 15 s or more, ignoring the first
// and last minute (starting and finishing aren't stops). Under 4 km/h at the slowest it's a stop.
export function tagSegments(p, alt) {
  const t = p.t, n = t.length, end = t.at(-1), out = [];
  const spans = (test, minLen) => {
    const s = [];
    let a = -1;
    for (let i = 0; i <= n; i++) {
      const on = i < n && test(i);
      if (on && a < 0) a = i;
      if (!on && a >= 0) { if (t[i - 1] - t[a] >= minLen) s.push([a, i - 1]); a = -1; }
    }
    for (let k = s.length - 1; k > 0; k--) if (t[s[k][0]] - t[s[k - 1][1]] < 0.5) { s[k - 1][1] = s[k][1]; s.splice(k, 1); }
    return s;
  };
  for (const [a, b] of spans((i) => p.grade[i] >= 0.03, 1)) {
    const climb = Number.isFinite(alt?.[b]) && Number.isFinite(alt?.[a]) ? Math.round(alt[b] - alt[a]) : null;
    if (climb >= 8) out.push({ kind: "hill", x0: t[a], x1: t[b], i0: a, i1: b, climb, text: `Hill +${climb} m` });
  }
  const moving = p.speed30.filter((v, i) => Number.isFinite(v) && t[i] > 1).sort((a, b) => a - b);
  const typical = moving[Math.floor(moving.length / 2)] ?? 0;
  for (const [a, b] of spans((i) => t[i] > 1 && t[i] < end - 1 && p.speed30[i] < 0.7 * typical, 1 / 4)) {
    let lo = Infinity;
    for (let i = a; i <= b; i++) lo = Math.min(lo, p.speed30[i]);
    out.push({ kind: "stop", x0: t[a], x1: t[b], i0: a, i1: b, text: lo < 4 ? "Stop" : "Slowed" });
  }
  return out.sort((a, b) => a.x0 - b.x0);
}

// Route "Climb" view: steepness from the model's own 60 s grade input, down in blues, up in orange and red.
export const GRADE_BINS = [
  { lt: -0.04, color: "#64d2ff", label: "Steep down" },
  { lt: -0.015, color: "#8fbfd6", label: "Down" },
  { lt: 0.015, color: "#8e8e93", label: "Flat" },
  { lt: 0.04, color: "#ff9f0a", label: "Up" },
  { lt: Infinity, color: "#ff453a", label: "Steep up" },
];
export const gradeColor = (g) => (Number.isFinite(g) ? GRADE_BINS.find((b) => g < b.lt).color : GRADE_BINS[2].color);

// Distance covered by each sample (km), from the GPS track, scaled so the end matches the watch's
// own total when the file has one. Gaps in GPS carry the last value forward.
export function cumKm(lat, lon, totalKm = null) {
  const R = 6371.0088, rad = Math.PI / 180, out = new Array(lat.length).fill(0);
  let d = 0, pi = -1;
  for (let i = 0; i < lat.length; i++) {
    if (Number.isFinite(lat[i]) && Number.isFinite(lon[i]) && !(lat[i] === 0 && lon[i] === 0)) {
      if (pi >= 0) {
        const a = Math.sin(((lat[i] - lat[pi]) * rad) / 2) ** 2 +
          Math.cos(lat[pi] * rad) * Math.cos(lat[i] * rad) * Math.sin(((lon[i] - lon[pi]) * rad) / 2) ** 2;
        d += 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
      }
      pi = i;
    }
    out[i] = d;
  }
  const k = totalKm > 0 && d > 0 ? totalKm / d : 1;
  return out.map((v) => v * k);
}

// One line of facts about a run, for telling runs apart.
export function runStats(run, p, km) {
  const dist = run.summary?.distance_km ?? km.at(-1), secs = run.summary?.duration_s ?? (run.ts.at(-1) - run.ts[0]);
  let a = 0, w = 0;
  p.w.forEach((wi, i) => { if (p.hr[i] > 30) { a += wi * p.hr[i]; w += wi; } });
  const pace = dist > 0 ? secs / dist : NaN;
  return { dist, secs, pace, avgHr: w > 0 ? a / w : NaN, climb: run.summary?.ascent_m ?? null };
}
