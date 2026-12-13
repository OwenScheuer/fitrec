// FitRec heart-rate model (Exp 008 dry run, development fold 0) for the browser.
// A line-for-line port of demo/standalone.py; demo/web/check.mjs holds it to the Python output.
// Everything runs on the visitor's device: no run data is sent anywhere.
//
//   const bundle = await loadBundle(await (await fetch("hr_bundle_web.json")).json());
//   const results = predict(runs, bundle);   // runs: [{id, ts, hr, lat, lon, alt}], thinned
//
// NumPy semantics kept on purpose: NaN sorts after every bin edge, 0 * NaN is NaN, and values
// the Python casts to float32 are rounded with Math.fround at the same points.

const f32 = Math.fround;
export const CAP = 500;

// ---- helpers ---------------------------------------------------------------------------

function decodeF32(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new Float32Array(bytes.buffer);
}

export function loadBundle(raw) {
  const b = structuredClone(raw);
  b.settings.speed_bands_kmh = b.settings.speed_bands_kmh.map((v) => (v === null ? Infinity : v));
  for (const net of b.nets) {
    for (const layer of net.layers) {
      layer.W = typeof layer.W === "string" ? decodeF32(layer.W) : Float32Array.from(layer.W);
      layer.b = typeof layer.b === "string" ? decodeF32(layer.b) : Float32Array.from(layer.b);
    }
  }
  return b;
}

// np.searchsorted(edges, x, side="right"): count of edges <= x; NaN goes past the end.
function binRight(edges, x) {
  if (Number.isNaN(x)) return edges.length;
  let lo = 0, hi = edges.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (edges[mid] <= x) lo = mid + 1; else hi = mid;
  }
  return lo;
}

function nanToNum(v) {
  if (Number.isNaN(v)) return 0;
  if (v === Infinity) return Number.MAX_VALUE;
  if (v === -Infinity) return -Number.MAX_VALUE;
  return v;
}

const num = (v) => (v === null || v === undefined ? NaN : Number(v));
const rad = (d) => (d * Math.PI) / 180;

function haversineKm(lat1, lon1, lat2, lon2, R) {
  const p1 = rad(lat1), p2 = rad(lat2), l1 = rad(lon1), l2 = rad(lon2);
  let h = Math.sin((p2 - p1) / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin((l2 - l1) / 2) ** 2;
  if (!Number.isNaN(h)) h = Math.min(Math.max(h, 0), 1);
  return 2 * R * Math.asin(Math.sqrt(h));
}

// Round half to even, as np.round.
function roundHalfEven(x) {
  const r = Math.round(x);
  return Math.abs(x % 1) === 0.5 && r % 2 !== 0 ? r - 1 : r;
}

// Positions kept when a run has more than `cap` points: evenly spaced (own_runs.garmin_records).
export function thin(n, cap = CAP) {
  if (n <= cap) return Array.from({ length: n }, (_, i) => i);
  const step = (n - 1) / (cap - 1);
  const out = [];
  for (let j = 0; j < cap; j++) {
    const v = j === cap - 1 ? n - 1 : roundHalfEven(j * step);
    if (out.length === 0 || out[out.length - 1] !== v) out.push(v);
  }
  return out;
}

// erf to ~1e-15 (W. J. Cody's rational approximations are overkill; this series/continued
// fraction pair is plenty for float32 GELU).
function erf(x) {
  const ax = Math.abs(x);
  if (ax < 2.5) {
    // Maclaurin series
    let sum = ax, term = ax;
    const x2 = ax * ax;
    for (let n = 1; n < 60; n++) {
      term *= -x2 / n;
      const add = term / (2 * n + 1);
      sum += add;
      if (Math.abs(add) < 1e-17 * Math.abs(sum)) break;
    }
    return Math.sign(x) * (2 / Math.sqrt(Math.PI)) * sum;
  }
  // erfc continued fraction (Lentz), accurate for |x| >= 2.5
  let f = ax, C = ax, D = 0;
  for (let n = 1; n < 200; n++) {
    const a = n / 2;
    D = ax + a * D; D = D === 0 ? 1e-300 : D; D = 1 / D;
    C = ax + a / C; C = C === 0 ? 1e-300 : C;
    const delta = C * D;
    f *= delta;
    if (Math.abs(delta - 1) < 1e-16) break;
  }
  const erfc = Math.exp(-ax * ax) / (f * Math.sqrt(Math.PI));
  return Math.sign(x) * (1 - erfc);
}

const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));

// ---- 1. per-sample inputs (features.build_inputs, hr_scoring_weights) ---------------------

function ewm(x, dt, tau) {
  const out = new Float64Array(x.length);
  let state = 0;
  for (let i = 0; i < x.length; i++) {
    if (!Number.isNaN(x[i])) state = state + (1 - Math.exp(-dt[i] / tau)) * (x[i] - state);
    out[i] = state;
  }
  return out;
}

function runSamples(run, b) {
  const f = b.settings.feature, R = b.settings.earth_radius_km;
  const ts = run.ts.map(num), hr = run.hr.map(num);
  const lat = run.lat.map(num), lon = run.lon.map(num), alt = run.alt.map(num);
  const n = ts.length;
  const speed = new Float64Array(n).fill(NaN), grade = new Float64Array(n).fill(NaN);
  const dtFull = new Float64Array(n);
  for (let i = 1; i < n; i++) {
    const dt = ts[i] - ts[i - 1];
    const km = haversineKm(lat[i - 1], lon[i - 1], lat[i], lon[i], R);
    let sp = dt > 0 ? (km / dt) * 3600 : NaN;
    const jump = sp > f.jump_speed_kmh;
    if (jump) sp = NaN;
    const m = km * 1000;
    let g = !jump && m >= f.min_grade_distance_m ? (alt[i] - alt[i - 1]) / m : NaN;
    if (!Number.isNaN(g)) g = Math.min(Math.max(g, -f.max_abs_grade), f.max_abs_grade);
    speed[i] = sp; grade[i] = g;
    dtFull[i] = dt > 0 ? dt : 0;
  }
  const [t30, t120, t600] = f.speed_taus_s, [t60, t300] = f.grade_taus_s;
  const v30 = ewm(speed, dtFull, t30), v120 = ewm(speed, dtFull, t120), v600 = ewm(speed, dtFull, t600);
  const g60 = ewm(grade, dtFull, t60), g300 = ewm(grade, dtFull, t300);
  const X = [], w = new Float64Array(n), elapsed = new Float64Array(n), hr32 = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const el = (ts[i] - ts[0]) / 60;
    X.push([el, el * el, v30[i], v120[i], v600[i], v120[i] ** 2, g60[i], g300[i], g60[i] * v120[i], v600[i] * el].map(f32));
    const before = i > 0 ? Math.max(ts[i] - ts[i - 1], 0) : 0;
    const after = i < n - 1 ? Math.max(ts[i + 1] - ts[i], 0) : 0;
    const ok = hr[i] >= f.hr_min_bpm && hr[i] <= f.hr_max_bpm;
    w[i] = f32(ok ? (before + after) / 2 : 0);
    elapsed[i] = f32(el);
    hr32[i] = f32(hr[i]);
  }
  let first = -1;
  for (let i = 0; i < n; i++) {
    const ok = Number.isFinite(lat[i]) && Number.isFinite(lon[i]) && Math.abs(lat[i]) <= 90 &&
      Math.abs(lon[i]) <= 180 && !(lat[i] === 0 && lon[i] === 0);
    if (ok) { first = i; break; }
  }
  return {
    id: run.id, X, hr: hr32, w, elapsed, start: ts[0], end: ts[0] + (ts[n - 1] - ts[0]),
    lat0: first >= 0 ? lat[first] : NaN, lon0: first >= 0 ? lon[first] : NaN,
  };
}

function ridge(r, X) {
  return X.map((x) => {
    let s = r.coef[0];
    for (let j = 0; j < x.length; j++) s += nanToNum((x[j] - r.mean[j]) / r.scale[j]) * r.coef[j + 1];
    return s;
  });
}

// ---- 2. history tokens (history.workout_summaries, history_index, relation_features) -------

function summary(s, bands) {
  const n = s.w.length, nb = bands.length - 1;
  const wmean = (v, wt) => {
    let num = 0, den = 0;
    for (let i = 0; i < n; i++) { num += wt[i] * v[i]; den += wt[i]; }
    return [den > 0 ? num / den : NaN, den];
  };
  const speed = s.X.map((x) => x[3]), grade = s.X.map((x) => x[6]);
  let elMax = -Infinity;
  for (const e of s.elapsed) if (e > elMax) elMax = e;
  const [hrMean, total] = wmean(s.hr, s.w);
  let early = wmean(s.hr, s.w.map((wi, i) => wi * (s.elapsed[i] >= 5 && s.elapsed[i] < 15 ? 1 : 0)))[0];
  let late = wmean(s.hr, s.w.map((wi, i) => wi * (s.elapsed[i] >= elMax - 15 ? 1 : 0)))[0];
  const band = speed.map((v) => binRight(bands, v) - 1);
  const hrB = [], shareB = [];
  for (let k = 0; k < nb; k++) {
    const [mb, tb] = wmean(s.hr, s.w.map((wi, i) => wi * (band[i] === k ? 1 : 0)));
    hrB.push(tb > 0 ? mb : hrMean);
    shareB.push(total > 0 ? tb / total : NaN);
  }
  if (Number.isNaN(early)) early = hrMean;
  if (Number.isNaN(late)) late = hrMean;
  return [hrMean, early, late, ...hrB, wmean(speed, s.w)[0], wmean(grade, s.w)[0], elMax, ...shareB];
}

function priors(runs, i, b) {
  const s = b.settings, ends = runs.map((r) => r.end), start = runs[i].start;
  const hi = binRight(ends, start), lo = binRight(ends, start - s.window_days * 86400);
  const idx = [];
  for (let j = hi - 1; j >= Math.max(lo, hi - s.max_tokens); j--) idx.push(j);
  const rel = idx.map((j) => {
    const age = Math.max((start - ends[j]) / 86400, 0);
    let d = haversineKm(runs[i].lat0, runs[i].lon0, runs[j].lat0, runs[j].lon0, s.earth_radius_km);
    if (!Number.isFinite(d)) d = 50;
    return [Math.log1p(age), Math.log1p(Math.min(d, 50)), d <= s.route_radius_km ? 1 : 0];
  });
  return { idx, rel, nWindow: hi - lo };
}

// ---- 3. history features (boosting.workout_features); T >= 1 here -------------------------

function historyFeatures(tok, rel, decay, nb) {
  const F = { hr_mean: 0, hr_early: 1, hr_late: 2, speed_mean: 3 + nb, grade_mean: 4 + nb, duration_min: 5 + nb };
  const T = tok.length;
  const omega = rel.map((r) => Math.exp(-Math.expm1(r[0]) / decay));
  const same = rel.map((r) => (r[2] > 0.5 ? 1 : 0));
  const total = omega.reduce((a, v) => a + v, 0);
  const wmean = (col, wt = omega) => {
    let num = 0, den = 0;
    for (let t = 0; t < T; t++) { num += wt[t] * tok[t][col]; den += wt[t]; }
    return den > 0 ? num / den : NaN;
  };
  const out = {};
  for (const name of ["speed_mean", "grade_mean", "duration_min"]) out[`w_${name}`] = wmean(F[name]);
  for (let k = 0; k < nb; k++) out[`w_share_band${k}`] = wmean(6 + nb + k);
  for (const name of ["hr_mean", "hr_early", "hr_late"]) out[`w_${name}`] = wmean(F[name]);
  for (let k = 0; k < nb; k++) out[`w_hr_band${k}`] = wmean(3 + k);
  out.newest_speed_mean = tok[0][F.speed_mean];
  out.newest_hr_mean = tok[0][F.hr_mean];
  out.log_n_prior = Math.log1p(T);
  out.log_age_newest = rel[0][0];
  out.share_same_start = same.reduce((a, v) => a + v, 0) / T;
  out.same_start_hr_mean = wmean(F.hr_mean, omega.map((o, t) => o * same[t]));
  out._band_share = [], out._band_hr = [];
  for (let k = 0; k < nb; k++) {
    let timeB = 0, hrSum = 0;
    for (let t = 0; t < T; t++) {
      const sh = nanToNum(tok[t][6 + nb + k]), bh = nanToNum(tok[t][3 + k]);
      timeB += omega[t] * sh;
      hrSum += omega[t] * sh * bh;
    }
    out._band_share.push(total > 0 ? timeB / total : NaN);
    out._band_hr.push(timeB > 0 ? hrSum / timeB : NaN);
  }
  return out;
}

// ---- 4. matching models A and B (matching.py) -----------------------------------------------

const gridShape = (g) => [g.speed_edges.length + 1, g.grade_edges.length + 1, g.elapsed_edges.length + 1];

function cells(g, s) {
  const [, nG, nE] = gridShape(g);
  return s.X.map((x, i) =>
    (binRight(g.speed_edges, x[3]) * nG + binRight(g.grade_edges, x[6])) * nE + binRight(g.elapsed_edges, s.elapsed[i]));
}

function profile(cell, resid, w, nCells) {
  const time = new Float64Array(nCells), rsum = new Float64Array(nCells);
  for (let i = 0; i < cell.length; i++) {
    if (w[i] > 0) { time[cell[i]] += w[i]; rsum[cell[i]] += w[i] * resid[i]; }
  }
  let total = 0;
  for (const v of time) total += v;
  if (!(total > 0)) total = 1;
  return [time.map((v) => f32(v / total)), rsum.map((v) => f32(v / total))];
}

function smooth(A, shape, bw) {
  let out = Float64Array.from(A);
  const strides = [shape[1] * shape[2], shape[2], 1];
  for (let axis = 0; axis < 3; axis++) {
    const n = shape[axis], h = bw[axis];
    if (!(h > 0 && n > 1)) continue;
    const K = [];
    for (let i = 0; i < n; i++) { K.push([]); for (let j = 0; j < n; j++) K[i].push(Math.exp(-0.5 * ((i - j) / h) ** 2)); }
    const next = new Float64Array(out.length), st = strides[axis];
    for (let c = 0; c < out.length; c++) {
      const pos = Math.floor(c / st) % n, base = c - pos * st;
      let s = 0;
      for (let i = 0; i < n; i++) s += out[base + i * st] * K[i][pos];
      next[c] = s;
    }
    out = next;
  }
  return out;
}

function matching(g, m, P, Q, rel, k) {
  const shape = gridShape(g), nC = shape[0] * shape[1] * shape[2];
  const S = new Float64Array(nC), Rr = new Float64Array(nC);
  for (let t = 0; t < P.length; t++) {
    const om = Math.exp(-Math.expm1(rel[t][0]) / m.decay_days) * (rel[t][2] > 0.5 ? m.route_weight : 1);
    for (let c = 0; c < nC; c++) { S[c] += om * P[t][c]; Rr[c] += om * Q[t][c]; }
  }
  let sS = 0, sR = 0;
  for (let c = 0; c < nC; c++) { sS += S[c]; sR += Rr[c]; }
  const o = sR / (sS + k);
  const Ss = smooth(S, shape, m.bandwidths), Rs = smooth(Rr, shape, m.bandwidths);
  const est = Ss.map((sv, c) => o + (Rs[c] - o * sv) / (sv + m.kappa));
  return { est, sup: Ss, off: o };
}

// ---- 5. MLP (nets.SampleModel, exact GELU) ----------------------------------------------------

function mlp(net, z) {
  let h = z;
  net.layers.forEach((layer, li) => {
    const [nOut, nIn] = layer.shape, next = new Array(nOut);
    for (let o = 0; o < nOut; o++) {
      let s = 0;
      for (let i = 0; i < nIn; i++) s += layer.W[o * nIn + i] * h[i];
      let v = f32(s + layer.b[o]);
      if (li < net.layers.length - 1) v = f32(gelu(v));
      next[o] = v;
    }
    h = next;
  });
  return h[0] * net.hr_std + net.hr_mean;
}

// ---- 6. everything together -------------------------------------------------------------------

// Predictions for every run with at least one earlier run in the window, oldest first.
export function predict(runsIn, b) {
  const s = b.settings, bands = s.speed_bands_kmh, nb = bands.length - 1;
  const runs = runsIn.map((r) => runSamples(r, b))
    .sort((x, y) => x.end - y.end || (x.id ?? 0) - (y.id ?? 0));
  const ga = s.grid_a, gb = s.grid_b;
  const na = gridShape(ga).reduce((a, v) => a * v), nbC = gridShape(gb).reduce((a, v) => a * v);
  for (const r of runs) {
    r.fit3 = ridge(b.fit3, r.X); r.fit4 = ridge(b.fit4, r.X);
    r.tok = summary(r, bands);
    const resid = r.hr.map((h, i) => h - r.fit3[i]);
    r.ca = cells(ga, r); r.cb = cells(gb, r);
    [r.pa, r.qa] = profile(r.ca, resid, r.w, na);
    [r.pb, r.qb] = profile(r.cb, resid, r.w, nbC);
  }
  const { mean, std, missing } = b.prep;
  const out = [];
  runs.forEach((r, i) => {
    const { idx, rel, nWindow } = priors(runs, i, b);
    if (nWindow < 1) return;
    const tok = idx.map((j) => runs[j].tok);
    const wf = historyFeatures(tok, rel, s.token_decay_days, nb);
    const A = matching(ga, s.match_a, idx.map((j) => runs[j].pa), idx.map((j) => runs[j].qa), rel, b.k);
    const B = matching(gb, s.match_b, idx.map((j) => runs[j].pb), idx.map((j) => runs[j].qb), rel, b.k);
    const personalised = [];
    r.X.forEach((x, n) => {
      const speed = x[3];
      const band = Math.min(Math.max(binRight(bands, speed) - 1, 0), nb - 1);
      const F = [
        ...x, r.fit3[n],
        wf.w_speed_mean, wf.w_grade_mean, wf.w_duration_min,
        ...Array.from({ length: nb }, (_, k) => wf[`w_share_band${k}`]),
        wf.newest_speed_mean, wf.log_n_prior, wf.log_age_newest, wf.share_same_start,
        wf._band_share[band], speed - wf.w_speed_mean,
        wf.w_hr_mean, wf.w_hr_early, wf.w_hr_late,
        ...Array.from({ length: nb }, (_, k) => wf[`w_hr_band${k}`]),
        wf.newest_hr_mean, wf.same_start_hr_mean, wf._band_hr[band],
        A.off, A.est[r.ca[n]], A.sup[r.ca[n]], B.est[r.cb[n]], B.sup[r.cb[n]],
      ].map(f32);
      const z = F.map((v, j) => f32(nanToNum((v - mean[j]) / std[j])));
      for (const j of missing) z.push(Number.isFinite(F[j]) ? 0 : 1);
      let resid = 0;
      for (const net of b.nets) resid += mlp(net, z);
      personalised.push(r.fit3[n] + resid / b.nets.length);
    });
    out.push({ id: r.id, prior_runs: nWindow, t: Array.from(r.elapsed), w: Array.from(r.w), hr: Array.from(r.hr),
      population: r.fit4, personalised,
      speed: r.X.map((x) => x[3]), speed30: r.X.map((x) => x[2]), grade: r.X.map((x) => x[6]) });   // display only: the model's smoothed inputs
  });
  return out;
}

// A run with no earlier run in the window: only the population model (fit4 ridge) can speak to it.
// Same inputs and output shape as predict(), with the personalised line left empty.
export function populationOnly(run, b) {
  const r = runSamples(run, b);
  return { id: r.id, prior_runs: 0, t: Array.from(r.elapsed), w: Array.from(r.w), hr: Array.from(r.hr),
    population: ridge(b.fit4, r.X), personalised: r.X.map(() => NaN),
    speed: r.X.map((x) => x[3]), speed30: r.X.map((x) => x[2]), grade: r.X.map((x) => x[6]) };
}
