// Everything between "files dropped" and "numbers on screen", shared by every layout.
// Runs entirely in the browser: files are read with FileReader-style APIs and never sent anywhere.
import { loadBundle, predict, populationOnly } from "./fitrec-model.js";
import { runFromFit, FitError } from "./fit.js";
import { screen, dropOverlaps, REASON_TEXT } from "./quality.js";
import { sniff, eachFit, gunzip } from "./zip.js";

let bundlePromise = null;
export function getBundle(url = new URLSearchParams(location.search).get("bundle") ?? document.documentElement.dataset.bundle ?? "../../data/demo/hr_bundle_web.json") {
  bundlePromise ??= fetch(url).then((r) => {
    if (!r.ok) throw new Error(`model file missing (${r.status})`);
    return r.json();
  }).then(loadBundle);
  return bundlePromise;
}

// Files -> runs. Accepts .fit, .fit.gz, Garmin's single-run .zip and Garmin's or Strava's full
// account export (zips inside zips). Unreadable files come back as rejected entries with a reason.
// Non-run activities found inside an archive (swims, rides) are counted quietly, not listed one by one.
// onProgress(n) is called as activity files are read.
export async function readFiles(files, onProgress = () => {}) {
  const out = [];
  let n = 0;
  const one = (buffer, name, inArchive) => {
    n++; if (n % 10 === 0) onProgress(n);
    try { out.push(runFromFit(buffer, name)); }
    catch (e) {
      const why = e instanceof FitError ? e.message : "not a .fit file";
      out.push({ id: `bad:${name}:${n}`, name, rejected: why, quiet: inArchive && why === "not a run" });
    }
  };
  for (const f of files) {
    const kind = await sniff(f);
    try {
      if (kind === "gzip") { one(await gunzip(f), f.name.replace(/\.gz$/i, ""), false); continue; }
      if (kind !== "zip") { one(await f.arrayBuffer(), f.name, false); continue; }
      const before = n;
      await eachFit(f, async (name, buffer) => one(buffer, name, true));
      if (n === before) out.push({ id: `bad:${f.name}`, name: f.name, rejected: "no .fit file inside this .zip" });
    } catch (e) {
      out.push({ id: `bad:${f.name}`, name: f.name, rejected: e?.message?.includes("too large") ? e.message : "a file we can't open" });
    }
  }
  onProgress(n);
  return out;
}

// Weighted mean absolute error, and the running version used during playback.
export function mae(p, key) {
  let a = 0, w = 0;
  p.w.forEach((wi, i) => { a += wi * Math.abs(p.hr[i] - p[key][i]); w += wi; });
  return w > 0 ? a / w : NaN;
}
function runningMae(p, key) {
  let a = 0, w = 0;
  return p.w.map((wi, i) => { a += wi * Math.abs(p.hr[i] - p[key][i]); w += wi; return w > 0 ? a / w : NaN; });
}

// Runs (from readFiles, or a dev fixture) -> one entry per run, newest first:
//   status "predicted": has history, so the model ran;  "history": usable, but nothing earlier;
//   "rejected": failed a rule, with words for why.
export const LIMIT = 25;                           // most runs one visit uses, newest first
export async function analyse(runs, limit = LIMIT) {
  const bundle = await getBundle();
  const seen = new Set(), rows = [];
  for (const r of runs) {
    if (r.rejected) { rows.push({ id: r.id, name: r.name, status: "rejected", why: r.rejected, quiet: r.quiet }); continue; }
    if (seen.has(r.id)) {                             // the same run added twice (e.g. .fit and its .zip)
      rows.push({ id: `dup:${r.id}:${rows.length}`, name: r.name, start: r.start ?? r.ts[0], status: "rejected", why: "already added" });
      continue;
    }
    seen.add(r.id);
    const q = screen(r, r.summary);
    rows.push({ ...r, run: r, status: "pending", reason: q.reason ?? q.tierFailures[0] ?? null,
      comparable: q.comparable, start: r.start ?? r.ts[0], span: r.span ?? r.ts.at(-1) - r.ts[0] });
  }
  const live = rows.filter((x) => x.status === "pending");
  dropOverlaps(live);
  for (const x of live) if (x.reason) { x.status = "rejected"; x.why = REASON_TEXT[x.reason] ?? x.reason; }
  // Limit: the newest LIMIT usable runs. Older ones are left out (counted in one line, not listed).
  const fresh = live.filter((x) => x.status === "pending").sort((a, b) => b.start - a.start);
  for (const x of fresh.slice(limit)) { x.status = "rejected"; x.why = `over the ${limit}-run limit`; x.quiet = true; x.overLimit = true; }
  const usable = fresh.slice(0, limit);
  const t0 = performance.now();
  const preds = new Map(predict(usable.map((x) => x.run), bundle).map((p) => [p.id, p]));
  const ms = performance.now() - t0;
  for (const x of usable) {
    const p = preds.get(x.id);
    if (!p) {                                         // earliest run: nothing earlier to learn from
      x.status = "history";
      x.pred = populationOnly(x.run, bundle);
      x.mae = { population: mae(x.pred, "population"), personalised: NaN };
      x.running = { population: runningMae(x.pred, "population"), personalised: x.pred.w.map(() => NaN) };
      continue;
    }
    x.status = "predicted";
    x.pred = p;
    x.mae = { population: mae(p, "population"), personalised: mae(p, "personalised") };
    x.running = { population: runningMae(p, "population"), personalised: runningMae(p, "personalised") };
  }
  rows.sort((a, b) => (b.start ?? -1) - (a.start ?? -1));
  const usable2 = rows.filter((x) => x.status === "predicted" || x.status === "history");
  return { rows, ms, predicted: rows.filter((x) => x.status === "predicted"), usable: usable2, shown: usable2,
    overLimit: rows.filter((x) => x.overLimit).length };
}

// Earlier runs the model may learn from for this target: ending inside the six-month window before it
// starts (history.history_index), newest first.
export function candidates(target, shown, windowDays = 182.625) {
  const lo = target.start - windowDays * 86400;
  return shown.filter((r) => r !== target && r.start + r.span <= target.start && r.start + r.span > lo)
    .sort((a, b) => b.start - a.start);
}

// One run predicted from a chosen subset of its earlier runs (the visitor can switch runs off).
// The model is unchanged; it simply sees fewer prior workouts, like Exp 003's history curve.
export async function predictWith(target, history) {
  const bundle = await getBundle();
  const p = predict([...history.map((h) => h.run), target.run], bundle).find((x) => x.id === target.id)
    ?? populationOnly(target.run, bundle);
  const solo = p.prior_runs === 0;
  return { pred: p, mae: { population: mae(p, "population"), personalised: solo ? NaN : mae(p, "personalised") },
    running: { population: runningMae(p, "population"), personalised: solo ? p.w.map(() => NaN) : runningMae(p, "personalised") } };
}

// Dev only: Owen's own runs in the pipeline's JSON shape, so layouts can be judged with real data.
export async function fixtureRuns(url) {
  const all = await (await fetch(url)).json();
  return all.map((r) => ({ ...r, name: "fixture", start: r.ts[0], span: r.ts.at(-1) - r.ts[0] }));
}

// Formatting shared by every layout.
export const fmt = {
  date: (s) => new Date(s * 1000).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short" }),
  dateLong: (s) => new Date(s * 1000).toLocaleDateString(undefined, { day: "numeric", month: "long", year: "numeric" }),
  dur: (s) => { const m = Math.round(s / 60); return m >= 60 ? `${Math.floor(m / 60)}:${String(m % 60).padStart(2, "0")}` : `${m} min`; },
  km: (k) => (k == null ? "" : `${k.toFixed(1)} km`),
  bpm: (v) => (Number.isFinite(v) ? v.toFixed(1) : "–"),
};

// Drop anywhere on the page, or pick with the button. Calls back with the File list.
export function wireDrop(target, input, onFiles) {
  let depth = 0;
  const has = (e) => [...(e.dataTransfer?.types ?? [])].includes("Files");
  addEventListener("dragenter", (e) => { if (!has(e)) return; e.preventDefault(); depth++; target.classList.add("dragging"); });
  addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) target.classList.remove("dragging"); });
  addEventListener("dragover", (e) => { if (has(e)) e.preventDefault(); });
  addEventListener("drop", (e) => {
    if (!has(e)) return;
    e.preventDefault(); depth = 0; target.classList.remove("dragging");
    onFiles([...e.dataTransfer.files]);
  });
  input.addEventListener("change", () => { onFiles([...input.files]); input.value = ""; });
}
