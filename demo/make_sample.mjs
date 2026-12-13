// Builds the demo's sample runs (demo/web/sample/) from Owen's Garmin JSON, with the real route removed.
//   node demo/make_sample.mjs data/demo/garmin demo/web/sample
// The distance between every pair of GPS points is kept, so speed, grade, the quality checks and the
// model's predictions are the same as for the real files. The points themselves are laid out again
// along a made-up loop near 0.25° N 0.25° E, so the published files say nothing about where he ran.
import { readdirSync, writeFileSync, mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { encode, loadRun } from "./garmin_json_to_fit.mjs";
const [src, dst] = process.argv.slice(2);
rmSync(dst, { recursive: true, force: true }); mkdirSync(dst, { recursive: true });
const R = 6371008.8, rad = Math.PI / 180, M_PER_DEG = R * rad, LAT0 = 0.25, LON0 = 0.25;
const hav = (a1, o1, a2, o2) => { const a = Math.sin(((a2 - a1) * rad) / 2) ** 2 + Math.cos(a1 * rad) * Math.cos(a2 * rad) * Math.sin(((o2 - o1) * rad) / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a))); };
const has = (r, i) => r.lat[i] != null && r.lon[i] != null && !(r.lat[i] === 0 && r.lon[i] === 0);
const files = [];
// Start points keep their real offsets from the first run's start (in metres), because the model
// uses how far apart two runs began. Only those relative offsets survive, never the place itself.
const all = readdirSync(src).filter((x) => x.endsWith(".json")).sort().map((f) => loadRun(join(src, f)));
const startOf = (r) => { const i = r.lat.findIndex((_, j) => has(r, j)); return i < 0 ? null : [r.lat[i], r.lon[i]]; };
const ref = all.map(startOf).find(Boolean);
all.forEach((run, k) => {
  const steps = [], idx = [];
  let prev = -1;
  run.lat.forEach((_, i) => { if (!has(run, i)) return; steps.push(prev < 0 ? 0 : hav(run.lat[prev], run.lon[prev], run.lat[i], run.lon[i])); idx.push(i); prev = i; });
  const L = steps.reduce((a, b) => a + b, 0) || 1, wob = 2 + (k % 3), amp = 0.35 + 0.1 * (k % 4), ph = k * 1.7;
  const lat = run.lat.map(() => null), lon = run.lon.map(() => null);
  const st = startOf(run) ?? ref;
  let s = 0, x = (st[1] - ref[1]) * M_PER_DEG * Math.cos(((st[0] + ref[0]) / 2) * rad), y = (st[0] - ref[0]) * M_PER_DEG;
  // A run that began far from home (a trip) goes 60 km out in a made-up direction: the model caps this
  // distance at 50 km, and the real direction and distance of the trip don't get published.
  if (Math.hypot(x, y) > 25000) { const a = k * 2.4; x = 60000 * Math.cos(a); y = 60000 * Math.sin(a); }
  steps.forEach((d, j) => {
    // walk the next step along the made-up loop, at the step's real length
    const th = (2 * Math.PI * (s + d / 2)) / L + amp * Math.sin((2 * Math.PI * wob * (s + d / 2)) / L + ph);
    if (j > 0) { x += d * Math.cos(th); y += d * Math.sin(th); } s += d;
    lat[idx[j]] = LAT0 + y / M_PER_DEG; lon[idx[j]] = LON0 + x / (M_PER_DEG * Math.cos(LAT0 * rad));
  });
  const name = `sample-run-${run.day}-${k + 1}.fit`;
  writeFileSync(join(dst, name), encode({ ...run, lat, lon })); files.push(name);
});
writeFileSync(join(dst, "index.json"), JSON.stringify(files));
console.log(`${files.length} sample runs written to ${dst}`);
