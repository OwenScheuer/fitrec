// Gate: quality.js must make the pipeline's keep/drop decision, and match its statistics,
// on every one of Owen's Garmin runs.   node demo/web/check-quality.mjs
import { readFileSync } from "node:fs";
import { screen } from "./quality.js";

const runs = JSON.parse(readFileSync(new URL("../../data/demo/own_runs/fixture_quality.json", import.meta.url)));
let ok = true, worst = 0;
for (const r of runs) {
  const got = screen(r, r.summary), py = r.python;
  const gaps = [];
  for (const k of ["hr_invalid_fraction", "gps_speed_moving_kmh", "gps_speed_cv", "pause_fraction", "gps_jump_fraction",
    "gps_path_km_nojump", "alt_invalid_fraction", "span_s"]) {
    const a = got.stats[k] ?? null, b = py[k];
    if ((a === null) !== (b === null)) gaps.push(`${k} ${a} vs ${b}`);
    else if (a !== null) { const g = Math.abs(a - b); worst = Math.max(worst, g); if (g > 1e-9) gaps.push(`${k} ${a} vs ${b}`); }
  }
  const same = got.comparable === py.comparable && got.reason === py.reason;
  if (!same || gaps.length) ok = false;
  console.log(`${r.id}: ${got.comparable ? "kept   " : "dropped"} ${got.reason ?? got.tierFailures.join(",") ?? ""}` +
    `${same ? "" : `  MISMATCH (python: ${py.comparable}, ${py.reason})`}${gaps.length ? "  STATS: " + gaps.join("; ") : ""}`);
}
console.log(`largest statistic gap ${worst.toExponential(1)}; ${ok ? "MATCH" : "MISMATCH"}`);
process.exit(ok ? 0 : 1);
