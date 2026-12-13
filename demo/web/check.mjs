// Gate for the browser port: fitrec-model.js must reproduce own_runs.py (reference, 0.1 bpm
// rounding) and demo/standalone.py (unrounded) on Owen's quality-passing Garmin runs.
//   .venv/bin/python demo/web_bundle.py && node demo/web/check.mjs
import { readFileSync } from "node:fs";
import { loadBundle, predict } from "./fitrec-model.js";

const read = (p) => JSON.parse(readFileSync(new URL(`../../${p}`, import.meta.url)));
const bundle = loadBundle(read("data/demo/hr_bundle_web.json"));
const runs = read("data/demo/own_runs/fixture_runs.json");
const ref = read("data/demo/own_runs/reference.json");
let strict = null;
try { strict = read("data/demo/own_runs/standalone_out.json"); } catch {}

const t0 = performance.now();
const got = new Map(predict(runs, bundle).map((p) => [p.id, p]));
const ms = performance.now() - t0;
let worstRef = 0, worstStrict = 0, same = 0, total = 0, ok = true;
for (const r of ref.runs) {
  const p = got.get(r.id);
  if (!p || p.prior_runs !== r.prior_runs) { console.log(`run ${r.id}: missing or wrong prior count`); ok = false; continue; }
  const order = p.t.map((t, i) => [t, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
  for (const key of ["population", "personalised"]) {
    order.forEach((i, k) => {
      const v = p[key][i];
      worstRef = Math.max(worstRef, Math.abs(v - r[key][k]));
      total++; if (Math.round(v * 10) / 10 === r[key][k]) same++;
    });
    if (strict) {
      const s = strict[String(r.id)][key];
      p[key].forEach((v, i) => { worstStrict = Math.max(worstStrict, Math.abs(v - s[i])); });
    }
  }
}
if (got.size !== ref.runs.length) { console.log(`predicted ${got.size} runs, reference has ${ref.runs.length}`); ok = false; }
console.log(`${ref.runs.length} runs in ${ms.toFixed(0)} ms`);
console.log(`vs own_runs.py (0.1-rounded): largest gap ${worstRef.toFixed(4)} bpm; ${same}/${total} identical after rounding`);
if (strict) console.log(`vs standalone.py (unrounded): largest gap ${worstStrict.toExponential(2)} bpm`);
ok = ok && worstRef <= 0.06 && (!strict || worstStrict <= 0.01);
console.log(ok ? "MATCH" : "MISMATCH");
process.exit(ok ? 0 : 1);
