// Gate for the .fit reader. Encodes Owen's 17 Garmin runs as .fit files the way devices do
// (compressed timestamp headers, developer fields, a big-endian definition, both altitude
// fields), reads them back, then runs the whole chain: reader -> quality.js -> model.
// Positions and altitude are quantised by the format (1 semicircle, 0.2 m), so predictions
// are compared with a small tolerance; every keep/drop decision must match exactly.
//   node demo/web/check-fit.mjs
import { readFileSync } from "node:fs";
import { runFromFit } from "./fit.js";
import { screen, dropOverlaps } from "./quality.js";
import { loadBundle, predict } from "./fitrec-model.js";

const read = (p) => JSON.parse(readFileSync(new URL(`../../${p}`, import.meta.url)));
const runs = read("data/demo/own_runs/fixture_quality.json");
const ref = read("data/demo/own_runs/reference.json");
const bundle = loadBundle(read("data/demo/hr_bundle_web.json"));
const FIT_EPOCH = 631065600;

function encode(run, variant) {
  const bytes = [];
  const u8 = (v) => bytes.push(v & 0xff);
  const u16 = (v, be = false) => be ? (u8(v >> 8), u8(v)) : (u8(v), u8(v >> 8));
  const u32 = (v, be = false) => be ? [24, 16, 8, 0].forEach((s) => u8(v >>> s)) : [0, 8, 16, 24].forEach((s) => u8(v >>> s));
  const def = (local, global, fields, { be = false, dev = 0 } = {}) => {
    u8(0x40 | (dev ? 0x20 : 0) | local); u8(0); u8(be ? 1 : 0); u16(global, be); u8(fields.length);
    for (const [num, size, type] of fields) { u8(num); u8(size); u8(type); }
    if (dev) { u8(1); u8(0); u8(dev); u8(0); }
  };
  const semi = (deg) => (deg == null ? 0x7fffffff : Math.round(deg / (180 / 2 ** 31)) | 0);
  const useEnhanced = variant % 2 === 0, be = variant % 3 === 0;
  const altField = useEnhanced ? [78, 4, 0x86] : [2, 2, 0x84];
  const altVal = (a) => (a == null ? (useEnhanced ? 0xffffffff : 0xffff) : Math.round((a + 500) * 5));
  const writeAlt = (a) => (useEnhanced ? u32(altVal(a), be) : u16(altVal(a), be));
  // file_id
  def(0, 0, [[0, 1, 0x00]]); u8(0); u8(4);
  // records: local 1 = full (with timestamp, big-endian on some files, 2 dev bytes on others);
  // local 2 = no timestamp, written after a compressed timestamp header.
  const recFields = [[0, 4, 0x85], [1, 4, 0x85], altField, [3, 1, 0x02]];
  def(1, 20, [[253, 4, 0x86], ...recFields], { be, dev: variant % 4 === 1 ? 2 : 0 });
  def(2, 20, recFields, { be });
  let last = null;
  run.ts.forEach((t, i) => {
    const fts = t - FIT_EPOCH, d = last === null ? -1 : fts - last;
    const body = () => { u32(semi(run.lat[i]), be); u32(semi(run.lon[i]), be); writeAlt(run.alt[i]); u8(run.hr[i] == null ? 0xff : run.hr[i]); };
    if (d >= 0 && d < 32 && i % 2 === 1) { u8(0x80 | (2 << 5) | (fts & 0x1f)); body(); }
    else { u8(1); u32(fts, be); body(); if (variant % 4 === 1) { u8(0); u8(0); } }
    last = fts;
  });
  // session: sport running, total distance (cm), total ascent (m)
  def(3, 18, [[253, 4, 0x86], [5, 1, 0x00], [9, 4, 0x86], [22, 2, 0x84]]);
  u8(3); u32(run.ts.at(-1) - FIT_EPOCH); u8(1);
  u32(Math.round(run.summary.distance_km * 1000 * 100)); u16(run.summary.ascent_m ?? 0xffff);
  const body = Uint8Array.from(bytes), head = new Uint8Array(14), dv = new DataView(head.buffer);
  dv.setUint8(0, 14); dv.setUint8(1, 0x20); dv.setUint16(2, 2132, true); dv.setUint32(4, body.length, true);
  head.set([0x2e, 0x46, 0x49, 0x54], 8);
  const file = new Uint8Array(14 + body.length + 2); file.set(head); file.set(body, 14);
  return file.buffer;
}

let ok = true, worstPos = 0, worstAlt = 0;
const parsed = runs.map((r, v) => {
  const p = runFromFit(encode(r, v), String(r.id));
  if (p.ts.length !== r.ts.length || p.ts.some((t, i) => t !== r.ts[i]) || p.hr.some((h, i) => h !== r.hr[i])) {
    console.log(`${r.id}: timestamps or heart rate changed`); ok = false;
  }
  p.lat.forEach((x, i) => { if (x != null) worstPos = Math.max(worstPos, Math.abs(x - r.lat[i]), Math.abs(p.lon[i] - r.lon[i])); });
  p.alt.forEach((x, i) => { if (x != null && r.alt[i] != null) worstAlt = Math.max(worstAlt, Math.abs(x - r.alt[i])); });
  Object.assign(p, screen(p, p.summary));
  p.id = r.id;
  return p;
});
dropOverlaps(parsed);
parsed.forEach((p, i) => {
  const py = runs[i].python;
  if (p.comparable !== py.comparable || p.reason !== py.reason) {
    console.log(`${p.id}: decision ${p.comparable}/${p.reason} vs pipeline ${py.comparable}/${py.reason}`); ok = false;
  }
});
const kept = parsed.filter((p) => p.comparable);
const preds = new Map(predict(kept, bundle).map((p) => [p.id, p]));
let worstPred = 0;
for (const r of ref.runs) {
  const p = preds.get(r.id);
  if (!p) { console.log(`${r.id}: no prediction`); ok = false; continue; }
  const order = p.t.map((t, i) => [t, i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).map((x) => x[1]);
  for (const k of ["population", "personalised"]) order.forEach((i, j) => { worstPred = Math.max(worstPred, Math.abs(p[k][i] - r[k][j])); });
}
console.log(`17 files read; largest position change ${worstPos.toExponential(1)} deg, altitude ${worstAlt.toFixed(2)} m`);
console.log(`decisions: ${kept.length} kept, all ${ok ? "match" : "DO NOT match"} the pipeline`);
console.log(`predictions after .fit quantisation: largest gap ${worstPred.toFixed(3)} bpm vs own_runs.py`);
ok = ok && worstPred < 0.5;
console.log(ok ? "MATCH" : "MISMATCH");
process.exit(ok ? 0 : 1);
