// Owen's Garmin Connect JSON (data/demo/garmin) -> .fit files with real timestamps, to drop into the web demo.
//   node demo/garmin_json_to_fit.mjs data/demo/garmin ~/Downloads/"FitRec runs"
// Local only: reads git-ignored data and writes outside the repo.
import { readFileSync, writeFileSync, readdirSync, mkdirSync } from "node:fs";
import { join } from "node:path";
const FIT_EPOCH = 631065600;
export function encode(run) {
  const bytes = [], u8 = (v) => bytes.push(v & 0xff), u16 = (v) => (u8(v), u8(v >> 8)), u32 = (v) => [0, 8, 16, 24].forEach((s) => u8(v >>> s));
  const def = (local, global, fields) => { u8(0x40 | local); u8(0); u8(0); u16(global); u8(fields.length); for (const [n, sz, t] of fields) { u8(n); u8(sz); u8(t); } };
  const semi = (d) => (d == null ? 0x7fffffff : Math.round(d / (180 / 2 ** 31)) | 0);
  def(0, 0, [[0, 1, 0x00]]); u8(0); u8(4);                                  // file_id: activity
  def(1, 20, [[253, 4, 0x86], [0, 4, 0x85], [1, 4, 0x85], [78, 4, 0x86], [3, 1, 0x02]]);
  run.ts.forEach((t, i) => { u8(1); u32(t - FIT_EPOCH); u32(semi(run.lat[i])); u32(semi(run.lon[i]));
    u32(run.alt[i] == null ? 0xffffffff : Math.round((run.alt[i] + 500) * 5)); u8(run.hr[i] == null ? 0xff : run.hr[i]); });
  def(3, 18, [[253, 4, 0x86], [5, 1, 0x00], [9, 4, 0x86], [22, 2, 0x84]]);  // session: running, distance (cm), total ascent (m)
  u8(3); u32(run.ts.at(-1) - FIT_EPOCH); u8(1); u32(Math.round(run.distance_m * 100)); u16(run.ascent == null ? 0xffff : Math.min(Math.round(run.ascent), 65534));
  const body = Uint8Array.from(bytes), head = new Uint8Array(14), dv = new DataView(head.buffer);
  dv.setUint8(0, 14); dv.setUint8(1, 0x20); dv.setUint16(2, 2132, true); dv.setUint32(4, body.length, true); head.set([0x2e, 0x46, 0x49, 0x54], 8);
  const file = new Uint8Array(14 + body.length + 2); file.set(head); file.set(body, 14); return file;
}
export function loadRun(path) {
  const d = JSON.parse(readFileSync(path)), x = d.series, ok = [];
  x.directTimestamp.forEach((t, i) => { if (t != null) ok.push(i); });
  const pick = (k) => ok.map((i) => (x[k]?.[i] == null ? null : x[k][i]));
  return { ts: ok.map((i) => Math.round(x.directTimestamp[i] / 1000)), hr: pick("directHeartRate").map((v) => (v == null ? null : Math.round(v))),
    lat: pick("directLatitude"), lon: pick("directLongitude"), alt: pick("directElevation"), distance_m: d.summary.distance_m ?? 0, ascent: d.summary.ascent,
    day: d.summary.started_at.slice(0, 10), id: d.summary.id };
}
if (import.meta.url === `file://${process.argv[1]}`) {
  const [src, dst] = process.argv.slice(2);
  mkdirSync(dst, { recursive: true });
  let n = 0;
  for (const f of readdirSync(src).filter((x) => x.endsWith(".json")).sort()) {
    const run = loadRun(join(src, f));
    writeFileSync(join(dst, `${run.day}_${run.id}.fit`), encode(run)); n++;
  }
  console.log(`${n} files written to ${dst}`);
}
