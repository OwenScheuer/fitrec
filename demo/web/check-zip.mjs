// Gate for multi-file intake: Garmin .zip downloads, duplicates and unreadable files.
//   node demo/web/check-zip.mjs a.fit b.fit      (two different runs within six months)
// Builds zips like Garmin's (deflate) plus a stored one, feeds them through core.readFiles/analyse.
import { readFileSync } from "node:fs";
import { deflateRawSync, gzipSync, crc32 } from "node:zlib";
import { basename } from "node:path";

globalThis.location = { search: "" };
globalThis.document = { documentElement: { dataset: {} } };
globalThis.fetch = async () => ({ ok: true, json: async () => JSON.parse(readFileSync(new URL("../../data/demo/hr_bundle_web.json", import.meta.url))) });
const { readFiles, analyse } = await import("./core.js");

const [a, b] = process.argv.slice(2);
if (!a || !b) { console.log("usage: node demo/web/check-zip.mjs run1.fit run2.fit"); process.exit(2); }

function zip(entries, deflate) {                     // entries: [{ name, data: Buffer }]
  const locals = [], centrals = [];
  let off = 0;
  for (const { name, data } of entries) {
    const n = Buffer.from(name), body = deflate ? deflateRawSync(data) : data, crc = crc32(data);
    const lh = Buffer.alloc(30); lh.writeUInt32LE(0x04034b50, 0); lh.writeUInt16LE(20, 4); lh.writeUInt16LE(deflate ? 8 : 0, 8);
    lh.writeUInt32LE(crc, 14); lh.writeUInt32LE(body.length, 18); lh.writeUInt32LE(data.length, 22); lh.writeUInt16LE(n.length, 26);
    const ch = Buffer.alloc(46); ch.writeUInt32LE(0x02014b50, 0); ch.writeUInt16LE(20, 4); ch.writeUInt16LE(20, 6); ch.writeUInt16LE(deflate ? 8 : 0, 10);
    ch.writeUInt32LE(crc, 16); ch.writeUInt32LE(body.length, 20); ch.writeUInt32LE(data.length, 24); ch.writeUInt16LE(n.length, 28); ch.writeUInt32LE(off, 42);
    locals.push(lh, n, body); centrals.push(ch, n); off += 30 + n.length + body.length;
  }
  const cd = Buffer.concat(centrals), end = Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50, 0); end.writeUInt16LE(entries.length, 8); end.writeUInt16LE(entries.length, 10);
  end.writeUInt32LE(cd.length, 12); end.writeUInt32LE(off, 16);
  return Buffer.concat([...locals, cd, end]);
}
const file = (name, buf) => new File([buf], name);
const A = readFileSync(a), Bf = readFileSync(b);
let ok = true;
const expect = (cond, msg) => { console.log(`${cond ? "ok  " : "FAIL"} ${msg}`); ok &&= cond; };

// 1. Two Garmin-style zips (deflate) -> one prediction, nothing rejected.
let res = await analyse(await readFiles([file("1.zip", zip([{ name: basename(a), data: A }], true)),
                                         file("2.zip", zip([{ name: basename(b), data: Bf }], true))]));
expect(res.predicted.length === 1 && !res.rows.some((r) => r.status === "rejected"), "two deflated zips give a prediction");
const viaZip = res.predicted[0].mae;

// 2. Same runs as plain .fit files -> identical numbers.
res = await analyse(await readFiles([file(basename(a), A), file(basename(b), Bf)]));
expect(res.predicted.length === 1 && res.predicted[0].mae.personalised === viaZip.personalised, "zip and .fit give identical predictions");

// 3. A stored (uncompressed) zip holding both runs.
res = await analyse(await readFiles([file("both.zip", zip([{ name: "x/a.FIT", data: A }, { name: "b.fit", data: Bf }], false))]));
expect(res.predicted.length === 1, "one stored zip with two .fit files inside");

// 4. Duplicates are reported, not silently merged; junk is named.
res = await analyse(await readFiles([file(basename(a), A), file("again.zip", zip([{ name: "a.fit", data: A }], true)),
                                     file("notes.zip", zip([{ name: "notes.txt", data: Buffer.from("hi") }], true)),
                                     file("junk.fit", Buffer.from("not a fit"))]));
const whys = res.rows.filter((r) => r.status === "rejected").map((r) => r.why).sort();
expect(JSON.stringify(whys) === JSON.stringify(["already added", "no .fit file inside this .zip", "not a .fit file"]), `reasons: ${whys.join(", ")}`);
expect(res.rows.filter((r) => r.status === "history").length === 1, "the one real run is kept as history");

// 5. Earliest run: population line only, from the same ridge the predicted runs use.
const { populationOnly, predict, loadBundle } = await import("./fitrec-model.js");
const bun = loadBundle(JSON.parse(readFileSync(new URL("../../data/demo/hr_bundle_web.json", import.meta.url))));
res = await analyse(await readFiles([file(basename(a), A), file(basename(b), Bf)]));
const solo = res.shown.find((r) => r.status === "history"), later = res.predicted[0];
expect(solo && solo.pred.personalised.every(Number.isNaN) && Number.isFinite(solo.mae.population), "earliest run shows population only");
const same = populationOnly(later.run, bun).population.every((v, i) => v === later.pred.population[i]);
expect(same, "populationOnly matches predict's population line exactly");

// 6. Switching history: all candidates = the full prediction; none = population only.
const { candidates, predictWith } = await import("./core.js");
const hist = candidates(later, res.shown);
const full = await predictWith(later, hist), none = await predictWith(later, []);
expect(full.pred.personalised.every((v, i) => v === later.pred.personalised[i]), "learning from every earlier run reproduces the prediction");
expect(none.pred.prior_runs === 0 && Number.isNaN(none.mae.personalised), "switching all earlier runs off leaves the population model");

// 7. Zones and tags (display only).
const { zoneOf, timeInZones, tagSegments } = await import("./features.js");
expect(zoneOf(99, 200) === -1 && zoneOf(100, 200) === 0 && zoneOf(150, 200) === 2 && zoneOf(199, 200) === 4 && zoneOf(150, null) === -1, "zone boundaries");
const zt = timeInZones(later.pred.t, later.pred.hr, 200).reduce((a, b) => a + b, 0);
expect(zt > 0 && zt <= later.pred.t.at(-1) + 1e-9, "time in zones never exceeds the run");
const tags = tagSegments(later.pred, later.run.alt);
expect(tags.every((g) => g.x1 >= g.x0 && g.i1 >= g.i0 && /^(Hill \+\d+ m|Stop|Slowed)$/.test(g.text)), `tags well formed (${tags.length})`);

// 8. Whole-account exports. Garmin: zips inside a zip among JSON files. Strava: .fit.gz, zipped or loose.
const inner = zip([{ name: "owen_1.fit", data: A }, { name: "owen_2.fit", data: Bf }], true);
const garmin = zip([{ name: "DI_CONNECT/DI-Connect-Fitness/summary.json", data: Buffer.from("{}") },
                    { name: "DI_CONNECT/DI-Connect-Uploaded-Files/UploadedFiles_0-_Part1.zip", data: inner }], true);
let seen = [];
res = await analyse(await readFiles([file("export.zip", garmin)], (n) => seen.push(n)));
expect(res.predicted.length === 1 && !res.rows.some((r) => r.status === "rejected"), "Garmin full export: zips inside a zip");
expect(seen.at(-1) === 2, "progress reports the activities read");
const strava = zip([{ name: "activities/111.fit.gz", data: gzipSync(A) }, { name: "activities.csv", data: Buffer.from("x") }], true);
res = await analyse(await readFiles([file("strava.zip", strava), file("222.fit.gz", gzipSync(Bf))]));
expect(res.predicted.length === 1, "Strava archive (.fit.gz, zipped and loose)");
expect(res.usable.length === 2 && res.overLimit === 0, "usable and over-limit counts");

// 9. Run limit: only the newest `limit` usable runs are used; older ones are counted, not listed.
res = await analyse(await readFiles([file(basename(a), A), file(basename(b), Bf)]), 1);
expect(res.usable.length === 1 && res.overLimit === 1 && res.predicted.length === 0 && res.usable[0].start === Math.max(...res.rows.map((r) => r.start ?? 0)), "limit keeps the newest run");

// 10. The published sample: every run reads, several are predicted, and no point lies outside the
// made-up area within ~75 km of 0.25 N 0.25 E (so no real route can have slipped in).
const sdir = new URL("./sample/", import.meta.url), snames = JSON.parse(readFileSync(new URL("index.json", sdir)));
const sruns = await readFiles(snames.map((n) => file(n, readFileSync(new URL(n, sdir)))));
const spts = sruns.flatMap((r) => (r.lat ?? []).map((v, i) => [v, r.lon[i]])).filter(([v, w]) => v != null && w != null);
expect(snames.length === 17 && spts.length > 1000 && spts.every(([v, w]) => Math.abs(v - 0.25) < 0.7 && Math.abs(w - 0.25) < 0.7), "sample has no real location");
res = await analyse(sruns);
expect(res.predicted.length >= 6, "sample predicts several runs");

console.log(ok ? "MATCH" : "MISMATCH"); process.exit(ok ? 0 : 1);
