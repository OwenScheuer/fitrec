// Minimal .fit reader for the FitRec demo: just what the model needs from a run.
// Reads file_id, session (sport, distance, ascent) and record messages (time, HR, position,
// altitude), following the FIT protocol: normal and compressed-timestamp headers, both byte
// orders, array fields and developer fields (skipped). No dependencies; runs in the browser.

import { CAP, thin } from "./fitrec-model.js";

const FIT_EPOCH = 631065600;              // 1989-12-31T00:00:00Z in Unix seconds
const SEMICIRCLE = 180 / 2 ** 31;

// base type number -> [byte size, reader name, invalid value]
const TYPES = {
  0: [1, "Uint8", 0xff], 1: [1, "Int8", 0x7f], 2: [1, "Uint8", 0xff], 3: [2, "Int16", 0x7fff],
  4: [2, "Uint16", 0xffff], 5: [4, "Int32", 0x7fffffff], 6: [4, "Uint32", 0xffffffff], 7: [1, null, null],
  8: [4, "Float32", null], 9: [8, "Float64", null], 10: [1, "Uint8", 0], 11: [2, "Uint16", 0],
  12: [4, "Uint32", 0], 13: [1, "Uint8", 0xff], 14: [8, null, null], 15: [8, null, null], 16: [8, null, null],
};

const MSG = { FILE_ID: 0, SESSION: 18, RECORD: 20 };

export class FitError extends Error {}

export function parseFit(buffer) {
  const view = new DataView(buffer instanceof ArrayBuffer ? buffer : buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength));
  const out = { fileType: null, sessions: [], records: [] };
  if (view.byteLength < 12) throw new FitError("not a .fit file");   // too short to hold a FIT header
  let pos = 0;
  while (pos + 12 <= view.byteLength) {            // chained FIT files are read one after another
    const headerSize = view.getUint8(pos);
    const dataSize = view.getUint32(pos + 4, true);
    const tag = String.fromCharCode(...new Uint8Array(view.buffer, pos + 8, 4));
    if (tag !== ".FIT" || headerSize < 12) throw new FitError("not a .fit file");
    const end = pos + headerSize + dataSize;
    if (end > view.byteLength) throw new FitError("the file is cut short");
    readRecords(view, pos + headerSize, end, out);
    pos = end + 2;                                   // skip the file CRC
  }
  return out;
}

function readRecords(view, pos, end, out) {
  const defs = new Map();
  let lastTs = null;
  while (pos < end) {
    const header = view.getUint8(pos++);
    let local, compressedTs = null;
    if (header & 0x80) {                             // compressed timestamp header
      local = (header >> 5) & 0x03;
      const offset = header & 0x1f;
      if (lastTs === null) throw new FitError("compressed timestamp before any timestamp");
      compressedTs = (lastTs & ~0x1f) + offset + (offset >= (lastTs & 0x1f) ? 0 : 0x20);
      lastTs = compressedTs;
    } else if (header & 0x40) {                      // definition message
      local = header & 0x0f;
      const little = view.getUint8(pos + 1) === 0;
      const global = view.getUint16(pos + 2, little);
      const n = view.getUint8(pos + 4);
      pos += 5;
      const fields = [];
      for (let i = 0; i < n; i++, pos += 3) {
        fields.push({ num: view.getUint8(pos), size: view.getUint8(pos + 1), type: view.getUint8(pos + 2) & 0x1f });
      }
      let devBytes = 0;
      if (header & 0x20) {                           // developer fields: sizes only, values skipped
        const nd = view.getUint8(pos++);
        for (let i = 0; i < nd; i++, pos += 3) devBytes += view.getUint8(pos + 1);
      }
      defs.set(local, { little, global, fields, devBytes });
      continue;
    } else {
      local = header & 0x0f;
    }
    const def = defs.get(local);
    if (!def) throw new FitError("data before its definition");
    const values = {};
    for (const f of def.fields) {
      values[f.num] = readValue(view, pos, f, def.little);
      pos += f.size;
    }
    pos += def.devBytes;
    if (values[253] != null) lastTs = values[253];
    if (compressedTs !== null && values[253] == null) values[253] = compressedTs;

    if (def.global === MSG.FILE_ID) out.fileType = values[0];
    else if (def.global === MSG.SESSION) out.sessions.push(values);
    else if (def.global === MSG.RECORD) out.records.push(values);
  }
}

function readValue(view, pos, f, little) {
  const t = TYPES[f.type];
  if (!t || !t[1] || f.size < t[0]) return null;    // strings, 64-bit and odd sizes are not needed
  const v = view[`get${t[1]}`](pos, little);         // first element of an array field
  if (t[2] !== null && v === t[2]) return null;
  if ((f.type === 8 || f.type === 9) && !Number.isFinite(v)) return null;
  return v;
}

const scaled = (v, scale, offset = 0) => (v == null ? null : v / scale - offset);

// One run, ready for quality.screen and the model: points thinned to the dataset's cap.
// Throws FitError with a plain-words message when the file can't be used at all.
export function runFromFit(buffer, name = "run") {
  const fit = parseFit(buffer);
  const session = fit.sessions[0] ?? {};
  const sport = session[5];
  if (sport != null && sport !== 1) throw new FitError("not a run");
  const recs = fit.records.filter((r) => r[253] != null);
  if (recs.length < 2) throw new FitError("no recorded points");

  const all = recs.map((r) => ({
    ts: r[253] + FIT_EPOCH,
    hr: r[3] ?? null,
    lat: r[0] == null ? null : r[0] * SEMICIRCLE,
    lon: r[1] == null ? null : r[1] * SEMICIRCLE,
    alt: r[78] != null ? scaled(r[78], 5, 500) : scaled(r[2], 5, 500),
  }));
  const idx = thin(all.length, CAP);
  const pick = (k) => idx.map((i) => all[i][k]);
  const ts = pick("ts");
  return {
    id: ts[0],                                       // start time: unique per person, stable
    name,
    ts, hr: pick("hr"), lat: pick("lat"), lon: pick("lon"), alt: pick("alt"),
    start: ts[0], span: ts[ts.length - 1] - ts[0],
    summary: {
      duration_s: ts[ts.length - 1] - ts[0],         // as own_runs.py: the recording's own span
      distance_km: session[9] != null ? session[9] / 100 / 1000 : null,
      ascent_m: session[22] ?? null,
    },
  };
}
