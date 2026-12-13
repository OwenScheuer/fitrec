// Opens the archives people actually have, in the browser:
//   Garmin "Export Original" (.zip holding one .fit), Garmin "Export Your Data" (a large .zip holding
//   more .zip files of .fit), and Strava's account archive (.fit.gz files, loose or zipped).
// Works on a Blob and reads only the parts it needs, so a large export is never loaded whole.
export class ZipError extends Error {}

const u16 = (v, o) => v.getUint16(o, true), u32 = (v, o) => v.getUint32(o, true);
const bytes = async (blob, a, b) => new DataView(await blob.slice(a, b).arrayBuffer());

export async function sniff(blob) {
  const b = new Uint8Array(await blob.slice(0, 4).arrayBuffer());
  if (b[0] === 0x50 && b[1] === 0x4b && b[2] === 0x03 && b[3] === 0x04) return "zip";
  if (b[0] === 0x1f && b[1] === 0x8b) return "gzip";
  return "other";
}

async function entries(blob) {
  const tailLen = Math.min(blob.size, 22 + 65535);
  const tail = await bytes(blob, blob.size - tailLen, blob.size);
  let e = -1;                                        // end of central directory, searched from the back
  for (let i = tailLen - 22; i >= 0; i--) if (u32(tail, i) === 0x06054b50) { e = i; break; }
  if (e < 0) throw new ZipError("damaged .zip");
  const count = u16(tail, e + 10), size = u32(tail, e + 12), off = u32(tail, e + 16);
  if (count === 0xffff || size === 0xffffffff || off === 0xffffffff) throw new ZipError("this .zip is too large to open here");
  const cd = await bytes(blob, off, off + size), dec = new TextDecoder(), out = [];
  for (let p = 0, k = 0; k < count; k++) {
    if (u32(cd, p) !== 0x02014b50) throw new ZipError("damaged .zip");
    const nlen = u16(cd, p + 28), xlen = u16(cd, p + 30), clen = u16(cd, p + 32);
    out.push({ method: u16(cd, p + 10), csize: u32(cd, p + 20), local: u32(cd, p + 42),
      name: dec.decode(new Uint8Array(cd.buffer, cd.byteOffset + p + 46, nlen)) });
    p += 46 + nlen + xlen + clen;
  }
  return out;
}

async function entryBlob(blob, e) {
  const h = await bytes(blob, e.local, e.local + 30);
  const start = e.local + 30 + u16(h, 26) + u16(h, 28);
  const raw = blob.slice(start, start + e.csize);
  if (e.method === 0) return raw;
  if (e.method === 8) return new Response(raw.stream().pipeThrough(new DecompressionStream("deflate-raw"))).blob();
  throw new ZipError("unsupported .zip compression");
}

export const gunzip = (blob) => new Response(blob.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
const base = (n) => n.split("/").pop();

// Calls onFit(name, buffer) for each activity file, one at a time, so a large export is never held
// in memory all at once. Goes up to two levels into zips inside the zip. Returns how many entries
// were not activity files (Garmin's full export is mostly JSON).
export async function eachFit(blob, onFit, depth = 0) {
  let skipped = 0;
  for (const e of await entries(blob)) {
    if (e.name.endsWith("/")) continue;
    if (/\.fit$/i.test(e.name)) await onFit(base(e.name), await (await entryBlob(blob, e)).arrayBuffer());
    else if (/\.fit\.gz$/i.test(e.name)) await onFit(base(e.name), await gunzip(await entryBlob(blob, e)));
    else if (/\.zip$/i.test(e.name) && depth < 2) skipped += await eachFit(await entryBlob(blob, e), onFit, depth + 1);
    else skipped++;
  }
  return skipped;
}
