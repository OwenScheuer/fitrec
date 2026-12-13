// Just enough of the zip format to open Garmin's "Export Original" downloads in the browser:
// reads the central directory and inflates each .fit entry with the built-in DecompressionStream.
export class ZipError extends Error {}

const u16 = (v, o) => v.getUint16(o, true), u32 = (v, o) => v.getUint32(o, true);

export function isZip(buffer) {
  const b = new Uint8Array(buffer, 0, Math.min(4, buffer.byteLength));
  return b.length === 4 && b[0] === 0x50 && b[1] === 0x4b && b[2] === 0x03 && b[3] === 0x04;
}

// -> [{ name, buffer }] for every entry whose name ends in .fit (any case).
export async function fitEntries(buffer) {
  const v = new DataView(buffer);
  let eocd = -1;                                     // end of central directory, searched from the back
  for (let i = buffer.byteLength - 22; i >= Math.max(0, buffer.byteLength - 22 - 65535); i--) {
    if (u32(v, i) === 0x06054b50) { eocd = i; break; }
  }
  if (eocd < 0) throw new ZipError("damaged .zip");
  const count = u16(v, eocd + 10);
  let p = u32(v, eocd + 16);
  const out = [];
  for (let k = 0; k < count; k++) {
    if (u32(v, p) !== 0x02014b50) throw new ZipError("damaged .zip");
    const method = u16(v, p + 10), csize = u32(v, p + 20);
    const nlen = u16(v, p + 28), xlen = u16(v, p + 30), clen = u16(v, p + 32), local = u32(v, p + 42);
    const name = new TextDecoder().decode(new Uint8Array(buffer, p + 46, nlen));
    p += 46 + nlen + xlen + clen;
    if (!/\.fit$/i.test(name) || name.endsWith("/")) continue;
    const start = local + 30 + u16(v, local + 26) + u16(v, local + 28);
    const raw = buffer.slice(start, start + csize);
    if (method === 0) out.push({ name, buffer: raw });
    else if (method === 8) out.push({ name, buffer: await inflate(raw) });
    else throw new ZipError("unsupported .zip compression");
  }
  return out;
}

async function inflate(raw) {
  const stream = new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Response(stream).arrayBuffer();
}
