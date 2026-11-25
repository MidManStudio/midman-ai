// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/zip.js"
// ============================================================================
// A small zip reader, so the artifact of a Train run (a .zip) can be given to the page as it
// was downloaded, with no need to unpack it on a phone. It reads the central directory, and
// supports the two methods in use (stored and deflate; the latter through the browser's
// DecompressionStream, which Node has too). Not supported, and said so: zip64 archives,
// encrypted entries, other methods. No dependencies; the same file runs in the browser and
// in Node.

export class ZipError extends Error {
  constructor(message) {
    super(message);
    this.name = "ZipError";
  }
}

/** The most bytes of one unpacked entry. */
export const MAX_ENTRY_BYTES = 512 * 1024 * 1024;

const END_OF_DIRECTORY = 0x06054b50;
const CENTRAL_ENTRY = 0x02014b50;
const LOCAL_ENTRY = 0x04034b50;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c >>> 0;
  }
  return table;
})();

/** The CRC-32 of `bytes`, as an unsigned number. */
export function crc32(bytes) {
  let c = 0xffffffff;
  for (let i = 0; i < bytes.length; i += 1) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * The entries of a zip file: `{ name, method, flags, crc, compressedSize, size, offset }`.
 * Throws a ZipError if the bytes are not a zip file this reader can read.
 */
export function listZip(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  // The end-of-directory record is in the last 22 bytes plus a comment of up to 65535.
  let at = -1;
  for (let i = bytes.length - 22; i >= Math.max(0, bytes.length - 22 - 0xffff); i -= 1) {
    if (view.getUint32(i, true) === END_OF_DIRECTORY) {
      at = i;
      break;
    }
  }
  if (at < 0) throw new ZipError("this is not a zip file (no end-of-directory record)");
  const count = view.getUint16(at + 10, true);
  const directoryLength = view.getUint32(at + 12, true);
  const directoryOffset = view.getUint32(at + 16, true);
  if (count === 0xffff || directoryLength === 0xffffffff || directoryOffset === 0xffffffff) {
    throw new ZipError("this zip file uses zip64, which is not supported");
  }
  if (directoryOffset + directoryLength > bytes.length) {
    throw new ZipError("the zip file is cut short (the directory runs past its end)");
  }
  const decoder = new TextDecoder();
  const entries = [];
  let p = directoryOffset;
  for (let i = 0; i < count; i += 1) {
    if (p + 46 > bytes.length || view.getUint32(p, true) !== CENTRAL_ENTRY) {
      throw new ZipError("the zip directory is damaged");
    }
    const nameLength = view.getUint16(p + 28, true);
    const extraLength = view.getUint16(p + 30, true);
    const commentLength = view.getUint16(p + 32, true);
    const name = decoder.decode(bytes.subarray(p + 46, p + 46 + nameLength));
    entries.push({
      name,
      flags: view.getUint16(p + 8, true),
      method: view.getUint16(p + 10, true),
      crc: view.getUint32(p + 16, true),
      compressedSize: view.getUint32(p + 20, true),
      size: view.getUint32(p + 24, true),
      offset: view.getUint32(p + 42, true),
    });
    p += 46 + nameLength + extraLength + commentLength;
  }
  return entries;
}

async function inflateRaw(compressed) {
  if (typeof DecompressionStream === "undefined") {
    throw new ZipError("this browser cannot unpack compressed zip entries (no DecompressionStream)");
  }
  const stream = new Blob([compressed]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Unpacks one entry (from `listZip`) and checks its size and CRC-32. */
export async function readEntry(bytes, entry) {
  if (entry.flags & 1) throw new ZipError(`${entry.name} is encrypted, which is not supported`);
  if (entry.method !== 0 && entry.method !== 8) {
    throw new ZipError(`${entry.name} uses compression method ${entry.method}; only stored and deflate are supported`);
  }
  if (entry.size > MAX_ENTRY_BYTES) {
    throw new ZipError(`${entry.name} is ${entry.size} bytes; the limit is ${MAX_ENTRY_BYTES}`);
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (entry.offset + 30 > bytes.length || view.getUint32(entry.offset, true) !== LOCAL_ENTRY) {
    throw new ZipError(`${entry.name}: the local header is damaged`);
  }
  const start = entry.offset + 30 + view.getUint16(entry.offset + 26, true) + view.getUint16(entry.offset + 28, true);
  if (start + entry.compressedSize > bytes.length) {
    throw new ZipError(`${entry.name}: the zip file is cut short (this entry runs past its end)`);
  }
  const raw = bytes.subarray(start, start + entry.compressedSize);
  const data = entry.method === 0 ? raw.slice() : await inflateRaw(raw);
  if (data.length !== entry.size) {
    throw new ZipError(`${entry.name}: ${data.length} bytes unpacked, ${entry.size} expected`);
  }
  if (crc32(data) !== entry.crc) throw new ZipError(`${entry.name}: the CRC-32 does not match (the file is damaged)`);
  return data;
}

/**
 * The first entry whose last path part is `basename`, unpacked; `null` if there is none.
 * (An artifact keeps its files wherever the workflow put them.)
 */
export async function findInZip(bytes, basename) {
  const entry = listZip(bytes).find((e) => !e.name.endsWith("/") && e.name.split("/").pop() === basename);
  return entry ? readEntry(bytes, entry) : null;
}
