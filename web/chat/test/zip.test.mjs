// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/zip.test.mjs"
// ============================================================================
// Tests of zip.js: zips made here (stored and deflated), a zip made by Python's zipfile (a
// different writer), and damaged ones. Run with: node --test web/chat/test/zip.test.mjs
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { crc32 as nodeCrc32, deflateRawSync } from "node:zlib";
import { crc32, findInZip, listZip, readEntry, ZipError } from "../zip.js";

const enc = new TextEncoder();

/** A zip file of `entries` ({ name, data, method: 0 | 8, flags?, size?, crc? }). */
function makeZip(entries, { comment = "" } = {}) {
  const parts = [];
  const central = [];
  let offset = 0;
  const u16 = (n) => [n & 255, (n >> 8) & 255];
  const u32 = (n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255];
  for (const e of entries) {
    const name = enc.encode(e.name);
    const data = e.data;
    const packed = (e.method ?? 8) === 8 ? deflateRawSync(data) : data;
    const crc = e.crc ?? nodeCrc32(data);
    const size = e.size ?? data.length;
    const head = [
      ...u32(0x04034b50), ...u16(20), ...u16(e.flags ?? 0), ...u16(e.method ?? 8), ...u16(0), ...u16(0),
      ...u32(crc), ...u32(packed.length), ...u32(size), ...u16(name.length), ...u16(0),
    ];
    parts.push(Uint8Array.from(head), name, packed);
    central.push(
      Uint8Array.from([
        ...u32(0x02014b50), ...u16(20), ...u16(20), ...u16(e.flags ?? 0), ...u16(e.method ?? 8), ...u16(0), ...u16(0),
        ...u32(crc), ...u32(packed.length), ...u32(size), ...u16(name.length), ...u16(0), ...u16(0), ...u16(0), ...u16(0),
        ...u32(0), ...u32(offset),
      ]),
      name,
    );
    offset += head.length + name.length + packed.length;
  }
  const directory = Buffer.concat(central);
  const note = enc.encode(comment);
  const end = Uint8Array.from([
    ...u32(0x06054b50), ...u16(0), ...u16(0), ...u16(entries.length), ...u16(entries.length),
    ...u32(directory.length), ...u32(offset), ...u16(note.length),
  ]);
  return new Uint8Array(Buffer.concat([...parts, directory, end, note]));
}

test("the CRC-32 is the standard one", () => {
  assert.equal(crc32(enc.encode("123456789")), 0xcbf43926);
  assert.equal(crc32(new Uint8Array(0)), 0);
  const random = new Uint8Array(100_000).map((_, i) => (i * 2654435761) >>> 24);
  assert.equal(crc32(random), nodeCrc32(random));
});

test("stored and deflated entries are listed and read back exactly", async () => {
  const text = enc.encode("hello ".repeat(1000));
  const binary = new Uint8Array(70_000).map((_, i) => (i * 7919) >>> 3);
  const zip = makeZip([
    { name: "a.txt", data: text, method: 0 },
    { name: "dir/b.bin", data: binary, method: 8 },
    { name: "empty.txt", data: new Uint8Array(0), method: 0 },
  ]);
  const entries = listZip(zip);
  assert.deepEqual(entries.map((e) => e.name), ["a.txt", "dir/b.bin", "empty.txt"]);
  assert.deepEqual(entries.map((e) => e.method), [0, 8, 0]);
  assert.deepEqual(await readEntry(zip, entries[0]), text);
  assert.deepEqual(await readEntry(zip, entries[1]), binary);
  assert.deepEqual(await readEntry(zip, entries[2]), new Uint8Array(0));
});

test("an entry is found by its last path part, wherever it sits; a missing one is null", async () => {
  const zip = makeZip([
    { name: "run/", data: new Uint8Array(0), method: 0 },
    { name: "run/shards/tokenizer.txt.bak", data: enc.encode("no"), method: 0 },
    { name: "run/deep/er/tokenizer.txt", data: enc.encode("yes"), method: 8 },
  ]);
  assert.deepEqual(await findInZip(zip, "tokenizer.txt"), enc.encode("yes"));
  assert.equal(await findInZip(zip, "weights.safetensors"), null);
  assert.equal(await findInZip(zip, "run"), null, "a directory is not a file");
});

test("a zip with a comment after its end record, and a large entry, are read", async () => {
  const big = new Uint8Array(3_000_000).map((_, i) => (i * 31) >>> 2);
  const zip = makeZip([{ name: "big.bin", data: big }], { comment: "made for the test ".repeat(50) });
  assert.deepEqual(await findInZip(zip, "big.bin"), big);
});

test("a zip written by Python's zipfile is read", async (t) => {
  const dir = mkdtempSync(join(tmpdir(), "midman-zip-"));
  const path = join(dir, "py.zip");
  const script = [
    "import sys, zipfile, os",
    "z = zipfile.ZipFile(sys.argv[1], 'w', zipfile.ZIP_DEFLATED)",
    "z.writestr('train/weights.safetensors', bytes(range(256)) * 400)",
    "z.writestr('train/tokenizer.txt', 'a tokenizer\\n' * 50)",
    "z.writestr('train/stored.txt', 'x' * 100, compress_type=zipfile.ZIP_STORED)",
    "z.close()",
  ].join("\n");
  try {
    execFileSync("python3", ["-c", script, path]);
  } catch {
    t.skip("python3 is not available");
    return;
  }
  const zip = new Uint8Array(readFileSync(path));
  assert.deepEqual(await findInZip(zip, "weights.safetensors"), new Uint8Array(256 * 400).map((_, i) => i % 256));
  assert.equal(new TextDecoder().decode(await findInZip(zip, "tokenizer.txt")), "a tokenizer\n".repeat(50));
  assert.equal(new TextDecoder().decode(await findInZip(zip, "stored.txt")), "x".repeat(100));
});

test("what is not a zip file, or not a whole one, is refused with a reason", async () => {
  assert.throws(() => listZip(new Uint8Array(0)), ZipError);
  assert.throws(() => listZip(enc.encode("this is just text, long enough to hold a record header")), /not a zip file/);
  const zip = makeZip([{ name: "a", data: enc.encode("hello world ".repeat(100)) }]);
  assert.throws(() => listZip(zip.subarray(0, zip.length - 10)), ZipError, "the end record is cut off");
  // The directory points past the end of the file.
  const bad = zip.slice();
  new DataView(bad.buffer).setUint32(bad.length - 22 + 16, 100_000, true);
  assert.throws(() => listZip(bad), /cut short/);
  // A damaged directory entry.
  const damaged = zip.slice();
  const at = new DataView(damaged.buffer).getUint32(damaged.length - 22 + 16, true);
  damaged[at] ^= 0xff;
  assert.throws(() => listZip(damaged), /directory is damaged/);
});

test("damaged and unsupported entries are refused, not read wrongly", async () => {
  const data = enc.encode("some bytes to protect ".repeat(40));
  const zip = makeZip([{ name: "a", data, method: 0 }]);
  const [entry] = listZip(zip);
  // A flipped byte in the data: the CRC says so.
  const flipped = zip.slice();
  flipped[30 + 1 + 5] ^= 0x01;
  await assert.rejects(readEntry(flipped, entry), /CRC-32 does not match/);
  // The recorded size is wrong.
  const short = makeZip([{ name: "a", data, method: 0, size: data.length + 1 }]);
  await assert.rejects(readEntry(short, listZip(short)[0]), /bytes unpacked/);
  // Encrypted, another method, too large, local header gone, data cut short.
  await assert.rejects(readEntry(zip, { ...entry, flags: 1 }), /encrypted/);
  await assert.rejects(readEntry(zip, { ...entry, method: 12 }), /compression method 12/);
  await assert.rejects(readEntry(zip, { ...entry, size: 600 * 1024 * 1024 }), /the limit is/);
  await assert.rejects(readEntry(zip, { ...entry, offset: 5 }), /local header is damaged/);
  await assert.rejects(readEntry(zip, { ...entry, compressedSize: 10_000_000 }), /cut short/);
  // Garbage that claims to be deflate.
  const fake = makeZip([{ name: "g", data, method: 0 }]);
  const [g] = listZip(fake);
  await assert.rejects(readEntry(fake, { ...g, method: 8 }));
});

test("zip64 is refused by name", () => {
  const zip = makeZip([{ name: "a", data: enc.encode("x"), method: 0 }]);
  const view = new DataView(zip.buffer);
  view.setUint16(zip.length - 22 + 10, 0xffff, true);
  assert.throws(() => listZip(zip), /zip64/);
});
