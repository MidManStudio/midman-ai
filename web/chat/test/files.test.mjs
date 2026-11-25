// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/files.test.mjs"
// ============================================================================
// Tests of files.js with fake files (a name and an arrayBuffer()) and zips made here.
// Run with: node --test web/chat/test/files.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { crc32 as nodeCrc32 } from "node:zlib";
import { FilesError, pickModelFiles } from "../files.js";

const enc = new TextEncoder();

function file(name, content) {
  const bytes = typeof content === "string" ? enc.encode(content) : content;
  return { name, arrayBuffer: async () => bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength) };
}

/** A zip of stored entries: enough for the picker, which only cares what is inside. */
function zipOf(entries) {
  const u16 = (n) => [n & 255, (n >> 8) & 255];
  const u32 = (n) => [n & 255, (n >>> 8) & 255, (n >>> 16) & 255, (n >>> 24) & 255];
  const parts = [];
  const central = [];
  let offset = 0;
  for (const [name, data] of Object.entries(entries)) {
    const n = enc.encode(name);
    const head = [...u32(0x04034b50), ...u16(20), ...u16(0), ...u16(0), ...u16(0), ...u16(0), ...u32(nodeCrc32(data)), ...u32(data.length), ...u32(data.length), ...u16(n.length), ...u16(0)];
    parts.push(Uint8Array.from(head), n, data);
    central.push(Uint8Array.from([...u32(0x02014b50), ...u16(20), ...u16(20), ...u16(0), ...u16(0), ...u16(0), ...u16(0), ...u32(nodeCrc32(data)), ...u32(data.length), ...u32(data.length), ...u16(n.length), ...u16(0), ...u16(0), ...u16(0), ...u16(0), ...u32(0), ...u32(offset)]), n);
    offset += head.length + n.length + data.length;
  }
  const dir = Buffer.concat(central);
  const end = Uint8Array.from([...u32(0x06054b50), ...u16(0), ...u16(0), ...u16(Object.keys(entries).length), ...u16(Object.keys(entries).length), ...u32(dir.length), ...u32(offset), ...u16(0)]);
  return new Uint8Array(Buffer.concat([...parts, dir, end]));
}

const WEIGHTS = new Uint8Array([1, 2, 3, 4]);

test("the two files of a run, in either order", async () => {
  for (const files of [
    [file("weights.safetensors", WEIGHTS), file("tokenizer.txt", "tok")],
    [file("tokenizer.txt", "tok"), file("weights.safetensors", WEIGHTS)],
  ]) {
    const got = await pickModelFiles(files);
    assert.deepEqual(got.weights, WEIGHTS);
    assert.equal(got.tokenizer, "tok");
    assert.equal(got.weightsName, "weights.safetensors");
    assert.equal(got.tokenizerName, "tokenizer.txt");
  }
});

test("a state file or a renamed file is taken when nothing is named better", async () => {
  const state = await pickModelFiles([file("state.safetensors", WEIGHTS), file("tokenizer.txt", "t")]);
  assert.equal(state.weightsName, "state.safetensors");
  const renamed = await pickModelFiles([file("tiny-run-12.safetensors", WEIGHTS), file("my-vocab.txt", "t")]);
  assert.deepEqual([renamed.weightsName, renamed.tokenizerName], ["tiny-run-12.safetensors", "my-vocab.txt"]);
  // A file named weights.safetensors beats another .safetensors that came first.
  const both = await pickModelFiles([file("other.safetensors", new Uint8Array([9])), file("weights.safetensors", WEIGHTS), file("tokenizer.txt", "t")]);
  assert.deepEqual(both.weights, WEIGHTS);
});

test("the zip of a Train run's artifact holds both, wherever they sit, and other files are ignored", async () => {
  const zip = zipOf({
    "train-run/notes.md": enc.encode("ignored"),
    "train-run/out/weights.safetensors": WEIGHTS,
    "train-run/out/tokenizer.txt": enc.encode("tok from the zip"),
    "train-run/shards/held-0.mmtokens": new Uint8Array(10),
  });
  const got = await pickModelFiles([file("train-run-42160346315.zip", zip), file("readme.md", "ignored")]);
  assert.deepEqual(got.weights, WEIGHTS);
  assert.equal(got.tokenizer, "tok from the zip");
  assert.match(got.weightsName, /^train-run-42160346315\.zip: weights\.safetensors$/);
});

test("a zip and a loose file can be mixed: the tokenizer from one, the weights from the other", async () => {
  const zip = zipOf({ "x/tokenizer.txt": enc.encode("from zip") });
  const got = await pickModelFiles([file("a.zip", zip), file("weights.safetensors", WEIGHTS)]);
  assert.equal(got.tokenizer, "from zip");
  assert.deepEqual(got.weights, WEIGHTS);
});

test("missing pieces are named, with the files that were seen", async () => {
  await assert.rejects(pickModelFiles([]), (e) => e instanceof FilesError && /no files/.test(e.message));
  await assert.rejects(pickModelFiles([file("weights.safetensors", WEIGHTS)]), (e) => /no tokenizer\.txt among the files given \(weights\.safetensors\)/.test(e.message));
  await assert.rejects(pickModelFiles([file("tokenizer.txt", "t"), file("photo.jpg", "x")]), (e) => /no weights\.safetensors among the files given \(tokenizer\.txt, photo\.jpg\)/.test(e.message));
  await assert.rejects(pickModelFiles([file("photo.jpg", "x")]), (e) => /no weights\.safetensors and tokenizer\.txt/.test(e.message));
  await assert.rejects(pickModelFiles([file("empty.zip", zipOf({ "readme.md": enc.encode("x") }))]), (e) => /no weights\.safetensors and tokenizer\.txt/.test(e.message));
});

test("a tokenizer that is not UTF-8 text is a clear error, and a bad zip is a zip error", async () => {
  await assert.rejects(
    pickModelFiles([file("weights.safetensors", WEIGHTS), file("tokenizer.txt", new Uint8Array([0xff, 0xfe]))]),
    (e) => e instanceof FilesError && /tokenizer\.txt is not UTF-8 text/.test(e.message),
  );
  await assert.rejects(pickModelFiles([file("broken.zip", "not a zip at all, but long enough to look at")]), /not a zip file/);
});

test("a zip is a zip whatever the case of its name, and the first zip's weights win", async () => {
  const both = zipOf({ "r/weights.safetensors": WEIGHTS, "r/tokenizer.txt": enc.encode("tok") });
  const got = await pickModelFiles([file("TRAIN-RUN.ZIP", both)]);
  assert.deepEqual(got.weights, WEIGHTS);
  assert.equal(got.tokenizer, "tok");
  const other = new Uint8Array([9, 9, 9]);
  const first = zipOf({ "a/weights.safetensors": WEIGHTS });
  const second = zipOf({ "b/weights.safetensors": other, "b/tokenizer.txt": enc.encode("tok2") });
  const picked = await pickModelFiles([file("one.zip", first), file("two.zip", second)]);
  assert.deepEqual(picked.weights, WEIGHTS, "the first zip that has weights is the one used");
  assert.equal(picked.tokenizer, "tok2", "and the tokenizer comes from the zip that has it");
  assert.match(picked.weightsName, /^one\.zip/);
});
