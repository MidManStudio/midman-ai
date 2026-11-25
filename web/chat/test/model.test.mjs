// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/model.test.mjs"
// ============================================================================
// Tests of model.js against the real WebAssembly build, with the model and the native
// build's answers from the Rust example `chat_fixture`. Run with:
//
//   cargo run -p midman-api --example chat_fixture -- build/chat-fixture
//   MIDMAN_WASM=path/to/midman_api.wasm MIDMAN_CHAT_FIXTURE=build/chat-fixture \
//     node --test web/chat/test/model.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { EngineError } from "../../lab/engine.js";
import { Model } from "../model.js";
import { loadEngine, loadFixture, loadSimdEngine } from "./support.mjs";

const engine = await loadEngine();
const fixture = loadFixture();

function load() {
  return Model.load(engine, { weights: fixture.weights, tokenizer: fixture.tokenizer });
}

/** Writes a request a few tokens at a time; returns the text and the report. */
function writeAll(model, request, size) {
  model.start(request);
  let text = "";
  for (;;) {
    const step = model.step(size);
    text += step.text;
    if (step.done) return { text, report: model.report() };
  }
}

test("a model loads and says what it is", () => {
  const model = load();
  assert.deepEqual(model.info, fixture.expected.info);
  model.destroy();
});

test("the browser build writes what the native build writes, for every request and step size", () => {
  const model = load();
  for (const [i, want] of fixture.expected.requests.entries()) {
    const request = { ...want };
    for (const key of ["text", "finish", "prompt_tokens", "dropped_tokens", "new_tokens"]) delete request[key];
    for (const size of [1, 5, 1000]) {
      const { text, report } = writeAll(model, request, size);
      assert.equal(text, want.text, `request ${i}, step size ${size}`);
      assert.equal(report.finish, want.finish, `request ${i}`);
      assert.equal(report.prompt_tokens, want.prompt_tokens);
      assert.equal(report.dropped_tokens, want.dropped_tokens);
      assert.equal(report.new_tokens, want.new_tokens);
    }
  }
  model.destroy();
});

test("the SIMD build writes the same text as the plain build", { skip: !process.env.MIDMAN_WASM_SIMD }, async () => {
  const simd = await loadSimdEngine();
  if (simd === null) return; // this runtime has no WebAssembly SIMD
  const model = Model.load(simd, { weights: fixture.weights, tokenizer: fixture.tokenizer });
  for (const [i, want] of fixture.expected.requests.entries()) {
    const request = { ...want };
    for (const key of ["text", "finish", "prompt_tokens", "dropped_tokens", "new_tokens"]) delete request[key];
    assert.equal(writeAll(model, request, 7).text, want.text, `request ${i}`);
  }
  model.destroy();
});

test("the texts have characters that need care: replacement characters survive the trip", () => {
  const text = fixture.expected.requests.map((r) => r.text).join("");
  assert.ok(text.includes("\uFFFD"), "the fixture is meant to include bytes that are not UTF-8");
  assert.ok(/[\u0000-\u001f]/.test(text), "and control characters");
});

test("stop ends the text where it is, and a step after the end writes nothing", () => {
  const model = load();
  model.start({ prompt: "x", max_new: 100, temperature: 1.5, top_k: 0, top_p: 1 });
  model.step(3);
  assert.ok(model.report().finish === null);
  model.stop();
  assert.equal(model.report().finish, "stopped");
  assert.deepEqual(model.step(3), { text: "", done: true });
  model.destroy();
});

test("a request leaves out what it does not set, with the defaults of the Rust side", () => {
  const model = load();
  const { text, report } = writeAll(model, { prompt: "fn main() {", max_new: 40 }, 8);
  assert.equal(text, fixture.expected.requests[0].text);
  assert.equal(report.new_tokens, 40);
  model.destroy();
});

test("mistakes are errors with a reason, and the model goes on after them", () => {
  const model = load();
  assert.throws(() => model.start({ max_new: 0 }), (e) => e instanceof EngineError && /at least 1/.test(e.message));
  assert.throws(() => model.start({ temperature: -1 }), EngineError);
  assert.throws(() => model.start({ seed: 2 ** 60 }), (e) => /seed/.test(e.message));
  assert.throws(() => model.start({ prompt: "x", suffix: "y", max_new: 5.5 }), EngineError);
  assert.throws(() => model.step(0), (e) => /start a text first|at least 1/.test(e.message));
  assert.equal(writeAll(model, { prompt: "fn main() {", max_new: 40 }, 4).text, fixture.expected.requests[0].text);
  model.destroy();
});

test("a model that cannot be loaded says why, and a destroyed model cannot be used", () => {
  assert.throws(
    () => Model.load(engine, { weights: new Uint8Array([1, 2, 3]), tokenizer: fixture.tokenizer }),
    (e) => e instanceof EngineError && e.message.length > 0,
  );
  assert.throws(() => Model.load(engine, { weights: fixture.weights, tokenizer: "not a tokenizer" }), EngineError);
  assert.throws(
    () => Model.load(engine, { weights: fixture.weights, tokenizer: fixture.tokenizer, preset: 99 }),
    (e) => /preset index/.test(e.message),
  );
  assert.throws(() => Model.load(engine, { weights: "no", tokenizer: "" }), EngineError);
  const model = load();
  model.destroy();
  model.destroy(); // twice is fine
  assert.throws(() => model.step(1), EngineError);
});

test("loading and destroying again and again does not leak slots or memory without bound", () => {
  const before = engine.memoryBytes;
  for (let i = 0; i < 20; i += 1) {
    const model = load();
    model.start({ prompt: "x", max_new: 2 });
    model.step(1);
    model.destroy();
  }
  // Each model is about 0.5 MB of weights; twenty of them left alive would take 10 MB or more.
  assert.ok(engine.memoryBytes - before < 8 * 1024 * 1024, `${before} -> ${engine.memoryBytes}`);
});
