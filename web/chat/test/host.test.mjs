// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/host.test.mjs"
// ============================================================================
// Tests of host.js (what runs in the page's worker) with the real WebAssembly build and the
// fixture model: the messages in and out, streaming, stopping, and every way to misuse it.
// Run with: node --test web/chat/test/host.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { createHost } from "../host.js";
import { defaultYield } from "../session.js";
import { loadEngine, loadFixture } from "./support.mjs";

const engine = await loadEngine();
const fixture = loadFixture();

/** A host and the messages it sends. `yieldToHost` can be replaced to act between steps. */
function makeHost({ yieldToHost = defaultYield } = {}) {
  const sent = [];
  const host = createHost({ post: (m) => sent.push(m), loadEngine: async () => engine, yieldToHost });
  return { host, sent, ofType: (type) => sent.filter((m) => m.type === type) };
}

function loadMessage(overrides = {}) {
  // A copy: a real worker is handed a transferred buffer, and the host must not need it back.
  return { type: "load", weights: fixture.weights.slice().buffer, tokenizer: fixture.tokenizer, ...overrides };
}

function requestOf(want) {
  const request = { ...want };
  for (const key of ["text", "finish", "prompt_tokens", "dropped_tokens", "new_tokens"]) delete request[key];
  return request;
}

test("loading answers with what the model is", async () => {
  const { host, sent } = makeHost();
  await host.handle(loadMessage());
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, "loaded");
  assert.deepEqual(sent[0].info, fixture.expected.info);
  assert.ok(sent[0].memory > 0);
});

test("a write streams the text and ends with a report that matches the native build", async () => {
  const { host, sent, ofType } = makeHost();
  await host.handle(loadMessage());
  for (const [i, want] of fixture.expected.requests.entries()) {
    sent.length = 0;
    await host.handle({ type: "write", id: 40 + i, request: requestOf(want) });
    const texts = ofType("text");
    assert.ok(texts.every((m) => m.id === 40 + i && m.text.length > 0), "pieces carry the id and are never empty");
    assert.equal(texts.map((m) => m.text).join(""), want.text, `request ${i}`);
    const done = sent.at(-1);
    assert.equal(done.type, "done");
    assert.equal(done.id, 40 + i);
    assert.equal(done.report.finish, want.finish);
    assert.equal(done.report.new_tokens, want.new_tokens);
    assert.equal(done.report.dropped_tokens, want.dropped_tokens);
    assert.equal(ofType("error").length, 0);
  }
});

test("a text arrives in several pieces, not all at the end", async () => {
  const { host, ofType } = makeHost();
  await host.handle(loadMessage());
  await host.handle({ type: "write", id: 1, request: requestOf(fixture.expected.requests[0]) });
  assert.ok(ofType("text").length >= 3, `${ofType("text").length} pieces`);
});

test("stop between two steps ends the text there; a new write works afterwards", async () => {
  let yields = 0;
  const { host, sent, ofType } = makeHost({
    yieldToHost: async () => {
      yields += 1;
      if (yields === 3) await host.handle({ type: "stop" }); // as if the page's click arrived now
    },
  });
  await host.handle(loadMessage());
  await host.handle({ type: "write", id: 7, request: { prompt: "x", max_new: 100, temperature: 1.5, top_k: 0, top_p: 1 } });
  const done = sent.at(-1);
  assert.equal(done.type, "done");
  assert.equal(done.report.finish, "stopped");
  assert.ok(done.report.new_tokens > 0 && done.report.new_tokens < 100, `${done.report.new_tokens}`);
  assert.ok(ofType("text").length > 0);
  // The stop is not remembered by the next text.
  yields = -1000;
  sent.length = 0;
  await host.handle({ type: "write", id: 8, request: requestOf(fixture.expected.requests[0]) });
  assert.equal(sent.at(-1).report.finish, fixture.expected.requests[0].finish);
});

test("a stop with nothing being written is harmless", async () => {
  const { host, sent } = makeHost();
  await host.handle({ type: "stop" });
  await host.handle(loadMessage());
  await host.handle({ type: "stop" });
  await host.handle({ type: "write", id: 1, request: requestOf(fixture.expected.requests[0]) });
  assert.equal(sent.at(-1).report.finish, fixture.expected.requests[0].finish, "the early stop did not end this text");
});

test("mistakes are error messages, never exceptions, and the host goes on", async () => {
  const { host, sent, ofType } = makeHost();
  await host.handle({ type: "write", id: 1, request: {} });
  assert.deepEqual([sent[0].type, sent[0].where, sent[0].id], ["error", "write", 1]);
  assert.match(sent[0].message, /no model is loaded/);
  await host.handle({ type: "nonsense" });
  assert.match(sent.at(-1).message, /unknown message type "nonsense"/);
  await host.handle(null);
  assert.equal(sent.at(-1).type, "error");
  // A model that cannot be loaded.
  await host.handle(loadMessage({ weights: new Uint8Array([1, 2, 3]).buffer }));
  assert.equal(sent.at(-1).where, "load");
  await host.handle({ type: "write", id: 2, request: {} });
  assert.match(sent.at(-1).message, /no model is loaded/, "a failed load leaves no model");
  // A good load, then a bad request, then a good one.
  await host.handle(loadMessage());
  await host.handle({ type: "write", id: 3, request: { max_new: 0 } });
  const bad = sent.at(-1);
  assert.deepEqual([bad.type, bad.where, bad.id], ["error", "write", 3]);
  assert.match(bad.message, /at least 1/);
  await host.handle({ type: "write", id: 4, request: requestOf(fixture.expected.requests[0]) });
  assert.equal(sent.at(-1).type, "done");
  assert.equal(ofType("loaded").length, 1);
});

test("a second write, a load or an unload while writing are refused, and the first text is not hurt", async () => {
  let attempted = false;
  const { host, sent } = makeHost({
    yieldToHost: async () => {
      if (attempted) return;
      attempted = true;
      await host.handle({ type: "write", id: 99, request: {} });
      await host.handle(loadMessage());
      await host.handle({ type: "unload" });
    },
  });
  await host.handle(loadMessage());
  sent.length = 0;
  await host.handle({ type: "write", id: 1, request: requestOf(fixture.expected.requests[0]) });
  const errors = sent.filter((m) => m.type === "error");
  assert.deepEqual(errors.map((e) => e.where), ["write", "load", "unload"]);
  assert.match(errors[0].message, /already being written/);
  assert.match(errors[1].message, /stop it first/);
  assert.equal(sent.at(-1).type, "done");
  assert.equal(sent.at(-1).report.finish, fixture.expected.requests[0].finish);
});

test("loading another model replaces the first, and unloading frees it", async () => {
  const { host, sent } = makeHost();
  await host.handle(loadMessage());
  await host.handle(loadMessage());
  assert.deepEqual(sent.map((m) => m.type), ["loaded", "loaded"]);
  await host.handle({ type: "unload" });
  assert.equal(sent.at(-1).type, "unloaded");
  await host.handle({ type: "write", id: 1, request: {} });
  assert.match(sent.at(-1).message, /no model is loaded/);
  await host.handle({ type: "unload" }); // again: fine
  assert.equal(sent.at(-1).type, "unloaded");
});

test("loading models again and again does not pile them up in memory", async () => {
  const { host } = makeHost();
  await host.handle(loadMessage());
  const before = engine.memoryBytes;
  for (let i = 0; i < 20; i += 1) await host.handle(loadMessage());
  // A model is about half a megabyte of weights and its copies: twenty kept alive would add
  // 10 MB or more, while the old one being freed first lets the next load reuse its memory.
  assert.ok(engine.memoryBytes - before < 6 * 1024 * 1024, `${before} -> ${engine.memoryBytes}`);
  await host.handle({ type: "unload" });
});
