// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/chat.dom.test.mjs"
// ============================================================================
// End-to-end test of the chat page: the real index.html in a headless DOM (jsdom), the real
// page code, and the real host and WebAssembly engine behind a fake worker that passes the
// messages straight through, driven by file choices and clicks. Run with:
//
//   MIDMAN_WASM=path/to/midman_api.wasm MIDMAN_CHAT_FIXTURE=build/chat-fixture \
//     node --test web/chat/test/chat.dom.test.mjs
//
// jsdom is a test-only dependency: `npm install --no-save jsdom`. Set JSDOM_PATH to use a
// copy elsewhere, and REQUIRE_DOM=1 to fail instead of skip when it is missing.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { formatParameters, init } from "../chat.js";
import { createHost } from "../host.js";
import { loadEngine, loadFixture } from "./support.mjs";

let JSDOM;
try {
  ({ JSDOM } = await import(process.env.JSDOM_PATH ?? "jsdom"));
} catch (e) {
  if (process.env.REQUIRE_DOM === "1") throw e;
}
const skip = JSDOM ? false : "jsdom is not installed (npm install --no-save jsdom)";

const html = readFileSync(new URL("../index.html", import.meta.url), "utf8");
const engine = await loadEngine();
const fixture = loadFixture();

/** Waits until `check()` is true, letting the event loop run. */
async function until(check, what, limitMs = 20_000) {
  const began = Date.now();
  while (!check()) {
    if (Date.now() - began > limitMs) throw new Error(`timed out waiting for ${what}`);
    await new Promise((resolve) => setTimeout(resolve, 2));
  }
}

function fakeFile(name, content) {
  const bytes = typeof content === "string" ? new TextEncoder().encode(content) : content;
  return { name, arrayBuffer: async () => bytes.slice().buffer };
}

/**
 * A page wired to a fake worker. With `real`, the worker is the real host over the real
 * engine; otherwise it only records what the page sends, and the test plays the worker.
 */
function page({ real = true, createWorker } = {}) {
  const dom = new JSDOM(html, { pretendToBeVisual: true });
  const { document, window } = dom.window;
  const worker = { posted: [], onmessage: null, onerror: null };
  let host = null;
  if (real) {
    host = createHost({
      post: (data) => worker.onmessage?.({ data }),
      loadEngine: async () => engine,
    });
  }
  worker.postMessage = (message) => {
    worker.posted.push(message);
    host?.handle(message);
  };
  const clock = { t: 0 };
  const controller = init(document, {
    createWorker: createWorker ?? (() => worker),
    now: () => clock.t,
  });
  const $ = (id) => document.getElementById(id);
  const fire = (el, type) => el.dispatchEvent(new window.Event(type, { bubbles: true }));
  const click = (id) => $(id).dispatchEvent(new window.MouseEvent("click", { bubbles: true }));
  const choose = (...files) => {
    Object.defineProperty($("files"), "files", { value: files, configurable: true });
    fire($("files"), "change");
  };
  const reply = (data) => worker.onmessage({ data });
  return { dom, document, worker, controller, clock, $, fire, click, choose, reply, text: (id) => $(id).textContent };
}

const FILES = () => [fakeFile("weights.safetensors", fixture.weights), fakeFile("tokenizer.txt", fixture.tokenizer)];

async function loaded(options) {
  const p = page(options);
  p.choose(...FILES());
  if (options?.real === false) {
    await until(() => p.worker.posted.length > 0, "the load message");
    p.reply({ type: "loaded", info: fixture.expected.info, build: "plain", memory: 1 });
  } else {
    await until(() => p.controller.state() === "ready", "the model to load");
  }
  return p;
}

test("the page starts with no model and nothing to write with", { skip }, () => {
  const p = page();
  assert.equal(p.text("load-status"), "No model loaded.");
  assert.equal(p.$("controls").hidden, true);
  assert.equal(p.$("write").disabled, true);
  assert.equal(p.$("stop").disabled, true);
  assert.equal(p.$("files").disabled, false);
  assert.equal(p.controller.state(), "idle");
});

test("choosing the two files loads the model and shows what it is", { skip }, async () => {
  const p = page();
  p.choose(...FILES());
  assert.equal(p.controller.state(), "loading");
  assert.equal(p.$("files").disabled, true, "no second choice while one loads");
  await until(() => p.controller.state() === "ready", "the model to load");
  assert.match(p.text("model-info"), /^smoke · 118K parameters · window 128 tokens · plain build · fill-in-the-middle tokens$/);
  assert.match(p.text("load-status"), /^Loaded weights\.safetensors and tokenizer\.txt\.$/);
  assert.equal(p.$("controls").hidden, false);
  assert.equal(p.$("write").disabled, false);
  assert.equal(p.$("suffix").disabled, false);
  const sent = p.worker.posted[0];
  assert.deepEqual([sent.type, sent.preset, sent.tokenizer], ["load", -1, fixture.tokenizer]);
  assert.equal(sent.weights.byteLength, fixture.weights.length);
});

test("writing streams into the page and ends with the numbers; the text is what the native build wrote", { skip }, async () => {
  const p = await loaded();
  const want = fixture.expected.requests[0];
  p.$("prompt").value = want.prompt;
  p.$("max_new").value = String(want.max_new);
  p.$("temperature").value = String(want.temperature);
  p.$("top_k").value = String(want.top_k);
  p.$("top_p").value = String(want.top_p);
  p.$("seed").value = String(want.seed);
  p.clock.t = 1000;
  p.click("write");
  assert.equal(p.controller.state(), "writing");
  assert.equal(p.$("stop").disabled, false);
  assert.equal(p.$("write").disabled, true);
  p.clock.t = 3000; // two seconds by the page's clock when the text ends
  await until(() => p.controller.state() === "ready", "the text to end");
  const spans = [...p.$("out").children];
  assert.equal(spans.length, 3);
  assert.equal(spans[0].textContent, want.prompt);
  assert.equal(spans[1].className, "new");
  assert.equal(spans[1].textContent, want.text);
  assert.equal(spans[2].textContent, "");
  assert.match(p.text("stats"), new RegExp(`^${want.new_tokens} new tokens in 2\\.0 s \\(\\d+ tokens/s\\) · reached the limit$`));
  const write = p.worker.posted.find((m) => m.type === "write");
  assert.deepEqual(write.request, { prompt: want.prompt, max_new: 40, temperature: 0.8, top_k: 40, top_p: 0.95, seed: 1 });
});

test("a fill sends the suffix and shows it after the new text; an empty suffix is not sent", { skip }, async () => {
  const p = await loaded();
  const want = fixture.expected.requests[2];
  p.$("prompt").value = want.prompt;
  p.$("suffix").value = want.suffix;
  p.$("max_new").value = String(want.max_new);
  p.$("seed").value = String(want.seed);
  p.click("write");
  await until(() => p.controller.state() === "ready", "the fill to end");
  const spans = [...p.$("out").children];
  assert.equal(spans[1].textContent, want.text);
  assert.equal(spans[2].textContent, want.suffix);
  assert.equal(p.worker.posted.at(-1).request.suffix, want.suffix);
  p.$("suffix").value = "";
  p.click("write");
  await until(() => p.controller.state() === "ready", "the next text");
  assert.equal("suffix" in p.worker.posted.at(-1).request, false);
});

test("the stop button sends a stop only while writing, and the text ends as stopped", { skip }, async () => {
  const p = await loaded({ real: false });
  p.click("stop");
  assert.equal(p.worker.posted.filter((m) => m.type === "stop").length, 0, "nothing to stop");
  p.click("write");
  const id = p.worker.posted.at(-1).id;
  p.reply({ type: "text", id, text: "abc" });
  p.click("stop");
  assert.equal(p.worker.posted.at(-1).type, "stop");
  p.reply({ type: "text", id, text: "d" });
  p.reply({ type: "done", id, report: { finish: "stopped", new_tokens: 4, dropped_tokens: 0, prompt_tokens: 11 } });
  assert.equal(p.$("out").children[1].textContent, "abcd");
  assert.match(p.text("stats"), /· stopped$/);
  assert.equal(p.controller.state(), "ready");
});

test("messages of an earlier text are ignored, and a cut prompt is reported", { skip }, async () => {
  const p = await loaded({ real: false });
  p.click("write");
  const first = p.worker.posted.at(-1).id;
  p.reply({ type: "done", id: first, report: { finish: "max_tokens", new_tokens: 1, dropped_tokens: 0, prompt_tokens: 1 } });
  p.click("write");
  const second = p.worker.posted.at(-1).id;
  assert.notEqual(first, second);
  p.reply({ type: "text", id: first, text: "STALE" });
  p.reply({ type: "done", id: first, report: { finish: "stopped", new_tokens: 9, dropped_tokens: 0, prompt_tokens: 1 } });
  assert.equal(p.controller.state(), "writing", "a stale done does not end the new text");
  p.reply({ type: "text", id: second, text: "fresh" });
  p.reply({ type: "done", id: second, report: { finish: "context_full", new_tokens: 5, dropped_tokens: 236, prompt_tokens: 64 } });
  assert.equal(p.$("out").children[1].textContent, "fresh");
  assert.match(p.text("stats"), /· the window is full · 236 tokens of the prompt were cut to fit the window$/);
});

test("what the model writes is shown as text, never read as HTML", { skip }, async () => {
  const p = await loaded({ real: false });
  p.$("prompt").value = "<b>bold</b><img src=x onerror=alert(1)>";
  p.click("write");
  const id = p.worker.posted.at(-1).id;
  p.reply({ type: "text", id, text: '<script>alert("x")</script><i>it</i>' });
  p.reply({ type: "done", id, report: { finish: "stopped", new_tokens: 1, dropped_tokens: 0, prompt_tokens: 1 } });
  assert.equal(p.$("out").querySelectorAll("img, script, b, i").length, 0);
  assert.equal(p.$("out").children[0].textContent, "<b>bold</b><img src=x onerror=alert(1)>");
  assert.equal(p.$("out").children[1].textContent, '<script>alert("x")</script><i>it</i>');
});

test("a form that is wrong is not sent, and says which field", { skip }, async () => {
  const p = await loaded({ real: false });
  const before = p.worker.posted.length;
  for (const [id, value, wanted] of [
    ["max_new", "0", /Max new tokens must be a whole number, 1 or more/],
    ["max_new", "2.5", /Max new tokens/],
    ["temperature", "-1", /Temperature must be a number, 0 or more/],
    ["temperature", "", /Temperature/],
    ["top_k", "-3", /Top-k must be a whole number, 0 or more/],
    ["top_k", "  ", /Top-k/],
    ["seed", "", /Seed must be a whole number/],
    ["top_p", "", /Top-p must be a number above 0/],
    ["top_p", "0", /Top-p must be a number above 0/],
    ["top_p", "1.5", /Top-p/],
    ["seed", "1.5", /Seed must be a whole number/],
    ["seed", String(2 ** 54), /Seed must be at most 2\^53/],
  ]) {
    const was = p.$(id).value;
    p.$(id).value = value;
    p.click("write");
    assert.equal(p.$("error").hidden, false, `${id}=${value}`);
    assert.match(p.text("error"), wanted, `${id}=${value}`);
    assert.equal(p.controller.state(), "ready");
    p.$(id).value = was;
  }
  assert.equal(p.worker.posted.length, before, "nothing was sent");
  p.click("write");
  assert.equal(p.$("error").hidden, true, "a good form clears the message");
  assert.equal(p.worker.posted.length, before + 1);
});

test("files that are not a model are refused with what was seen", { skip }, async () => {
  const p = page({ real: false });
  p.choose(fakeFile("photo.jpg", "x"), fakeFile("tokenizer.txt", "t"));
  await until(() => p.controller.state() === "idle" && !p.$("error").hidden, "the refusal");
  assert.match(p.text("error"), /no weights\.safetensors among the files given \(photo\.jpg, tokenizer\.txt\)/);
  assert.equal(p.text("load-status"), "No model loaded.");
  assert.equal(p.worker.posted.length, 0, "nothing reached the worker");
  assert.equal(p.$("files").disabled, false, "the person can try again");
  assert.equal(p.$("controls").hidden, true);
});

test("a model the worker cannot load is an error and leaves no model", { skip }, async () => {
  const p = page();
  p.choose(fakeFile("weights.safetensors", new Uint8Array([1, 2, 3, 4])), fakeFile("tokenizer.txt", fixture.tokenizer));
  await until(() => !p.$("error").hidden, "the error");
  assert.equal(p.controller.state(), "idle");
  assert.equal(p.controller.info(), null);
  assert.equal(p.text("load-status"), "No model loaded.");
  assert.equal(p.$("controls").hidden, true);
  // A good model afterwards works, and clears the error.
  p.choose(...FILES());
  await until(() => p.controller.state() === "ready", "the good model");
  assert.equal(p.$("error").hidden, true);
});

test("an error while writing keeps the model and the text so far", { skip }, async () => {
  const p = await loaded({ real: false });
  p.click("write");
  const id = p.worker.posted.at(-1).id;
  p.reply({ type: "text", id, text: "partial" });
  p.reply({ type: "error", where: "write", id, message: "the model broke" });
  assert.equal(p.text("error"), "the model broke");
  assert.equal(p.controller.state(), "ready");
  assert.equal(p.$("out").children[1].textContent, "partial");
});

test("a worker that cannot start, or dies, is an error the person can read", { skip }, async () => {
  const p = page({ createWorker: () => { throw new Error("module workers are not supported"); } });
  p.choose(...FILES());
  await until(() => !p.$("error").hidden, "the error");
  assert.match(p.text("error"), /could not start the page's worker: module workers are not supported/);
  assert.equal(p.controller.state(), "idle");
  const q = await loaded({ real: false });
  q.worker.onerror({ message: "out of memory" });
  assert.match(q.text("error"), /The page's worker failed: out of memory/);
  assert.equal(q.controller.state(), "idle");
  assert.equal(q.controller.info(), null);
});

test("a model without fill tokens disables the suffix and says so", { skip }, async () => {
  const p = page({ real: false });
  p.choose(...FILES());
  await until(() => p.worker.posted.length > 0, "the load message");
  p.reply({ type: "loaded", info: { ...fixture.expected.info, fim: false }, build: "simd", memory: 1 });
  assert.equal(p.$("suffix").disabled, true);
  assert.match(p.$("suffix").placeholder, /no fill-in-the-middle tokens/);
  assert.doesNotMatch(p.text("model-info"), /fill-in-the-middle/);
  assert.match(p.text("model-info"), /simd build/);
  p.$("suffix").value = "ignored";
  p.click("write");
  assert.equal("suffix" in p.worker.posted.at(-1).request, false);
});

test("sizes are written the way a person reads them", { skip }, () => {
  assert.equal(formatParameters(117568), "118K");
  assert.equal(formatParameters(1315968), "1.3M");
  assert.equal(formatParameters(3443136), "3.4M");
  assert.equal(formatParameters(7_240_000_000), "7.2B");
  assert.equal(formatParameters(950), "950");
});

test("the page has what a phone needs: a viewport, labelled controls, and no inline script", { skip }, () => {
  const p = page();
  assert.ok(p.document.querySelector('meta[name="viewport"]'));
  assert.equal(p.document.querySelectorAll("script:not([src])").length, 0, "the CSP forbids inline scripts");
  assert.equal(p.document.querySelector("script[type=module]").getAttribute("src"), "boot.js");
  for (const el of p.document.querySelectorAll("input, textarea")) {
    assert.ok(el.closest("label"), `${el.id} has a label`);
  }
  assert.equal(p.$("error").getAttribute("role"), "alert");
  assert.ok(p.document.querySelector('link[href="../shared/theme.css"]'));
});
