// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/session.test.mjs"
// ============================================================================
// Tests of session.js with a fake model and a fake clock: the order of the calls, the size
// of the steps, stopping between steps. Run with: node --test web/chat/test/session.test.mjs
import assert from "node:assert/strict";
import { test } from "node:test";
import { writeText } from "../session.js";

/** A model that writes the letters of `text`, one per token, and records what it was asked. */
function fakeModel(text) {
  const calls = [];
  let at = 0;
  let finish = null;
  return {
    calls,
    start(request) {
      calls.push(["start", request]);
    },
    step(n) {
      calls.push(["step", n]);
      const piece = text.slice(at, at + n);
      at += piece.length;
      if (at >= text.length) finish = "end_of_text";
      return { text: piece, done: finish !== null };
    },
    stop() {
      calls.push(["stop"]);
      finish = "stopped";
      return { text: "!" };
    },
    report() {
      return { finish, new_tokens: at };
    },
  };
}

test("the text comes in the order it was written, and the report is the model's", async () => {
  const model = fakeModel("hello world");
  let text = "";
  const report = await writeText(model, { prompt: "p" }, { onText: (t) => (text += t), yieldToHost: async () => {} });
  assert.equal(text, "hello world");
  assert.deepEqual(report, { finish: "end_of_text", new_tokens: 11 });
  assert.deepEqual(model.calls[0], ["start", { prompt: "p" }]);
});

test("steps grow while they are quick, and the host gets a turn between steps", async () => {
  const model = fakeModel("x".repeat(100));
  let yields = 0;
  const sizes = [];
  const original = model.step.bind(model);
  model.step = (n) => {
    sizes.push(n);
    return original(n);
  };
  await writeText(model, {}, { onText: () => {}, yieldToHost: async () => { yields += 1; }, now: () => 0 });
  assert.deepEqual(sizes.slice(0, 6), [1, 2, 4, 8, 16, 32]);
  assert.equal(yields, sizes.length - 1, "a yield after every step but the last");
  assert.equal(sizes.reduce((a, b) => a + b, 0) >= 100, true);
});

test("steps never grow past the cap, and they shrink when a step is slow", async () => {
  const model = fakeModel("x".repeat(2000));
  const sizes = [];
  const original = model.step.bind(model);
  let ms = 0;
  model.step = (n) => {
    sizes.push(n);
    ms += n > 8 && n < 64 ? 500 : 1; // the steps of 16 and 32 are slow
    return original(n);
  };
  await writeText(model, {}, { onText: () => {}, yieldToHost: async () => {}, now: () => ms, maxStep: 64, targetStepMs: 40 });
  assert.ok(Math.max(...sizes) <= 64, `${sizes}`);
  // 1,2,4,8,16 (slow: the next halves) then 8, then it grows again.
  assert.deepEqual(sizes.slice(0, 8), [1, 2, 4, 8, 16, 8, 16, 8]);
});

test("a stop between steps ends the text there and passes on the last bit of text", async () => {
  const model = fakeModel("x".repeat(100));
  let text = "";
  let steps = 0;
  const report = await writeText(model, {}, {
    onText: (t) => (text += t),
    shouldStop: () => steps >= 3,
    yieldToHost: async () => { steps += 1; },
    now: () => 0,
  });
  assert.equal(report.finish, "stopped");
  assert.ok(text.endsWith("!"), text);
  assert.equal(model.calls.filter((c) => c[0] === "stop").length, 1);
  assert.equal(model.calls.filter((c) => c[0] === "step").length, 3);
});

test("a stop before the first step writes nothing", async () => {
  const model = fakeModel("abc");
  let text = "";
  const report = await writeText(model, {}, { onText: (t) => (text += t), shouldStop: () => true, yieldToHost: async () => {} });
  assert.equal(text, "!");
  assert.equal(report.finish, "stopped");
  assert.equal(model.calls.filter((c) => c[0] === "step").length, 0);
});

test("a step that writes no text is not passed on, and an error from the model goes up", async () => {
  const model = fakeModel("");
  model.step = () => ({ text: "", done: true });
  let calls = 0;
  await writeText(model, {}, { onText: () => { calls += 1; }, yieldToHost: async () => {} });
  assert.equal(calls, 0);
  const broken = fakeModel("x");
  broken.step = () => { throw new Error("the model broke"); };
  await assert.rejects(writeText(broken, {}, { onText: () => {}, yieldToHost: async () => {} }), /the model broke/);
});

test("the default yield lets timers and messages run", async () => {
  const model = fakeModel("x".repeat(20));
  let ran = false;
  setTimeout(() => { ran = true; }, 0);
  let sawIt = false;
  await writeText(model, {}, { onText: () => { sawIt ||= ran; }, now: () => 0 });
  assert.equal(ran, true);
  assert.equal(sawIt, true, "a timer ran while the text was being written");
});

test("a model that is always slow is still asked for one token at a time, never for none", async () => {
  const model = fakeModel("x".repeat(30));
  const sizes = [];
  const original = model.step.bind(model);
  model.step = (n) => {
    sizes.push(n);
    if (n < 1) throw new Error(`asked for ${n} tokens`); // a real model refuses; do not loop
    return original(n);
  };
  let t = 0;
  await writeText(model, {}, { onText: () => {}, yieldToHost: async () => {}, now: () => (t += 500) });
  assert.equal(sizes.length, 30);
  assert.ok(sizes.every((n) => n === 1), `${sizes}`);
});
