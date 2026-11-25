// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/session.js"
// ============================================================================
// Writes one text with a model a few tokens at a time, so that whatever runs this (the page's
// worker) stays able to hear "stop" between steps and shows text as it comes. No DOM; the
// model is anything with `start`, `step`, `stop` and `report` (see model.js), which is what
// lets the loop be tested without WebAssembly.

/** Waits for the host to run other work (messages, timers) before the next step. */
export function defaultYield() {
  return new Promise((resolve) => setTimeout(resolve, 0));
}

/**
 * Writes `request` with `model`.
 *
 * - `onText(text)` gets each piece of new text as it is written.
 * - `shouldStop()` is asked between steps; `true` ends the text where it is.
 * - The size of a step adapts: it doubles while a step takes under half of `targetStepMs`
 *   and halves when one takes over twice that, from 1 token up to `maxStep`, so a slow
 *   model still answers "stop" quickly and a fast one is not slowed by the yields.
 *
 * Resolves with the model's report of the finished text.
 */
export async function writeText(
  model,
  request,
  {
    onText,
    shouldStop = () => false,
    yieldToHost = defaultYield,
    targetStepMs = 40,
    maxStep = 256,
    now = () => performance.now(),
  },
) {
  model.start(request);
  let size = 1;
  for (;;) {
    if (shouldStop()) {
      const last = model.stop();
      if (last.text) onText(last.text);
      break;
    }
    const began = now();
    const step = model.step(size);
    const took = now() - began;
    if (step.text) onText(step.text);
    if (step.done) break;
    if (took < targetStepMs / 2) size = Math.min(size * 2, maxStep);
    else if (took > targetStepMs * 2) size = Math.max(1, Math.floor(size / 2));
    await yieldToHost();
  }
  return model.report();
}
