// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/worker.js"
// ============================================================================
// The page's worker: the model runs here, off the page's thread, so the page stays smooth
// while text is written. Wires host.js to the worker's messages. The engine is the lab's
// (the two WebAssembly builds sit in ../lab/ on the assembled site).
import { Engine } from "../lab/engine.js";
import { createHost } from "./host.js";

const host = createHost({
  post: (message) => self.postMessage(message),
  loadEngine: () =>
    Engine.loadBest({
      simd: new URL("../lab/midman_api.simd.wasm", import.meta.url).href,
      plain: new URL("../lab/midman_api.wasm", import.meta.url).href,
    }),
  // A message channel gives the worker's event loop a turn without the delay timers have.
  yieldToHost: () =>
    new Promise((resolve) => {
      const channel = new MessageChannel();
      channel.port1.onmessage = () => {
        channel.port1.close();
        resolve();
      };
      channel.port2.postMessage(0);
    }),
});

self.onmessage = (event) => {
  host.handle(event.data);
};
self.postMessage({ type: "ready" });
