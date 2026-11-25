// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/host.js"
// ============================================================================
// What lives in the page's worker: the engine, the model and the text being written, behind
// a small message protocol. It is kept apart from worker.js (which only wires it to the
// worker's messages) so that it can be run, with the real WebAssembly build, in Node.
//
// Messages from the page ({ type, ... }):
//   load    { weights: ArrayBuffer, tokenizer: string, preset?: number }
//   write   { id, request }       (a request as in model.js)
//   stop                          (ends the text being written, between two steps)
//   unload
// Messages to the page:
//   loaded  { info, build, memory }      the model is ready
//   text    { id, text }                 a piece of the new text
//   done    { id, report }               the text ended (the report says why)
//   unloaded
//   error   { where, id?, message }      `where` is the type of the message that failed
import { Model } from "./model.js";
import { defaultYield, writeText } from "./session.js";

export function createHost({ post, loadEngine, yieldToHost = defaultYield, now }) {
  let engine = null;
  let model = null;
  let writing = false;
  let stopRequested = false;

  async function load(message) {
    if (writing) throw new Error("a text is being written: stop it first");
    // The old model goes first, so two models are never in memory at once.
    if (model) {
      model.destroy();
      model = null;
    }
    engine ??= await loadEngine();
    model = Model.load(engine, {
      weights: new Uint8Array(message.weights),
      tokenizer: message.tokenizer,
      preset: message.preset ?? -1,
    });
    post({ type: "loaded", info: model.info, build: engine.build, memory: engine.memoryBytes });
  }

  async function write(message) {
    if (!model) throw new Error("no model is loaded");
    if (writing) throw new Error("a text is already being written");
    writing = true;
    stopRequested = false;
    try {
      const report = await writeText(model, message.request, {
        onText: (text) => post({ type: "text", id: message.id, text }),
        shouldStop: () => stopRequested,
        yieldToHost,
        ...(now ? { now } : {}),
      });
      post({ type: "done", id: message.id, report });
    } finally {
      writing = false;
    }
  }

  /** Handles one message from the page. Never throws: a failure is an `error` message. */
  async function handle(message) {
    try {
      switch (message?.type) {
        case "load":
          await load(message);
          break;
        case "write":
          await write(message);
          break;
        case "stop":
          stopRequested = true;
          break;
        case "unload":
          if (writing) throw new Error("a text is being written: stop it first");
          if (model) model.destroy();
          model = null;
          post({ type: "unloaded" });
          break;
        default:
          throw new Error(`unknown message type ${JSON.stringify(message?.type)}`);
      }
    } catch (e) {
      post({ type: "error", where: message?.type ?? "unknown", id: message?.id, message: e?.message ?? String(e) });
    }
  }

  return { handle };
}
