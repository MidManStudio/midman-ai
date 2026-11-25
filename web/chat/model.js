// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/model.js"
// ============================================================================
// A trained model in the WebAssembly engine, behind the midman-api C ABI functions for
// models (midman_model_*, midman_write_*; see crates/midman-api/src/ffi.rs). No DOM and no
// dependencies besides the lab's Engine, so the same file runs in the page's worker and in
// Node, and the real WebAssembly build can be tested without a browser.
//
// The ABI rules it follows: input buffers are written into memory from midman_alloc and freed
// after the call; results are read from library-owned buffers and copied out at once.
import { EngineError } from "../lab/engine.js";

/** What a request asks for when it leaves a setting out (the same as the Rust `Request`). */
export const DEFAULTS = Object.freeze({
  prompt: "",
  suffix: null,
  max_new: 200,
  temperature: 0.8,
  top_k: 40,
  top_p: 0.95,
  repetition_penalty: 1.0,
  repetition_window: 64,
  seed: 1,
  special: false,
  keep_special: false,
});

const ENCODER = new TextEncoder();

/** Writes `bytes` into engine memory, calls `use(pointer, length)`, then frees the buffer. */
function withBytes(engine, bytes, use) {
  const ptr = bytes.length === 0 ? 0 : engine.x.midman_alloc(bytes.length);
  if (bytes.length > 0 && ptr === 0) throw new EngineError("out of memory", -1);
  try {
    // The view is made after the allocation: allocating may grow (and detach) memory.
    if (bytes.length > 0) new Uint8Array(engine.x.memory.buffer, ptr, bytes.length).set(bytes);
    return use(ptr, bytes.length);
  } finally {
    if (ptr !== 0) engine.x.midman_free(ptr, bytes.length);
  }
}

export class Model {
  /**
   * Loads a model from the bytes of its `weights.safetensors` and the text of its
   * `tokenizer.txt`. `preset` is the index of its shape in the engine's presets, or -1 (the
   * default) to work it out from the weights.
   */
  static load(engine, { weights, tokenizer, preset = -1 }) {
    if (!(weights instanceof Uint8Array)) {
      throw new EngineError("the weights must be a Uint8Array", -1);
    }
    const text = ENCODER.encode(tokenizer);
    const handle = withBytes(engine, weights, (wPtr, wLen) =>
      withBytes(engine, text, (tPtr, tLen) =>
        engine.x.midman_model_load(wPtr, wLen, tPtr, tLen, preset),
      ),
    );
    if (handle === 0) throw new EngineError(engine.readError() || "the model could not be loaded", -1);
    const model = new Model(engine, handle);
    engine.check(engine.x.midman_model_info(handle));
    model.info = JSON.parse(engine.readText());
    return model;
  }

  constructor(engine, handle) {
    this.engine = engine;
    this.handle = handle;
    /** What the model is: `preset`, `parameters`, `vocab_size`, `window`, `fim`. */
    this.info = null;
  }

  /**
   * Starts a text, replacing any being written. A request has the fields of `DEFAULTS`;
   * a `suffix` that is not null makes it a fill (fill-in-the-middle).
   */
  start(request) {
    const r = { ...DEFAULTS, ...request };
    const hasSuffix = r.suffix !== null && r.suffix !== undefined;
    const settings = [
      r.max_new,
      r.temperature,
      r.top_k,
      r.top_p,
      r.repetition_penalty,
      r.repetition_window,
      r.seed,
      r.special ? 1 : 0,
      r.keep_special ? 1 : 0,
      hasSuffix ? 1 : 0,
    ];
    const prompt = ENCODER.encode(r.prompt);
    const suffix = ENCODER.encode(hasSuffix ? r.suffix : "");
    this.engine.withF64(settings, (sPtr) => {
      withBytes(this.engine, prompt, (pPtr, pLen) =>
        withBytes(this.engine, suffix, (xPtr, xLen) => {
          this.engine.check(this.engine.x.midman_write_start(this.handle, sPtr, pPtr, pLen, xPtr, xLen));
        }),
      );
    });
  }

  /** Writes up to `maxTokens` more tokens: `{ text, done }`. */
  step(maxTokens) {
    const status = this.engine.check(this.engine.x.midman_write_step(this.handle, maxTokens));
    return { text: this.engine.readText(), done: status === 1 };
  }

  /** Ends the text where it is: `{ text }` is the last bit of text, if any. */
  stop() {
    this.engine.check(this.engine.x.midman_write_stop(this.handle));
    return { text: this.engine.readText() };
  }

  /** How the text stands: `finish` (null while it goes on), `prompt_tokens`, `dropped_tokens`, `new_tokens`. */
  report() {
    this.engine.check(this.engine.x.midman_write_report(this.handle));
    return JSON.parse(this.engine.readText());
  }

  /** Frees the model. It cannot be used after this. */
  destroy() {
    if (this.handle === 0) return;
    const handle = this.handle;
    this.handle = 0;
    this.engine.check(this.engine.x.midman_model_destroy(handle));
  }
}
