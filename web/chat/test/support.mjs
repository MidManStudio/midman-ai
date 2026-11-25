// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/test/support.mjs"
// ============================================================================
// Shared by the chat tests: the engine, and the fixture files that the Rust example
// `chat_fixture` writes (a small random model and the text the native build writes for a few
// requests).
import { readFileSync } from "node:fs";
import { Engine, simdSupported } from "../../lab/engine.js";

export const wasmPath = process.env.MIDMAN_WASM ?? "dist/lab/midman_api.wasm";
export const fixtureDir = process.env.MIDMAN_CHAT_FIXTURE ?? "build/chat-fixture";

export async function loadEngine() {
  const engine = await Engine.load(readFileSync(wasmPath));
  engine.build = "plain"; // what the page's loader would have recorded
  return engine;
}

/** The SIMD build (MIDMAN_WASM_SIMD), or null where this runtime cannot run it. */
export async function loadSimdEngine() {
  if (!process.env.MIDMAN_WASM_SIMD || !simdSupported()) return null;
  return Engine.load(readFileSync(process.env.MIDMAN_WASM_SIMD));
}

export function loadFixture() {
  return {
    weights: new Uint8Array(readFileSync(`${fixtureDir}/weights.safetensors`)),
    tokenizer: readFileSync(`${fixtureDir}/tokenizer.txt`, "utf8"),
    expected: JSON.parse(readFileSync(`${fixtureDir}/expected.json`, "utf8")),
  };
}
