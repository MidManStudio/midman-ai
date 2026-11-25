// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-web.md, section "chat/chat.js"
// ============================================================================
// The chat page: pick the files of a trained model, write text with it. The model runs in a
// worker (worker.js); this file is the page's side of the messages in host.js. Everything
// happens on this device: the files are read here and handed to the worker, and nothing is
// sent anywhere. Text is built with textContent only, so what a model writes is never read as
// HTML.
import { pickModelFiles } from "./files.js";

const SEED_LIMIT = 2 ** 53;
const REASONS = {
  max_tokens: "reached the limit",
  end_of_text: "the model ended the text",
  context_full: "the window is full",
  stopped: "stopped",
};

function defaultWorker() {
  return new Worker(new URL("./worker.js", import.meta.url), { type: "module" });
}

/** The size of a model in words a person reads: 1,315,968 parameters is 1.3M. */
export function formatParameters(n) {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)}B`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(0)}K`;
  return String(n);
}

export function init(doc, { createWorker = defaultWorker, now = () => performance.now() } = {}) {
  const $ = (id) => doc.getElementById(id);
  const el = {
    files: $("files"),
    loadStatus: $("load-status"),
    modelInfo: $("model-info"),
    controls: $("controls"),
    prompt: $("prompt"),
    suffix: $("suffix"),
    maxNew: $("max_new"),
    temperature: $("temperature"),
    topK: $("top_k"),
    topP: $("top_p"),
    seed: $("seed"),
    write: $("write"),
    stop: $("stop"),
    out: $("out"),
    stats: $("stats"),
    error: $("error"),
  };
  let worker = null;
  let info = null;
  let state = "idle"; // idle | loading | ready | writing
  let writeId = 0;
  let startedAt = 0;
  let fresh = null;

  function setState(next) {
    state = next;
    el.controls.hidden = info === null;
    el.write.disabled = state !== "ready";
    el.stop.disabled = state !== "writing";
    el.files.disabled = state === "loading" || state === "writing";
  }

  function showError(message) {
    el.error.hidden = false;
    el.error.textContent = message;
  }

  function clearError() {
    el.error.hidden = true;
    el.error.textContent = "";
  }

  function onMessage(m) {
    switch (m.type) {
      case "ready":
        break;
      case "loaded": {
        info = m.info;
        el.modelInfo.textContent =
          `${info.preset} · ${formatParameters(info.parameters)} parameters · ` +
          `window ${info.window} tokens · ${m.build ?? "plain"} build` +
          (info.fim ? " · fill-in-the-middle tokens" : "");
        el.suffix.disabled = !info.fim;
        el.suffix.placeholder = info.fim
          ? "Optional: text after the gap. The model fills the gap between the prompt and this."
          : "This model's tokenizer has no fill-in-the-middle tokens.";
        el.loadStatus.textContent = `Loaded ${el.loadStatus.dataset.names ?? "the model"}.`;
        clearError();
        setState("ready");
        break;
      }
      case "text":
        if (m.id === writeId && fresh) fresh.textContent += m.text;
        break;
      case "done": {
        if (m.id !== writeId) break;
        const seconds = (now() - startedAt) / 1000;
        const rate = seconds > 0 ? m.report.new_tokens / seconds : 0;
        let line =
          `${m.report.new_tokens} new tokens in ${seconds.toFixed(1)} s ` +
          `(${rate.toFixed(0)} tokens/s) · ${REASONS[m.report.finish] ?? m.report.finish}`;
        if (m.report.dropped_tokens > 0) {
          line += ` · ${m.report.dropped_tokens} tokens of the prompt were cut to fit the window`;
        }
        el.stats.textContent = line;
        setState("ready");
        break;
      }
      case "unloaded":
        break;
      case "error":
        showError(m.message);
        if (m.where === "load") {
          // The worker drops the old model before it loads a new one.
          info = null;
          el.loadStatus.textContent = "No model loaded.";
          setState("idle");
        } else {
          setState(info ? "ready" : "idle");
        }
        break;
      default:
        break;
    }
  }

  function ensureWorker() {
    if (worker) return worker;
    try {
      worker = createWorker();
    } catch (e) {
      showError(`This browser could not start the page's worker: ${e.message}`);
      return null;
    }
    worker.onmessage = (event) => onMessage(event.data);
    worker.onerror = (event) => {
      showError(`The page's worker failed: ${event.message || "unknown error"}`);
      info = null;
      worker = null;
      setState("idle");
    };
    return worker;
  }

  async function onFiles() {
    const files = [...(el.files.files ?? [])];
    if (files.length === 0) return;
    clearError();
    setState("loading");
    el.loadStatus.textContent = "Reading the files…";
    try {
      const picked = await pickModelFiles(files);
      const target = ensureWorker();
      if (!target) {
        setState("idle");
        return;
      }
      el.loadStatus.dataset.names = `${picked.weightsName} and ${picked.tokenizerName}`;
      el.loadStatus.textContent = "Loading the model…";
      info = null;
      target.postMessage({ type: "load", weights: picked.weights.buffer, tokenizer: picked.tokenizer, preset: -1 }, [
        picked.weights.buffer,
      ]);
    } catch (e) {
      showError(e.message);
      el.loadStatus.textContent = "No model loaded.";
      info = null;
      setState("idle");
    }
  }

  /** The request the form describes, or a string saying what is wrong with it. */
  function readRequest() {
    // Number("") is 0, so an emptied field is turned into NaN first: it is a mistake, not a 0.
    const value = (input) => (input.value.trim() === "" ? Number.NaN : Number(input.value));
    const whole = (input, name, min) => {
      const n = value(input);
      return Number.isInteger(n) && n >= min ? n : `${name} must be a whole number, ${min} or more`;
    };
    const maxNew = whole(el.maxNew, "Max new tokens", 1);
    const topK = whole(el.topK, "Top-k", 0);
    const seed = whole(el.seed, "Seed", 0);
    const temperature = value(el.temperature);
    const topP = value(el.topP);
    for (const problem of [maxNew, topK, seed]) if (typeof problem === "string") return problem;
    if (!(Number.isFinite(temperature) && temperature >= 0)) return "Temperature must be a number, 0 or more";
    if (!(Number.isFinite(topP) && topP > 0 && topP <= 1)) return "Top-p must be a number above 0 and at most 1";
    if (seed > SEED_LIMIT) return "Seed must be at most 2^53";
    const request = {
      prompt: el.prompt.value,
      max_new: maxNew,
      temperature,
      top_k: topK,
      top_p: topP,
      seed,
    };
    if (!el.suffix.disabled && el.suffix.value !== "") request.suffix = el.suffix.value;
    return request;
  }

  function onWrite() {
    if (state !== "ready") return;
    const request = readRequest();
    if (typeof request === "string") {
      showError(request);
      return;
    }
    clearError();
    el.stats.textContent = "";
    const head = doc.createElement("span");
    head.textContent = request.prompt;
    fresh = doc.createElement("span");
    fresh.className = "new";
    const tail = doc.createElement("span");
    tail.textContent = request.suffix ?? "";
    el.out.replaceChildren(head, fresh, tail);
    writeId += 1;
    startedAt = now();
    setState("writing");
    worker.postMessage({ type: "write", id: writeId, request });
  }

  el.files.addEventListener("change", onFiles);
  el.write.addEventListener("click", onWrite);
  el.stop.addEventListener("click", () => {
    if (state === "writing") worker.postMessage({ type: "stop" });
  });
  setState("idle");
  el.loadStatus.textContent = "No model loaded.";
  return { state: () => state, info: () => info };
}
