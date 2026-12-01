# midman-runtime

## Overview
Loads a trained MidMan model and writes text with it, in one place, so that the command line, the server and (later) the browser all do it the same way. The caller brings the bytes of `weights.safetensors` and the text of `tokenizer.txt`; the crate returns text. It reads no file and keeps no clock, so it has nothing that stops it building for `wasm32`.

Status: working on Linux, and built for WebAssembly through `midman-api` (the browser build writes the same text as the native build for every request tried; see "What is not verified"). 22 tests (21 integration tests with a small random model of the Smoke shape and a bytes-only vocabulary, and one doctest). **No trained MidMan model has been run through it on GitHub yet.**

Dependencies: `midman-foundation`, `midman-model-config`, `midman-checkpoint`, `midman-inference` and `midman-tokenizer`. The tests also use `midman-model` and `midman-nn` to make a random model.

## Modules

### `lib.rs`
**What it does:** Crate root: the modules `model`, `request` and `writer`, and what they export (`LoadedModel`, `Info`, `Request`, `Output`, `Finish`, `Writer`, `Step`), with a doctest that loads a random model and writes four tokens.

### `model.rs`
**What it does:** `LoadedModel::from_bytes(weights, tokenizer, preset)` reads the checkpoint, works out the preset from the shapes if none is named (`Weights::presets_matching`), builds the engine and checks that the tokenizer has the vocabulary the model has. `info()` says what the model is (preset, vocabulary, parameters, window, whether the tokenizer has the three fill-in-the-middle tokens). `prompt_tokens(request)` makes the tokens the model is given and says how many were cut. `start(request)` makes a `Writer` that writes a few tokens at a time (see `writer.rs`). `generate(request, on_text)` is `start` and a step for each token: each piece of new text goes to `on_text` as soon as it is whole, and the result says what was written and why it stopped. There is one path: whatever `generate` does, the steps of a `Writer` do too.

**Decisions:**
- **Bytes in, text out; no files and no clock.** Reading files and timing belong to the caller (the command line and the server do both), which is what lets the same crate run in a browser.
- **The window holds the prompt and the new text, so the prompt gives way.** Room is kept for the new text (the request's `max_new`, but never more than half the window) and a longer prompt loses its oldest tokens: the end of the text is what the model continues. The result says how many tokens were cut.
- **A fill (a request with a suffix) is prefix, suffix, middle:** `<|fim_prefix|>` prefix `<|fim_suffix|>` suffix `<|fim_middle|>`, the order the corpus builder writes (`midman-data`). Over the window, the prefix loses its oldest tokens and the suffix its newest; the suffix may use at most a quarter of the room, or more if the prefix is short. These shares are a choice, not a measurement.
- **In a fill the parts are plain text, whatever `special` says,** as in training, so a document cannot inject a control token. In a plain prompt `special` is off by default for the same reason.
- **`generate` is built on the writer, not beside it.** The first version of the step-by-step writer was a second copy of the logic, which two copies could disagree about; now `generate` calls `start` and `step(1)`, so a test that compares steps with `generate` is a test of the one path. (The callback of `generate` sees a final piece that includes the flushed tail of a half character, so its pieces can differ in size from before; the text and the counts do not.)
- **The model never writes a special token other than `<|endoftext|>`, which ends the text,** unless `keep_special` is set (the other tokens are banned in the sampler).
- **`no_end` bans `<|endoftext|>` in the sampler (drop 37), the way the other special tokens are banned.** The model then writes until `max_new`, a full window, or the callback stopping it. It is for measurements: `midman-trainer compile-rate --no-end` asks what a model writes when it cannot stop, because a small model that ends the text in the middle of a function says little about whether it can write one. It is off by default and no other program sets it. Banning is done on the logits before sampling, so the other tokens' probabilities are renormalised and the text differs from the same request without it from the first token on, not only where the end token would have come. A vocabulary without an end token has nothing to ban.
- **An empty prompt starts from `<|endoftext|>`,** as the generate example does.
- **The preset is worked out from the weights;** a shape that matches none (or several) is an error that says so. A wrong named preset gets a hint at the one the file looks like.
- **An empty piece is never passed on.** A token that ends in the middle of a character waits for the rest (`Utf8Stream`).

**Benchmarks:** None; the cost is the engine's (`docs/midman-inference.md`).

**Tests:** None in the file; see `tests/runtime.rs`.

**Tests (mutation):** 19 changes to `model.rs` and `request.rs`, one at a time, each followed by all the tests of the crate. 17 were caught in the first run. 2 survived (the names and sentences of the finish reasons were never compared) and now have a test. All 19 are caught. Three tests were written before the run, from reading the code for gaps: no empty piece reaching the callback, every way of stopping, and a tokenizer with only some of the fill tokens.

### `writer.rs`
**What it does:** `Writer` (made by `LoadedModel::start`) writes a text a few tokens at a time: `step(max_tokens)` returns the text those tokens made and whether the writing ended (`Step { text, finish }`); `stop()` ends it where it is and returns the text of a token that was waiting for the rest of a character; `finish()`, `prompt_tokens()`, `dropped_tokens()` and `new_tokens()` say how it stands. Once the writing has ended a step writes nothing and says why again, and a stop does nothing. The steps together write exactly what `generate` writes.

**Decisions:**
- **Stepping is for callers that need control between steps,** which a callback cannot give: the browser's worker must hear "stop" between steps, and a page must stay responsive. A callback runs inside the generation; a step returns to the caller.
- **A step that ends at its own limit can leave the window full.** The session checks the limit before the window, so a step of one token that writes the last token that fits says "limit reached" with nothing left to feed; the writer looks at the cache after each step and reports `ContextFull` then. The first version missed this and the next step failed with "1 tokens do not fit"; the test that compares steps of size 1 with `generate` on a prompt that fills the window found it.
- **A failed step changes nothing,** and a step of 0 tokens is an error rather than a loop that never advances.
- **The writer holds `&LoadedModel`,** so a step takes only a count and cannot be given a different model than the one that made the writer.

**Tests:** in `tests/runtime.rs`: steps of 1, 2, 7 and 1000 tokens write exactly what `generate` writes (text, why it stopped, the three counts) for a plain request, a hot sampled one, a fill and a prompt that fills the window; a step writes at most the tokens asked for and never more than the limit; a step of 0 is an error and a step after the end writes nothing, twice; stop ends the text where it is, twice and before the first step and after the end; a text that ends in half a character is flushed as the replacement character, the same whether the writing ends by itself or is stopped by hand (found by trying 90 seeds and step sizes, with a check that some of them did end that way).

**Tests (mutation):** 15 changes, one at a time, each followed by all the tests of the crate: 5 in `model.rs` that touch the code that moved when `generate` was rebuilt on the writer (the banned-token filter, `keep_special`, and three in `generate`'s own loop) and 10 in `writer.rs` (a step of zero allowed, a step that ignores the limit, the limit off by one, a full window not noticed, end of text reported as the limit, the half-character tail not flushed, the prompt fed on every step, stop giving the wrong reason, tokens counted wrongly, a step after the end trying to go on). 14 were caught in the first run. 1 survived: removing the flush of a half character at the end of a text, because no test had a text that ended in half a character. It now has one (it tries 90 seeds and step sizes, requires that some text did end that way, and checks that ending the text and stopping it by hand give the same text); the change is caught.

### `request.rs`
**What it does:** `Request` (the prompt, an optional suffix, `max_new`, the sampler's settings, the seed, `special`, `keep_special`, `no_end`; `Default` gives 200 tokens, temperature 0.8, top-k 40, top-p 0.95, seed 1), `Output` (the new text, the tokens given, the tokens cut, the tokens written, why it stopped) and `Finish` (`MaxTokens`, `EndOfText`, `ContextFull`, `Stopped`, with `as_str` for programs and `describe` for people).

**Decisions:** The same request on the same model writes the same text (the seed is part of it). `max_new` is at least 1; the sampler checks its own settings when the session is built, so a negative temperature is an error of `generate`, not of `validate`.

### `tests/runtime.rs`
**What it does:** 22 tests with a random model of the Smoke shape (vocabulary 264: 256 bytes and the 8 special tokens): what `info` says; a tokenizer with none, or only one, of the fill tokens (no fill, and a fill is refused with the token named); the same request writing the same text, the pieces adding up to the text, and another seed writing another text; the callback stopping the writing; a zero limit and bad sampler settings; an empty prompt; special-token text as text or as the token; a long prompt cut from the front with room kept (and the room capped at half the window); a fill in the documented order with its parts as plain text; a long fill cut from both sides (the quarter share, and a short prefix leaving its room to the suffix); special tokens never written unless kept; every way of stopping (the model ending the text, the limit, the window full: found by trying seeds); no empty piece reaching the callback; the names of the finish reasons; bad inputs with a reason (not a checkpoint, not a tokenizer, a tokenizer of another size, a wrong preset), and the five tests of the writer (`writer.rs`). And that `no_end` keeps the model from ending the text: a seed that ends it within the window is found, the same request with `no_end` goes on to the limit and writes the full number of tokens, 59 other seeds never end the text, the default is off and the callback can still stop it. Mutation testing of `no_end`: 3 changes (the end token not banned, the flag inverted, on by default), all caught.

## CI and Workflows
`ci.yml` runs the tests with the others. `cli.yml` runs the model of a Train run through the apps built on this crate (`docs/midman-cli.md`, `docs/midman-server.md`).

## What is not verified
- **No trained MidMan model has been run through the runtime on GitHub.** The tests use a random model, so what they show is that the plumbing is right (the order of the tokens, the cuts, the stops), not what a trained model writes. `cli.yml` is the check on a real model; it has not been run.
- **WebAssembly is checked in Node, not in a browser.** The crate builds for `wasm32-unknown-unknown` through `midman-api` (Rust 1.97, a plain and a SIMD build), and in Node the browser build writes exactly the text and counts the native build writes for five requests (a plain one, a greedy one, a fill, a 300-character prompt that is cut with a hot sampler, and one with special-token text), at three step sizes. No real browser has run it, and no trained model: the fixture is a random one.
- **Speed** is the engine's: one thread, plain loops (`docs/midman-inference.md`). Nothing here adds to it, and nothing measures it.
- **A model trained with `fim_rate` 0 does not write useful fills.** The crate cannot know how the model was trained (the run's settings are not in the weights file, Q31), so `info().fim` only says that the tokenizer has the tokens.

## Fixes and Problems

### Open
- The step size the page uses is adaptive (it aims at about 40 ms a step); the runtime has no opinion on it.
- A custom shape (not a preset) cannot be loaded. Writing the configuration into the weights file (Q31) would fix that.
- The shares of the window for a long fill are my choice; a model that is used for fills may want others.
