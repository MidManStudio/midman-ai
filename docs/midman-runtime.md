# midman-runtime

## Overview
Loads a trained MidMan model and writes text with it, in one place, so that the command line, the server and (later) the browser all do it the same way. The caller brings the bytes of `weights.safetensors` and the text of `tokenizer.txt`; the crate returns text. It reads no file and keeps no clock, so it has nothing that stops it building for `wasm32`.

Status: working on Linux. 17 tests (16 integration tests with a small random model of the Smoke shape and a bytes-only vocabulary, and one doctest). **No trained MidMan model has been run through it on GitHub yet** (see "What is not verified").

Dependencies: `midman-foundation`, `midman-model-config`, `midman-checkpoint`, `midman-inference` and `midman-tokenizer`. The tests also use `midman-model` and `midman-nn` to make a random model.

## Modules

### `lib.rs`
**What it does:** Crate root: the modules `model` and `request`, and what they export (`LoadedModel`, `Info`, `Request`, `Output`, `Finish`), with a doctest that loads a random model and writes four tokens.

### `model.rs`
**What it does:** `LoadedModel::from_bytes(weights, tokenizer, preset)` reads the checkpoint, works out the preset from the shapes if none is named (`Weights::presets_matching`), builds the engine and checks that the tokenizer has the vocabulary the model has. `info()` says what the model is (preset, vocabulary, parameters, window, whether the tokenizer has the three fill-in-the-middle tokens). `prompt_tokens(request)` makes the tokens the model is given and says how many were cut. `generate(request, on_text)` writes: the prompt goes in once, each piece of new text goes to `on_text` as soon as it is whole, and the result says what was written and why it stopped.

**Decisions:**
- **Bytes in, text out; no files and no clock.** Reading files and timing belong to the caller (the command line and the server do both), which is what lets the same crate run in a browser.
- **The window holds the prompt and the new text, so the prompt gives way.** Room is kept for the new text (the request's `max_new`, but never more than half the window) and a longer prompt loses its oldest tokens: the end of the text is what the model continues. The result says how many tokens were cut.
- **A fill (a request with a suffix) is prefix, suffix, middle:** `<|fim_prefix|>` prefix `<|fim_suffix|>` suffix `<|fim_middle|>`, the order the corpus builder writes (`midman-data`). Over the window, the prefix loses its oldest tokens and the suffix its newest; the suffix may use at most a quarter of the room, or more if the prefix is short. These shares are a choice, not a measurement.
- **In a fill the parts are plain text, whatever `special` says,** as in training, so a document cannot inject a control token. In a plain prompt `special` is off by default for the same reason.
- **The model never writes a special token other than `<|endoftext|>`, which ends the text,** unless `keep_special` is set (the other tokens are banned in the sampler).
- **An empty prompt starts from `<|endoftext|>`,** as the generate example does.
- **The preset is worked out from the weights;** a shape that matches none (or several) is an error that says so. A wrong named preset gets a hint at the one the file looks like.
- **An empty piece is never passed on.** A token that ends in the middle of a character waits for the rest (`Utf8Stream`).

**Benchmarks:** None; the cost is the engine's (`docs/midman-inference.md`).

**Tests:** None in the file; see `tests/runtime.rs`.

**Tests (mutation):** 19 changes to `model.rs` and `request.rs`, one at a time, each followed by all the tests of the crate. 17 were caught in the first run. 2 survived (the names and sentences of the finish reasons were never compared) and now have a test. All 19 are caught. Three tests were written before the run, from reading the code for gaps: no empty piece reaching the callback, every way of stopping, and a tokenizer with only some of the fill tokens.

### `request.rs`
**What it does:** `Request` (the prompt, an optional suffix, `max_new`, the sampler's settings, the seed, `special`, `keep_special`; `Default` gives 200 tokens, temperature 0.8, top-k 40, top-p 0.95, seed 1), `Output` (the new text, the tokens given, the tokens cut, the tokens written, why it stopped) and `Finish` (`MaxTokens`, `EndOfText`, `ContextFull`, `Stopped`, with `as_str` for programs and `describe` for people).

**Decisions:** The same request on the same model writes the same text (the seed is part of it). `max_new` is at least 1; the sampler checks its own settings when the session is built, so a negative temperature is an error of `generate`, not of `validate`.

### `tests/runtime.rs`
**What it does:** 16 tests with a random model of the Smoke shape (vocabulary 264: 256 bytes and the 8 special tokens): what `info` says; a tokenizer with none, or only one, of the fill tokens (no fill, and a fill is refused with the token named); the same request writing the same text, the pieces adding up to the text, and another seed writing another text; the callback stopping the writing; a zero limit and bad sampler settings; an empty prompt; special-token text as text or as the token; a long prompt cut from the front with room kept (and the room capped at half the window); a fill in the documented order with its parts as plain text; a long fill cut from both sides (the quarter share, and a short prefix leaving its room to the suffix); special tokens never written unless kept; every way of stopping (the model ending the text, the limit, the window full: found by trying seeds); no empty piece reaching the callback; the names of the finish reasons; and bad inputs with a reason (not a checkpoint, not a tokenizer, a tokenizer of another size, a wrong preset).

## CI and Workflows
`ci.yml` runs the tests with the others. `cli.yml` runs the model of a Train run through the apps built on this crate (`docs/midman-cli.md`, `docs/midman-server.md`).

## What is not verified
- **No trained MidMan model has been run through the runtime on GitHub.** The tests use a random model, so what they show is that the plumbing is right (the order of the tokens, the cuts, the stops), not what a trained model writes. `cli.yml` is the check on a real model; it has not been run.
- **It has not been built for `wasm32`.** It has nothing that should stop it (no file, no clock, no thread), but the target is not installed here and no one has tried.
- **Speed** is the engine's: one thread, plain loops (`docs/midman-inference.md`). Nothing here adds to it, and nothing measures it.
- **A model trained with `fim_rate` 0 does not write useful fills.** The crate cannot know how the model was trained (the run's settings are not in the weights file, Q31), so `info().fim` only says that the tokenizer has the tokens.

## Fixes and Problems

### Open
- A custom shape (not a preset) cannot be loaded. Writing the configuration into the weights file (Q31) would fix that.
- The shares of the window for a long fill are my choice; a model that is used for fills may want others.
