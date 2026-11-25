# midman-api

## Overview
The interface for applications that embed MidMan. `Lab` trains a model on a fixed task from the outside and exposes the loss, the gradient norms, the attention maps and the embedding table. `config_report` and `rope_table` answer questions that need no model. `Runner` holds a trained model (a `midman-runtime::LoadedModel`) and the text being written with it, a few tokens at a time, which is how the browser's chat page runs a model. A C ABI (`src/ffi.rs`) wraps all of it with opaque handles, and that ABI is exactly what the browser build exports, so the web pages run the real Rust code.

The crate builds as `rlib` and `cdylib`. It is the one crate that opts out of the workspace's `unsafe_code = "deny"`, at its crate root with a comment saying why, as mid-engine's FFI crates do. Every `unsafe` block has a `// SAFETY:` comment and every `unsafe fn` documents its contract. It has no external dependencies. There are two kinds of `unsafe`: the raw pointers of the C ABI, and one lifetime erasure in `runner.rs` (see there).

Dependencies: `midman-foundation`, `midman-model-config`, `midman-tensor`, `midman-nn`, `midman-model`, `midman-optim` and `midman-runtime`. The tests also use `midman-checkpoint` and `midman-tokenizer` (a small random model and its vocabulary).

Test status: 24 unit tests, 16 tests of the C ABI, 4 tests of the runner, 12 tests of the model functions of the C ABI, 1 doctest. Checked with `fmt`, `clippy -D warnings` and `rustdoc -D warnings` on Rust 1.75 and 1.91. The same ABI was also tested as a real WebAssembly binary in Node (17 tests in `web/lab/test/engine.test.mjs`), including agreement with the native build.

## Modules

### `lib.rs`
**What it does:** Crate root. Declares the modules, re-exports the public items, and carries the unsafe opt-out and its explanation. The crate docs include a runnable example.

**Tests:** The doctest.

### `json.rs`
**What it does:** `JsonWriter`, a small std-only JSON writer that tracks commas and colons for the caller. Numbers JSON cannot hold (NaN, infinities) are written as `null`, so the output always parses.

**Decisions:**
- Nothing in this crate reads JSON, so there is no parser and no dependency.

**Tests:** Unit tests for nesting, escaping, non-finite numbers, missing numbers and a top-level scalar. The browser tests parse every result with `JSON.parse`.

### `lab.rs`
**What it does:** `Lab`, a model, an optimizer, a warmup-and-cosine schedule and a fixed task, stepped from outside. The task is memorization: `batch` random sequences of `seq + 1` tokens drawn from the seed, inputs the first `seq` and targets the last `seq`, the same task the training smoke test uses. `step` returns one record (loss, global gradient norm before clipping, learning rate) per completed step. `eval` gives the loss, the accuracy and the top prediction at every position. `attention` gives every layer's and head's probabilities for one sequence, `embedding` the token table, and `param_stats` each parameter's shape, root mean square and last gradient norm.

**Decisions:**
- A lab refuses models over 8 million parameters and tasks over 4096 tokens. It holds the weights, two Adam moments and the gradients (about four copies), and it runs in a browser tab on a phone.
- Training that produces a non-finite loss or gradient stops, reports the steps that did complete, and says why, instead of returning an error that would throw those steps away.
- One seed fixes the weights and the task, so a run is reproducible bit for bit.

**Tests:** Unit tests that the task has the documented shape, that training learns it (loss falls below a tenth, accuracy above 95%), that records follow the schedule, that stepping in pieces equals stepping at once, bit-for-bit reproducibility, parameter statistics before and after a step, the attention layout and causality, the embedding shape, a run that blows up, and bad configurations including the size limit.

### `report.rs`
**What it does:** `config_report` validates a `ModelConfig` and counts its parameters by category without building anything, and `rope_table` returns the rotary cosines and sines.

**Tests:** Unit tests for a preset's exact count, an invalid configuration, and the rope table's first row and size.

### `runner.rs`
**What it does:** `Runner` holds a `LoadedModel` and, at most, one `Writer` (the text being written): `start(request)` replaces the text, `step(n)` writes up to `n` tokens, `stop()` ends it, `report()` says how it stands (`WriteReport`: why it ended or `None`, the tokens given, cut and written), `info()` says what the model is.

**Decisions:**
- **One `unsafe` block, for a self-referential struct.** A `Writer` borrows the model it was made from, and the C ABI has to keep both behind one handle. The writer's lifetime is erased with a `transmute`, with a `// SAFETY:` comment that gives the argument: the model sits in a `Box` that is never moved out of, replaced or handed out; the writer field is declared before the model field, so it is dropped first; and `start` clears the old writer before it makes a new one. A test starts and drops runners in every order 40 times over; Miri was not run (it is not available here), so that argument has been read and exercised, not machine-checked.
- **A start that is refused leaves no text being written,** not the old one: the old writer is gone before the new request is checked.

**Tests:** `tests/runner.rs`.

**Tests (mutation):** 14 changes, one at a time, each followed by all the tests of the crate: 2 in `runner.rs` (a report that swaps two numbers, the message of a step with no text) and 12 in `ffi.rs` (finished and more-to-come swapped, the suffix always used, seeds over 2^53 accepted, preset -1 meaning Tiny, `special` and `keep_special` inverted, destroy keeping the slot, handles starting at 0, stop returning the wrong status, `fim` always false, an unfinished text reporting a finish string, the weights limit changed). 13 were caught in the first run. 1 survived: `special` inverted, because no test set the flag; it has one now (the same prompt is 13 tokens as text and 3 with the flag). One change, swapping the "finished" and "more to come" statuses, is caught by a hang rather than a failed assertion: the test that writes until the text is finished never sees it finish, and the harness stops it after 240 seconds.

### `tests/runner.rs`
**What it does:** 4 tests of the runner with the random model of `tests/common/mod.rs`: a runner writes what the model writes (in steps of 4) and its report and info agree; nothing can be done before a text is started (each call says "start a text first"); starting again replaces the text, and a refused start leaves none; a stopped text is over, and starting, stepping, stopping and dropping a runner in many orders, 40 times over, is safe (the writer points into the model, so the order of the drops is what could go wrong).

### `ffi.rs`
**What it does:** The C ABI. Everything is `extern "C"` with fixed-width arguments. The rules it follows:
- **Handles, not pointers:** a `Lab` lives in a table inside the library and the caller holds a small integer, so a stale or invented handle is an error status, not undefined behaviour.
- **The caller owns its buffers, the library owns its results:** inputs are written into memory from `midman_alloc` and freed with `midman_free`; results are left in library-owned buffers (`midman_text_*`, `midman_floats_*`, `midman_error_*`) that stay valid until the next call.
- **Status codes, never unwinding:** `0` is success, `1` means a step run stopped early, negative is failure with the message in the error buffer. A panic is caught and reported as `-99`; a build with `panic = "abort"`, as WebAssembly has, traps instead.
- **One thread:** state is thread-local, so a handle is only valid on the thread that created it.

**Decisions:**
- Arrays of numbers cross as `f64`, in a fixed field order that `midman_describe` lists. A seed is two `u32` halves, which avoids 64-bit integers at the JavaScript boundary.
- Results are split into text (JSON) and numbers (`f32`, 4-byte aligned) so a caller can view the numbers without copying.
- The ABI is written by hand with no `wasm-bindgen`, so the crate has no dependencies and no tool whose version must match.

**The functions for trained models** (added without changing the ABI version, since adding a function does not): `midman_model_load` (the bytes of `weights.safetensors` and the text of `tokenizer.txt`, and a preset index or -1 to work it out; returns a handle or 0 with the reason in the error buffer), `midman_model_info`, `midman_write_start` (ten `f64` settings in the order `midman_describe` lists as `request_fields`, a prompt and an optional suffix), `midman_write_step` (0 more to come, 1 `STATUS_FINISHED`), `midman_write_stop`, `midman_write_report` and `midman_model_destroy`. Model handles are a table of their own, separate from lab handles. Limits: weights up to 512 MiB, any text up to 1 MiB, a seed up to 2^53 (an `f64` holds whole numbers exactly up to there); `midman_describe` reports them.

**Decisions (models):**
- **No JSON goes in.** The existing ABI has a JSON writer but no parser, and the crate has no dependencies; the settings cross as numbers and the texts as bytes, like everything else in the ABI.
- **Stepping, not a callback.** A host callback would need an import that a native C caller does not have, and the browser could not stop a text in the middle (a worker busy inside a call cannot hear a message). A step returns to the caller, which can stop between two steps.
- **The result of a step is the raw text,** not JSON, so reading it costs one copy; the report is JSON because it is small and read once.

**Tests:** Unit tests that a panic becomes a status and a message and the library keeps working, the error-code mapping, and the number conversions. `tests/c_abi.rs` covers the lab functions and `tests/model_abi.rs` the model functions.

### `tests/model_abi.rs`
**What it does:** 12 tests of the model functions through the C ABI, written the way a C caller uses it (raw pointers, results read back through the buffers): `describe` lists the request fields and the limits and the ABI version is still 1; a model loads, describes itself, writes exactly what `midman-runtime` writes, reports and is destroyed; the report says `null` while the text goes on; a fill goes through `has_suffix` (and the suffix is ignored without the flag); stop ends the text, a step after the end writes nothing and a new start works; invented handles (0, 7, `u32::MAX`) are errors for every call, and a lab handle is not a model handle; a bad load returns 0 and says why (not a checkpoint, empty weights, a preset index that does not exist, the wrong preset, a tokenizer of another size, not UTF-8, null pointers, sizes over the limit); bad settings are refused naming the field (zero or fractional limits, negative or not-finite numbers, seeds that are negative, fractional or over 2^53, a prompt that is not UTF-8, null pointers); stepping needs a started text and a positive count; slots are reused and models do not share state; every call replaces the previous text result; the `special` flag makes special-token text the token.

### `tests/common/mod.rs`
**What it does:** A small random model of the Smoke shape (`model_bytes`), its vocabulary of the 256 bytes and the 8 special tokens (`tokenizer_text`), shared by the tests that need a trained model's files and by the `chat_fixture` example.

### `examples/chat_fixture.rs`
**What it does:** Writes the files the chat page's tests need into a directory: `weights.safetensors` (the random model), `tokenizer.txt` and `expected.json`, which holds the text, the stop reason and the token counts that the native build writes for five requests. The page's tests then check that the WebAssembly build writes the same (`web/chat/test/model.test.mjs`). Run with `cargo run -p midman-api --example chat_fixture -- <directory>`; `deploy-site.yml` does.

### `tests/c_abi.rs`
**What it does:** Tests of the C ABI written the way a C caller uses it: through the exported functions, with raw pointers, reading results back through the exported buffers. They cover allocation and alignment, the description, preset round trips, an invalid config being an answer rather than a failure, malformed arguments, the full lab lifecycle, independent labs and slot reuse, invented handles, bad creation, early stopping, results being replaced by every call, determinism through the ABI, and the rope table.

### `midman_api.h`
**What it does:** The C header for the ABI in `ffi.rs`, in `crates/midman-api/ffi-smoke-test/`. It declares every exported function, the status codes (`MIDMAN_FINISHED` is the same number as `MIDMAN_STOPPED`, for the model functions), the array lengths and three enums that name the positions in the config, hyperparameter and request arrays, and it states the rules of the boundary (handles, who owns which buffer, how long results stay valid, one thread).

**Decisions:**
- Hand-written, as the rest of the ABI is. There is no header generator in the build, no `cbindgen`, and so no tool whose version has to match. The cost is that a signature changed in `ffi.rs` must be changed here in the same commit. `test.c` and `cxx_check.cpp` call every function through this header, so a prototype that no longer matches the library fails a test.
- The enums `midman_config_field` and `midman_hyper_field` give the array positions names, and `test.c` compares the library's `midman_describe` field lists with them, so the header and the library cannot disagree on the order without a failing check. Static assertions tie each enum's size to the array length.
- Static assertions (`_Static_assert` in C, `static_assert` in C++) require a 32-bit `float` and a 64-bit `double`, because the arrays and results are passed that way.
- The result rule is written conservatively: read what you need, and copy it, before the next call into the library that is not one of the accessors. `ffi.rs` says the same in its own words. The header does not promise that the accessors leave results alone, only that this library currently does.
- A result pointer may be non-NULL when its length is 0 (an empty `Vec` has a dangling pointer). The header says not to dereference it.
- Status codes and constants are `#define`s so the header works in C and C++ and in `static_assert` expressions.
- The header has an `extern "C"` guard and uses only `<stddef.h>` and `<stdint.h>`.

**Tests:** `test.c` (C11) and `cxx_check.cpp` (C++17) include it and are compiled with `-Wall -Wextra -Wpedantic -Werror`.

### `test.c`
**What it does:** A C11 program that calls the whole ABI through `midman_api.h` and links against the compiled library, as a shared library or as a static one. It has 102 checks, one `ok:` or `FAIL:` line each, and ends with `=== N check(s) failed ===`. It covers what `tests/c_abi.rs` covers, written the way a C caller writes it (and, for the model functions, what a C caller can check without a model file: the new constants and field order, the limits in `midman_describe`, a model that cannot be loaded, and invented handles for every model call), and three things only a C caller can get wrong: arrays built in `midman_alloc` memory and freed after the call, a misaligned pointer, and results that have to be copied out before the next call.

**Decisions:**
- It is a separate program and not a Rust test, so it is compiled by a C compiler, links through the real C ABI, and can be run under AddressSanitizer, UndefinedBehaviorSanitizer and valgrind. A Rust test that calls the same `extern "C"` functions from the same binary proves less.
- Every lab a test creates is destroyed before the test returns, so the slot numbers asserted (the first lab is 1, a freed slot is reused) hold, and a leak checker sees a clean exit. Valgrind reports no blocks in use at exit.
- Results are copied out of the library's buffers into the program's own after each call. A failed check copies once more and prints the last text and error, so a log explains its own failure.
- A result too big for the program's buffers is a reported failure and not a silent cut.
- Standard output is set to line buffering. With a block buffer, a crash lost every line printed so far (found by crashing the library on purpose and looking at the log: 0 `ok:` lines survived), and the log would have said nothing about how far the program got. With line buffering the same crash leaves 25.
- The closing line is how the summary tells a finished run from a crash. A run with no closing line is reported as one failed check, "program ran to completion".

**Tests:** The program is the test. It was checked by injecting eight faults into `ffi.rs` one at a time (a step that stopped early reported as success, the alignment check removed, a freed slot never reused, the ABI version changed, two config fields swapped, results not cleared between calls, a destroyed handle left live, the null check removed) and each one made at least one check fail or the program abort. Six give a `FAIL:` line, and the two that remove a safety check crash the library with a failed precondition, which the summary reports as a failed run. It passes with the shared and static libraries, in debug and release builds, under AddressSanitizer and UndefinedBehaviorSanitizer, and under valgrind.

### `cxx_check.cpp`
**What it does:** A C++17 program that includes `midman_api.h` and calls the library: the version, `midman_describe`, a preset, a config report, and a lab from creation to destruction, and that the model functions link and refuse a handle that is not one. 13 checks, with the same output convention as `test.c`.

**Decisions:**
- It exists only to prove the header parses as C++ with its `extern "C"` guard and that the symbols link without mangling. The behaviour is checked once, in `test.c`.
- It is compiled with `g++ -std=c++17 -Wall -Wextra -Wpedantic -Werror`.

**Tests:** The program is the test.

## CI and Workflows
`ci.yml` covers this crate with the rest. `midman-api-ffi.yml` tests the C ABI from C and C++: the Rust tests, `test.c` against the shared and the static library, `cxx_check.cpp`, `test.c` under AddressSanitizer and UndefinedBehaviorSanitizer, and `test.c` under valgrind, on Ubuntu by default and on macOS and Linux ARM with `platforms: all`, with `profile: debug` or `release`. `deploy-site.yml` builds it for WebAssembly (a SIMD and a plain build), runs the Node and headless-DOM tests against the result (the chat page's tests compare the browser build with the text the native build writes for a small model, made by `examples/chat_fixture.rs`), and publishes it. The script behind the FFI workflow's summary is `scripts/ffi_summary.py`. See `docs/ci-and-workflows.md` and `docs/midman-web.md`.

## Fixes and Problems

### `lab.rs`
- **Clippy `chunks_exact_to_as_chunks` on a constant chunk size in the attention-map test.** The size is now a local variable, which the lint does not flag. See `docs/workspace-cargo.md`, section "Toolchain".
- **`Option::is_none_or` needs Rust 1.82.** The first version used it for the token limit and would not have built on 1.75. It is a `matches!` now.

### `test.c`
- **A crash lost all of the program's output.** Standard output to a file is block-buffered, so when a mutated library aborted the program, none of the `ok:` lines printed before the abort reached the log. Both programs now set line buffering at the start of `main`.
- **A failed check printed stale text.** The library call sits inside the check, and the results were copied out only after it, so the `text:` and `error:` lines under a failure showed the previous call's results. A failed check now copies the buffers before it prints them.

### `tests/c_abi.rs`
- **Clippy `chunks_exact_to_as_chunks` on a constant chunk size in the lab test.** The size is now a local variable, which the lint does not flag. See `docs/workspace-cargo.md`, section "Toolchain".
- **Clippy `manual_is_multiple_of` on `len % 3 == 0`.** Only newer clippy flags it. It is written `(len / 3) * 3 == len`, as elsewhere in the workspace.
- **A clumsy placeholder assertion** was replaced with a plain check that an odd head size gives a negative status and a message.
