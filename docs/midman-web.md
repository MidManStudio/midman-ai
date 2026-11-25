# midman-web

## Overview
The website: a landing page, the lab, the chat page, the docs book, and live test and benchmark pages. It is static HTML and JavaScript plus an mdBook, with no UI framework, the same shape as the mid-engine site. It is deployed to Cloudflare Pages by `deploy-site.yml`, by hand only.

The lab is the point of building the site early. `midman-api` is compiled to WebAssembly and a small JavaScript module wraps its C ABI, so the page runs the real model: every parameter count, loss, gradient and attention map comes from the same Rust code the tests check. Nothing is reimplemented in JavaScript. The engine is 256 KB with no imports, in two builds (SIMD and plain) chosen at load time; in Node, the SIMD build trained the Smoke preset 1.6 times faster, and both agree with the native build to within one float rounding step.

The chat page runs a trained model in the same way: the person gives the page the two files of a run (`weights.safetensors` and `tokenizer.txt`), or the `.zip` of a Train run's artifact as it was downloaded, and the model writes text, streamed as it comes, with a stop button. The files are read on the device and nothing is sent anywhere. The model runs in a Web Worker as the same WebAssembly build the lab uses (the page's worker loads it from `../lab/`), writing a few tokens at a time so that the worker can hear "stop" between steps and the page stays smooth. The point of it is a phone-only test of a trained model: no laptop, no server, no unpacking a zip. A base model continues text; it does not answer questions, and the page says so.

Layout under `web/`: `home/` (landing page), `lab/`, `chat/`, `tests/`, `benchmarks/`, `shared/` (theme), `site/` (the mdBook), and `_headers` (Cloudflare headers, with a Content-Security-Policy that allows only same-origin scripts, plus `wasm-unsafe-eval` on the lab and chat pages, and `worker-src 'self'` on the chat page). `scripts/assemble_site.py` puts the parts together into `dist/`.

Test status: 121 JavaScript tests across eleven files (engine against the real WebAssembly binary, charts, the whole lab page in a headless DOM, the two result pages, and 56 for the chat page: the model wrapper against the real binary and the native build's answers, the worker's host, the zip reader, the file picker, the write loop, and the whole page in a headless DOM over the real engine) and 7 tests of the assembly script. **Not tested: the pages in a real browser.** The page tests use a headless DOM (with recording canvases for the lab), so layout, real canvas rendering, touch behaviour, module workers and the file picker of a phone have not been seen by anyone yet; the chat page is the first thing to try on one.

## Modules

### `lab/engine.js`
**What it does:** The JavaScript side of the C ABI: loads the WebAssembly module from a URL, bytes or a compiled module, picks the SIMD or plain build with `loadBest`, and wraps every export in plain methods (`describe`, `configReport`, `presetConfig`, `ropeTable`, `createLab` and a `Lab` with `step`, `eval`, `stats`, `attention`, `embedding`, `destroy`). No dependencies; the same file runs in a browser and in Node.

**Decisions:** Results are copied out of library memory immediately, because the next call replaces them and memory growth detaches old views. A negative status becomes an `EngineError` with the library's message. Input arrays are written into `midman_alloc` memory and freed after the call. The module has no imports, so it instantiates with an empty import object.

**Tests:** `test/engine.test.mjs`: 17 tests against the real binary.

### `lab/charts.js`
**What it does:** Canvas charts (line, heat map, bars, scatter) that draw onto any 2D context, plus pure helpers: round tick positions, the viridis color map, number formatting and a deterministic two-component PCA.

**Decisions:** Drawing functions take the context and size, so the same code runs on a real canvas and on the recording context the tests use. A log axis skips values with no logarithm and says there is no data yet when nothing is left.

**Tests:** `test/charts.test.mjs`: 14 tests, numerics directly and drawing against a recording context.

### `lab/lab.js`
**What it does:** The lab page logic: `init(document, engine)` wires every control to the engine and the charts (parameter calculator, training with live loss, gradient and learning-rate charts, attention maps per head, rotary embeddings, embedding PCA) and returns its internals.

**Decisions:** Every engine error is caught at the event handler and shown in a banner, never thrown into the page. Running to the end is chunked through a scheduler so the page stays responsive, and Pause takes effect between chunks. Canvases are sized to their on-screen width at the device pixel ratio.

**Tests:** `test/lab.dom.test.mjs`: 16 tests that load the real `index.html` in a headless DOM with the real engine and drive it by clicks and edits.

### `lab/boot.js`
**What it does:** Loads the engine and starts the page, or shows why it could not.

**Decisions:** Kept in its own file so a strict Content-Security-Policy can forbid inline scripts.

**Tests:** Covered indirectly: the DOM test calls `init` directly.

### `lab/index.html`
**What it does:** The lab page: five tabs, each a labelled panel with controls and canvases.

**Decisions:** Mobile first. Canvases have text alternatives that the page updates (for example the loss curve reports its start and end).

**Tests:** `test/lab.dom.test.mjs` loads this file.

### `lab/lab.css`
**What it does:** Styles for the lab's tabs, form fields, readouts and chart grids.

### `lab/test/engine.test.mjs`
**What it does:** Tests of `engine.js` against the real WebAssembly build: no imports, the described presets and exact counts, config reports, the rope table, that the browser build trains like the native build (the first five losses and gradient norms of a known run agree to 1e-4), the schedule, stats, attention and embeddings, results surviving memory growth, determinism, handle safety, bad labs, blow-ups, 64-bit seeds, and `loadBest`.

**Decisions:** The native numbers are pinned from one native run, so the two builds are tested as one system.

### `lab/test/charts.test.mjs`
**What it does:** Tests of `charts.js`: ticks, the color map, number formatting, PCA (direction, ordering, degenerate input) and every drawing function against a recording context.

### `lab/test/lab.dom.test.mjs`
**What it does:** The end-to-end page test described above.

**Decisions:** jsdom is a test-only dependency (`npm install --no-save jsdom`). Without it the test skips locally; with `REQUIRE_DOM=1`, as in the workflow, a missing jsdom is a failure.

### `lab/test/support.mjs`
**What it does:** The recording canvas context shared by the lab tests.

### `chat/model.js`
**What it does:** A trained model in the engine, behind the C ABI functions for models (`midman_model_*`, `midman_write_*`): `Model.load(engine, { weights, tokenizer, preset })`, `start(request)`, `step(n)` (`{ text, done }`), `stop()`, `report()`, `destroy()`, and `info`. A request has the fields of the Rust `Request`, and `DEFAULTS` is the same defaults; a `suffix` that is not null makes it a fill. No DOM; it uses the lab's `Engine` for the buffers and the errors, so the same file runs in the worker and in Node.

**Decisions:** Input buffers are written into `midman_alloc` memory after the allocation (an allocation can grow, and so detach, memory) and freed after the call; results are copied out at once. A load that fails (`0`) throws an `EngineError` with the library's reason.

**Tests:** `test/model.test.mjs`: 9 tests against the real binary and the files and answers of the Rust example `chat_fixture` (see `docs/midman-api.md`). The main one: for each of five requests (a plain one, a greedy one, a fill, a 300-character prompt that is cut, special-token text) at step sizes 1, 5 and 1000, the browser build writes exactly the text, the stop reason and the token counts that the native build wrote, and the SIMD build does too. Also: the texts hold bytes that are not UTF-8 and control characters, so the replacement characters cross the boundary; stop; defaults; mistakes with their reasons; a model that cannot be loaded; and 20 loads and destroys that do not grow memory without bound.

**Tests (mutation):** 30 changes across `session.js`, `host.js`, `files.js`, `zip.js`, `chat.js` and `model.js`, one at a time, each followed by all the chat tests. 26 were caught in the first run and 4 survived: the step size shrinking to zero, the old model not being freed on a load, zip names being case-sensitive, and a later zip replacing the weights of an earlier one. Each has a test now and all 30 are caught. Two are caught by a hang rather than an assertion (the loop that never ends); the harness stops a test after 150 seconds and counts that as caught, which is honest for a loop that never ends but is the slow way to find out.

### `chat/session.js`
**What it does:** `writeText(model, request, { onText, shouldStop, yieldToHost, ... })` writes one text a few tokens at a time: it asks `shouldStop()` between steps, passes each piece of text on as it comes, gives the host a turn between steps, and resolves with the model's report. The model is anything with `start`, `step`, `stop` and `report`.

**Decisions:** The step size adapts: it starts at 1, doubles while a step takes under half of the target (40 ms) and halves when one takes over twice that, up to 256. A slow model then answers "stop" within a step or two, and a fast one is not held back by the yields between steps. The yield is a parameter (a timer by default; the worker passes a message channel, which has no minimum delay).

**Tests:** `test/session.test.mjs`: 8 tests with a fake model and a fake clock: the order of the text and the report; steps grow while quick; they never pass the cap and shrink when slow, but never below one token; a stop between steps and one before the first step; a step with no text is not passed on and an error from the model goes up; the default yield lets timers run.

### `chat/host.js`
**What it does:** What lives in the worker: the engine, the model and the text being written, behind a message protocol (`load`, `write`, `stop`, `unload` in; `loaded`, `text`, `done`, `unloaded`, `error` out; the header of the file lists the fields). `handle` never throws: a failure is an `error` message that says which message failed.

**Decisions:** It is kept apart from `worker.js` so that it can run, with the real WebAssembly, in Node. The old model is freed before a new one is loaded, so two are never in memory at once. A load, an unload or a second write while a text is being written is refused and the text is not hurt. A stop that arrives with nothing being written is forgotten, and the next text starts clean.

**Tests:** `test/host.test.mjs`: 9 tests with the real binary: loading answers with what the model is; a write streams the text and ends with a report equal to the native build's (all five requests); a text arrives in several pieces; a stop between two steps ends the text and a new write works after; a stop with nothing to stop is harmless; mistakes are error messages and the host goes on; a second write, a load or an unload during a write are refused; loading again replaces the model and unloading frees it; twenty loads in a row do not pile models up in memory.

### `chat/worker.js`
**What it does:** The page's worker: wires `host.js` to the worker's messages, loads the engine with the lab's `loadBest` (the two builds sit in `../lab/` on the assembled site), and uses a message channel for the yield between steps. Posts `ready` when it has started.

**Tests:** None of its own: it is five lines of wiring, and a module worker needs a browser. The host is tested; the worker is not.

### `chat/chat.js`
**What it does:** The page: picks the files (`files.js`), hands them to the worker, and writes text with a form of five settings (max new tokens, temperature, top-k, top-p, seed), a prompt and an optional suffix (enabled only when the model's tokenizer has the fill-in-the-middle tokens). While a text is written the new text is shown in a different colour; when it ends the page says how many tokens, how long, how fast, and why it stopped, and if the prompt was cut to fit the window. A form that is wrong is not sent and says which field.

**Decisions:** Everything is built with `textContent`, so what a model writes is never read as HTML (a test writes `<script>` and `<img onerror>` and checks no element was made). Messages that carry the id of an earlier text are ignored. A model that fails to load leaves no model (the worker frees the old one first) and the controls are hidden. An emptied number field is an error, not 0: `Number("")` is 0, so a blank temperature would have silently meant greedy (found by the DOM test).

**Tests:** `test/chat.dom.test.mjs`: 15 tests of the real `index.html` in a headless DOM, most over the real host and engine behind a fake worker that passes messages straight through: the start state; choosing the two files loads the model and shows what it is; writing streams into the page and the text equals the native build's; a fill; stop; stale messages; text is never HTML; form mistakes, field by field; files that are not a model; a model the worker cannot load; an error while writing keeps the text; a worker that cannot start or dies; a model without fill tokens; sizes (`formatParameters`); and what a phone needs (a viewport, labelled controls, no inline script).

### `chat/files.js`
**What it does:** `pickModelFiles(files)` works out which files a person gave: a `weights.safetensors` (or `state.safetensors`, or any other `.safetensors` if none is named better) with a `tokenizer.txt` (or any `.txt`), given together; or a `.zip` that holds them, found by name wherever they sit in it. A list with nothing usable is an error that says what was seen.

**Tests:** `test/files.test.mjs`: 7 tests with fake files and zips made in the test (including a zip with an upper-case name, and two zips that both have weights: the first wins).

### `chat/zip.js`
**What it does:** A small zip reader, so the artifact of a Train run can be given to the page as it was downloaded, with no unpacking on a phone. It reads the central directory and supports stored and deflate entries (deflate through the browser's `DecompressionStream`, which Node has too). It checks each entry's size and CRC-32. It says, by name, what it does not support: zip64, encrypted entries and other methods.

**Decisions:** No library: a zip reader for two entries is a hundred lines, and a page with no dependencies has nothing to keep up with. The central directory, not the local headers, is what to trust (an entry written with a data descriptor has zeros in its local header).

**Tests:** `test/zip.test.mjs`: 8 tests: the standard CRC-32; stored and deflated entries, including nested names and a 3 MB entry; a zip with a long comment after its end record; a zip written by Python's `zipfile` (a different writer, skipped if `python3` is missing); and the refusals (not a zip, cut short, a damaged directory, a flipped byte, a wrong size, encrypted, another method, too large, a missing local header, zip64).

### `chat/boot.js`
**What it does:** Starts the page, or shows why it could not. Kept in its own file so a strict Content-Security-Policy can forbid inline scripts.

### `chat/index.html`
**What it does:** The chat page: a file input, a status line, the model's description, and (once a model is loaded) the prompt, suffix, five settings, Write and Stop buttons and the output. Mobile first; the controls are labelled; the status and the output are `aria-live` regions.

### `chat/chat.css`
**What it does:** The few styles the page needs on top of `shared/theme.css`.

### `chat/test/support.mjs`
**What it does:** The engine and the fixture files for the chat tests (`MIDMAN_WASM`, `MIDMAN_CHAT_FIXTURE`); the SIMD build when `MIDMAN_WASM_SIMD` is set and the runtime can run it.

### `shared/theme.css`
**What it does:** The dark theme, header, cards, form controls and tables shared by every page.

**Decisions:** Colors, sizes and fonts are CSS variables so the site can be restyled in one place. There is no logo yet; the header is a text wordmark.

### `home/index.html`
**What it does:** The landing page: what the project is, links to the lab, docs, tests and benchmarks, and an honest note on what works and what is not started.

### `benchmarks/index.html`
**What it does:** The benchmarks page shell.

**Tests:** `test/render.test.mjs` loads this file.

### `benchmarks/render.js`
**What it does:** Renders `bench-results.json` (from `scripts/bench_summary.py`): a table per group with time, a relative bar, the 95% interval, throughput, and a badge against the `baseline-*` variant or a plain multiple against the `unit-*` variant.

**Decisions:** The badge thresholds are the same as the script's. Rendering is pure DOM construction from a document and data, so a test runs it headlessly.

**Tests:** `test/render.test.mjs`: 8 tests, rendering a real run (26 groups, 51 benchmarks).

### `benchmarks/boot.js`
**What it does:** Fetches `../data/bench-results.json` and renders it, or says that no results are published yet.

### `benchmarks/bench.css`
**What it does:** Styles for the relative bars and the ratio colors.

### `benchmarks/test/render.test.mjs`
**What it does:** Tests of the benchmarks renderer against a real result file.

### `tests/index.html`
**What it does:** The tests page shell, with a card for the CI results, one for the training smoke test and one for the data pipeline smoke test, and a lede that says what each checks.

**Tests:** `test/render.test.mjs` loads this file.

### `tests/render.js`
**What it does:** Renders `ci-results.json` (from `scripts/ci_summary.py`): each check's outcome, the totals, and a table of suites with failures first; the training smoke test's losses and accuracy; and the data pipeline smoke test (`data-smoke-results.json` from `scripts/data_smoke_summary.py`): the pass or fail line with the runner and commit, a table of the pipeline numbers and the first twelve digits of the output digests, and the scrubber-against-gitleaks line with the kinds where gitleaks found fewer samples. A result with no pipeline numbers still renders and says that the run is incomplete.

### `tests/boot.js`
**What it does:** Fetches the result files and renders them. A missing smoke-test file (training or data) only hides its card.

### `tests/test/render.test.mjs`
**What it does:** Tests of the tests-page renderer against a real CI result (291 passing tests in 20 suites), a training smoke-test result and a data smoke-test result (`test/fixtures/data-smoke-results.json`, from a local run of the workflow's steps).

**Tests:** 10 tests. The five added are for the data card: a real result with its numbers, digests and gitleaks comparison; a failed run marked FAIL with the note shown; no gitleaks line when the comparison did not run; an incomplete result; and the hidden container and the lede.

## CI and Workflows
`deploy-site.yml` builds the engine, makes the chat page's test model (`cargo run -p midman-api --example chat_fixture`), runs these tests (the chat tests need `MIDMAN_CHAT_FIXTURE`), builds the book, pulls the latest CI, benchmark and smoke-test (training and data) results from earlier runs, assembles `dist/` and deploys it. Run the tests locally with `MIDMAN_WASM=path/to/midman_api.wasm node --test web/lab/test/engine.test.mjs` (and the other files). See `docs/ci-and-workflows.md`.

## Fixes and Problems

### `chat/chat.js`
- **An emptied field read as 0.** `Number("")` is 0, so clearing the temperature box meant greedy decoding and clearing the seed meant seed 0, silently. The DOM test that sends blank fields found it; a blank is now an error that names the field.
- **Open: nothing here has run in a real browser.** Module workers, the phone's file picker, `DecompressionStream` on the phone's browser and the layout at 380 px wide are all unseen. If the zip does not unpack on the phone, the two loose files work.
- **Open: no history and no chat format.** The page continues text. A conversation needs a turn format (Q32) and post-training.

### `lab/test/engine.test.mjs` and `lab/test/lab.dom.test.mjs`
- **Both expected six presets after the Mini preset had been added (found while adding the chat tests).** The engine lists seven (smoke, tiny, mini, small, base, medium, large), so `deploy-site.yml` with `run_tests` on would have failed at the first of them. Both tests now expect seven (and the page eight options with "custom"), and the first checks Mini's 3,443,136 parameters.

### `lab/charts.js`
- **PCA reported rounding noise as signal.** The mean was computed as a sum of `value / rows` terms, which is not exact in floating point, so a cloud of identical points had residuals around 1e-16 and was reported as "100% of the variance explained". The mean is now summed first and divided once.

### `lab/test/lab.dom.test.mjs`
- **A test counted draws cumulatively.** A redraw reuses the same recording context, so the count after a second draw included the first. The test now counts only what the redraw added.

### `lab/test/engine.test.mjs`
- **Node 22's `--test` takes files, not directories.** The command in the header comment names the file.

### `benchmarks/test/render.test.mjs`
- **A wrong expectation:** `2.3045 ms` formats as `2.304` in floating point, not `2.305`. The test uses a value that does not sit on a rounding boundary.

### `home/index.html`
- **Open: there is no logo.** mid-engine's site uses a vectorized logo you supplied; none exists for midman-ai, so the header is a text wordmark.
- **Open: Cloudflare Pages versus Workers.** Cloudflare now recommends Workers with static assets for new projects and keeps Pages fully supported. This site uses Pages to match mid-engine and your existing token; switching is a different deploy command and a small config file.
