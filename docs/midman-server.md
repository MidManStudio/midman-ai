# midman-server

## Overview
A trained MidMan model behind a small HTTP API, on this device, with a one-page chat to try it from a browser. Standard library plus path dependencies (`midman-tools` only for its strict JSON reader and writer). It is a thin layer on `midman-runtime`.

Status: working on Linux with a random model; **not run on a trained model or on GitHub yet** (`cli.yml` starts it and calls it with curl). 25 tests (14 unit tests and 11 on a real socket, two of them with the real binary).

```
midman-server --weights weights.safetensors --tokenizer tokenizer.txt [--port 8080]
```

| Request | Answer |
|---|---|
| `GET /` | The chat page (one HTML file, no network use besides this API; light and dark) |
| `GET /health` | `{"schema":1,"ok":true}` |
| `GET /v1/info` | The preset, parameters, vocabulary, window, whether the fill tokens exist and the server's `max_new_cap` |
| `POST /v1/generate` | Writes text. Body: a JSON object with any of `prompt`, `suffix`, `max_new`, `temperature`, `top_k`, `top_p`, `repetition_penalty`, `repetition_window`, `seed`, `special`, `keep_special`, `stream`; unknown fields are refused. Answer: `{"schema":1,"ok":true,"text","prompt_tokens","dropped_tokens","new_tokens","finish","seconds"}`. With `"stream": true`: server-sent events, `data: {"text":"..."}` for each piece, then `data: {"done":true,...}` (or `data: {"ok":false,"error":{...}}`), and the connection closes |

Errors are JSON with `ok: false` and an `error` of a `kind` and a `message`: 400 for a body that is wrong, 404, 405 (with `Allow`), 408 for a request that never finished, 413 for a body over 64 KiB, 431, 501 for a chunked body (send a `Content-Length`), 503 with `Retry-After` while all the places for writing are taken.

**Limits (what one request can cost):** `--max-new-cap` (512) is the most tokens a request may ask for; a request that leaves `max_new` out gets 200, or the cap if that is lower. `--max-active` (2) texts are written at once; `--max-connections` (32) are open at once (another is closed at once); a request has 10 seconds to arrive; a body is at most 64 KiB and a head at most 16 KiB.

**Who can use it:** the server listens on `127.0.0.1` (this device) by default and has **no passwords**. Listening on any other address needs `--allow-remote`, which says so in its name: anyone who can reach the server can use the model's CPU time. `--cors ORIGIN` (or `*`) lets a web page from that origin call the API; without it no cross-origin call is allowed.

## Modules

### `lib.rs`
**What it does:** Crate root: `serve` (accepts connections from a listener until told to stop, each on its own thread, with the cap on open connections), `start` and `Running` (the server on its own thread, for the tests and for a program that embeds it) and what the other modules export.

### `main.rs`
**What it does:** The binary `midman-server`: reads the flags, loads the model, listens, prints `listening on http://ADDR/` on standard output (so a script can read the port when `--port 0` is used) and serves. Exit codes as `midman`: 1 the model could not be loaded, 2 a usage error, 3 the environment is wrong (a file is missing, the address is in use).

### `settings.rs`
**What it does:** The flags, by hand: `--weights`, `--tokenizer`, `--preset`, `--host`, `--port`, `--allow-remote`, `--max-new-cap`, `--max-active`, `--max-connections`, `--cors`, `--quiet`, `--help`, `--version`. A host that is not this device (`localhost` or a loopback address) without `--allow-remote` is refused.

### `http.rs`
**What it does:** Just enough HTTP/1.1: reads one request (the request line, the headers, a body of `Content-Length` bytes) with the limits above, and writes one response; every response closes the connection.

**Decisions:** No keep-alive, no chunked bodies, no pipelining: one request a connection keeps it small enough to be checked. A connection that sends nothing and leaves is not answered. A head over the limit is refused as soon as it is too long, not after reading it all.

**Tests (mutation):** with `api.rs` and the others below.

### `api.rs`
**What it does:** The routes and `Config`. Turns a JSON body into a request for the model (a field of the wrong type, a number out of range and an unknown field are 400 with the field named), counts the texts being written (a place is given back when the request ends, however it ends), and writes the answer, whole or streamed. The page is `page.html`, embedded in the binary.

**Decisions:**
- **A client that leaves stops the writing.** A write to a closed connection fails, the callback returns false and the place is given back at once.
- **A stream starts only if the prompt can be made,** so a fill the tokenizer cannot do is a 400, not a stream that opens and fails.
- **The page is one file and builds its DOM with `textContent`,** so text the model writes is never read as HTML.
- **The default `max_new` follows the cap.** The first version refused a request that asked for nothing when the cap was below 200 (found by a test with a cap of 100).

**Tests (mutation):** 17 changes to `http.rs`, `api.rs`, `settings.rs` and `lib.rs`, one at a time, each followed by all the tests of the crate. 15 were caught in the first run. 2 survived and now have a test: the limit on a head that never ends (the reader must stop at the limit, not read to the end), and a probe that connects and says nothing (it must get no answer). All 17 are caught. Not tried as a change: making the server keep writing after the client has left. I expect it would pass, since the place is given back a little later either way; the test checks that the place comes back, not how fast.

### `tests/server.rs`
**What it does:** 11 tests on a real socket with a random model of the Smoke shape: health, info and the page; a generate answer equal to what the runtime writes; a stream that adds up to the same text and ends with a done event; bad requests with the right status and a JSON body (and the server still serving after them); the 503 when all places are taken; a client that leaves mid-stream giving its place back; a silent client timed out (408) and too many connections dropped; a probe that sends nothing; CORS off by default and on when asked (the preflight too); and the real binary listening on a port chosen by the system and exiting with the documented codes.

## CI and Workflows
`ci.yml` runs the tests with the others. `cli.yml` builds the server, starts it on a trained model and calls it with curl (health, info, the page, a whole text, a streamed one that must add up to the same text, and a bad request that must be 400).

## What is not verified
- **A trained model has not been served.** The tests use a random model; `cli.yml` has not been run on GitHub.
- **Load:** no test of many clients at once beyond the caps; the one-thread engine is the limit, and `--max-active` is the guard.
- **The chat page** has not been opened in a browser by me: it is checked as served (the right bytes, the right headers) and its script is plain `fetch` with a stream reader. It is the first thing to try on the phone.
- **Termux and other systems** are untried (`docs/midman-cli.md`).

## Fixes and Problems

### Open
- No passwords or tokens: the server is for this device. A token would be the first addition before exposing it.
- No keep-alive, no `HEAD`, no compression: not needed so far.
- The browser path without a server is the chat page (`docs/midman-web.md`): the same model runs in WebAssembly in a worker, with the two files given to the page. The server's own page is the way to try a model from a browser on a device that runs the server (Termux), the chat page the way to try one with no server at all.
