# midman-trainer

## Overview
Tools for the training side of MidMan, as a command line (`midman-trainer`) and a library (`midman_trainer`).

Status: one tool is built, `compile-rate`. It has a model write the body of twelve short Rust functions, several times each, and counts how many of the bodies parse, compile and pass the function's unit test. It exists because held-out loss says how well a model predicts text and says little about whether the text it writes is Rust: a model can lose half a nat and still write nothing that compiles. The same count tells when training on checks as rewards (D9) can start: if almost no body compiles, a reward for compiling is almost always zero and there is nothing to learn from; the rate where it stops being near zero is where that work becomes possible. A rate of zero is the expected answer for a model of a few million parameters after a short run, so the tool also checks its own checking (`--self-check`) and the workflow runs that first.

Not built: `train`, `resume`, `anneal` and `eval` commands. Training is still `crates/midman-training/examples/train.rs` run by `train.yml`, and the decay that finishes a stopped run is `--anneal-steps` of that example (see `docs/midman-training.md`). Promoting the example into a command of this app is the plan, not the state.

Commands: `compile-rate`, `help`, `version`. Every command takes `--json` for one JSON document on one line (`schema`, `command`, `ok`, then the command's fields). Exit codes follow `docs/mid-cli.md` of Mid Engine: 0 done, 1 the thing asked failed, 2 a usage error, 3 the environment is wrong. Arguments are read by hand, with the standard library only (`midman-tools` is used for its JSON value and writer, `midman-sandbox` to compile and run the model's code, `midman-runtime` to load the model and write text).

## Modules

### `lib.rs`
**What it does:** Declares the modules and exports `run(args, out, err) -> u8`, which takes the streams as arguments so the whole command line can be tested in-process. `eval`, `judge`, `scan` and `tasks` are public so the tests can use them directly.

### `main.rs`
**What it does:** Reads `std::env::args`, calls `run` with the real streams and exits with its code.

### `error.rs`
**What it does:** `TrainerError` with a `Kind` (failed 1, usage 2, environment 3) and a message; the JSON form of an error has `kind` and `message`.

### `args.rs`
**What it does:** Reads the command and its flags as `--name value` or `--name=value`. A flag the command does not take, a flag given twice, a flag with no value, a value that is not a number, an unknown preset or backend, and a command word where a flag was expected are usage errors that say what was wrong. `--help`, `-h`, `--version` and `-V` win over a command. `--self-check` is the one switch.

**Decisions:** No positional arguments and no argument library, as in the CLI (`docs/midman-cli.md`). A value that starts with `--` is taken as the next flag, so a missing value is reported as missing and not read as the flag's value.

**Tests:** Four unit tests: both spellings and every flag, the switch and the rest, help and version winning, and thirteen misuses each with its message.

### `commands.rs`
**What it does:** `help`, `version` and `compile-rate`. `compile-rate` checks the flags first (samples 1 to 999, `--max-new` 1 to 1024, a temperature above 0, `--top-k` at least 1, `--top-p` above 0 and at most 1, `--timeout` 1 to 600 seconds, default 30), reads the weights and the tokenizer (a missing file is an environment error, a file that is not a model is a failure), makes the judge, runs the measurement, and writes the text report (or the JSON report), the tab-separated table (`--tsv`) and the Markdown summary (`--markdown`) if asked. Progress goes to standard error, one line for each sample, except with `--json`. With `--self-check` no model is read: the judge checks itself and the exit code is 1 if any check failed (the report is written first).

**Decisions:** The files are read before the judge is made, so a wrong path is reported before a missing compiler. The default backend is bubblewrap, which also runs the unit tests; `--backend plain` compiles only (see `judge.rs`). The JSON report has the model (`preset`, `parameters`, `vocab_size`, `window`), the backend, the settings, the counts and rates, the number of syntax errors, the error codes, a row for each task, and the verdicts of every sample without the bodies (the bodies are in the table).

**Tests:** Eleven integration tests (`tests/compile_rate.rs`).

### `tasks.rs`
**What it does:** The twelve tasks: `add`, `max_of`, `is_even`, `square`, `factorial`, `sum`, `count_char`, `reverse`, `clamp`, `is_palindrome`, `fib` and `smallest`. A task is the start of a Rust file (a comment line and a signature that ends in `{`, then a line break and four spaces), a reference body, and a unit test module that is appended after the function to run it.

**Decisions:** The functions use only integers, floats, characters, strings and slices, so a correct body needs no imports. They are short and standard, because the point is whether a small model can write a function that compiles at all, not how well it programs. The set is chosen by hand and is small on purpose, so a measurement is quick; it is a gauge, not a benchmark. The tests check a few values and the edge cases (an empty slice, zero), and every correct way of writing a function passes them. The reference bodies are there to check the checking: every one must pass its test.

**Tests:** Three unit tests: names unique and prompts well formed, every reference closes at its last brace and only there, and `source` is the prompt and the body. The references are run through the judge by the judge's tests and by `--self-check`.

### `scan.rs`
**What it does:** `Scanner` follows the braces of Rust text as the model writes it, in pieces of any split, and says at which byte of a piece the outermost brace closes. Braces in strings, character literals and comments do not count; lifetimes are told from character literals (`'a` against `'a'`); block comments nest; a closing brace in the middle of a multi-byte piece is cut on a character boundary. `close_of` does it for a whole text.

**Decisions:** It is a scanner, not a parser: it stops the model at the end of the function so a body is not followed by whatever else a small model writes next (an invented second function would make a good first one fail), and `rustc` has the last word on whether the text is Rust. Raw strings with a quote inside (`r#"a"b"#`) and other rare forms are not followed. It is one state machine over characters with a one-character look-ahead for a lifetime (the character after the quote is read again as code if no closing quote follows), because the model's text comes in pieces and a look-ahead over the text would not.

**Tests:** Nine unit tests: a plain body, nested braces, braces in strings and in characters (including an escaped quote followed by a brace, `'\u{7D}'` and a lifetime followed by a brace), braces in comments, a text that never closes, nothing after the close, a scanner that starts closed, and that every split of the pieces of a text with strings, escapes, characters, lifetimes, nested comments and a multi-byte character closes at the same byte.

### `judge.rs`
**What it does:** `Judge` compiles and tests Rust text inside the sandbox. First `rustc --edition 2021 --crate-type lib --emit=metadata -A warnings --error-format=short`: its errors are read (`diagnostics`) and the text is **parsed** if none is a syntax error (`parsed`), **compiled** if `rustc` exited 0. If it compiled and the backend is bubblewrap, the text is built again with the task's unit test after it (`rustc --test`, linked with the real path of `cc`) and the test binary is run: **passed** if that exits 0. `self_check` runs known texts through it: every reference must parse, compile and pass; a syntax error must not parse; a type error must parse, not compile and give an error code; with bubblewrap also a body that compiles and is wrong must fail its test and one that never ends must fail it (by the time limit). A judgement also has the error codes and the first error on one line, and when the test run fails, why (`the test run failed: ...`).

**Decisions:**
- The compiler is the file `rustc --print sysroot` names plus `bin/rustc`, not the launcher on the path: the sandbox sees only that toolchain's directory (read-only) and the base system, and a rustup launcher would need the rest of the home directory.
- The linker is the real path of the `cc` on the search path (`std::fs::canonicalize`), passed as `-C linker=`. On Ubuntu `cc` is a link to `/etc/alternatives/cc`, which the sandbox does not have, so `cc` itself is not found inside it (found by the first test run: `linker cc not found`). With no `cc` the bubblewrap judge is an environment error that says so, instead of a judge that can never pass anything.
- The unit tests are built and run only with bubblewrap. The plain backend is not an isolation boundary (`docs/midman-sandbox.md`) and a test runs the model's code, so with `--backend plain` the tool compiles and never runs; the compile step needs no isolation beyond limits (it can read files at compile time, which the bubblewrap run denies by not mounting them).
- "Parsed" is a reading of `rustc`'s words, not a parser: an error without an error code is a syntax error, except four messages that come after parsing (a macro, attribute or derive that is not found, and a format string that is not a literal). The rule is tested against what `rustc` really says for an operator with nothing after it, an unclosed block, a stray token, a missing delimiter, a missing macro, a type error and an unknown name. It can be wrong in a rare case and is used only to tell syntax errors from the rest in a report.
- `--error-format=short` gives one line for each error, which is easy to read and keeps the first error to a line. `-A warnings` keeps warnings out of the output.
- Limits for each command: the wall time and the CPU time are `--timeout` (30 seconds), 8 GiB of address space (`rustc` reserves a lot of address space it does not use), 512 MiB for a file, 512 open files, 256 MiB of temporary space and 256 KiB of output. The network is denied with bubblewrap.
- A text that compiles but whose test build fails (for example a body that adds a second `tests` module after itself) counts as not passed, with the compiler's message as the reason.

**Tests:** Ten unit tests. The reading of the short format with and without codes and without a file prefix; lines that are not errors; the syntax rule and its exceptions; the first error cut to length; `rustc`'s own words on nine texts (plain backend); every reference passes and a wrong body and an endless body fail (bubblewrap, 8 seconds for the endless one); a text that compiles but breaks the test build; the self-check on both backends; a missing compiler. The tests that need `rustc` or a working bubblewrap and linker skip with a message where they are not there.

### `eval.rs`
**What it does:** The measurement. For each task and each sample the model writes the rest of the function (`write_body`, stopped at the brace that closes it, at most `--max-new` tokens), and the body is judged (`judge_body`). A sample is **closed** if the braces closed within the limit; a sample that did not close is not compiled and counts as failing every later step, with the first error saying how many tokens it wrote. The counts are over all the samples: closed, parsed, compiled, passed, with the mean number of new tokens, the number of closed samples that had a syntax error, and the error codes of samples that parsed but did not compile, most frequent first. A report is rendered as text, as Markdown, as JSON (`to_value`) and as a table with a line for each sample (`render_tsv`: the verdicts, the first error and the body, with tabs and line breaks escaped and the body cut at 400 characters).

**Decisions:** Sample `k` of task `t` is written with seed `first seed + 1000 t + k`, so every sample is different and a run can be repeated exactly; the generation is the runtime's, so the same weights, settings and seed give the same text as `midman generate`. The defaults are 4 samples (48 in all), 160 new tokens, temperature 0.8, top-k 40, top-p 0.95, seed 1: a short run should take a few minutes on a runner (not measured) and the rates have a noise of several percent; more samples make them steadier. `passed` is zero by construction without tests (the summary says so). The error codes are counted only for samples that parsed, so that a pile of syntax errors does not hide the type errors that show a model learning to write code that is nearly right.

**Tests:** Eleven unit tests: the stop at the closing brace (in the middle of a piece, after it, and in a multi-byte piece), the seeds, the counts over all samples and per task (with a syntax error, a sample that did not close, a sample that passed and one that failed), the error codes and their order, no samples, the text report, the Markdown report, the table with its escaping and its cut at 402 characters, and the JSON with and without tests, and its round trip.

### `tests/compile_rate.rs`
**What it does:** Eleven integration tests that run the command line in-process on a random model of the Smoke shape with a bytes-only vocabulary (a random model writes noise, so what is checked is that everything runs, counts and reports consistently): the counts of a run and that each step is a subset of the one before; the same seed gives the same report and another seed another text; the table, the Markdown, the progress on standard error and that each sample has its own seed and its own text; the default bubblewrap backend runs the tests where it works (and says so as an environment error where it does not); the self-check on the plain backend; a compiler that is not there; a compiler that says yes to everything is reported as a failed check with exit 1; every usage mistake with exit 2 and its message (also as JSON on standard output with nothing on standard error); missing and unreadable model files; help and version; and the real binary's exit codes.

## CI and Workflows
`ci.yml` and `benchmarks.yml` list `midman-trainer` in their package choice, so its tests run in CI; the tests that need bubblewrap skip there if it is not installed. `cli.yml` has the compile rate as a step (`compile_rate`, on by default, and `compile_samples`): it installs bubblewrap, runs `--self-check` (which fails the step if the judge is wrong, so no rate is made from a broken judge), measures the Train run's model, and adds the Markdown table and the self-check line to the job summary and the table to the uploaded files. See `docs/ci-and-workflows.md`, section `cli.yml`.

## What is not verified
- It has never been run on a trained model, and never on GitHub. The tests use a random model, and the sandbox here is a root container with Rust 1.91 in `/usr/lib` and `gcc` installed.
- On a runner the compiler lives in the user's home (`~/.rustup/toolchains/...`), outside `/usr`, so the toolchain directory has to be mounted into the sandbox; here it is under `/usr` and visible anyway. That path through `Policy::read_only_paths` is what the first run on GitHub tests.
- The twelve tasks were chosen by hand and the rates they give are a gauge of this tool, not a standard measure. Nothing says what rate a model of a given size should reach.
- "Parsed" is a heuristic over `rustc`'s messages.
- The model's code is run in a bubblewrap sandbox, which is not a security audit: there is no `seccomp` filter, the kernel is shared and `/usr` is visible (see `docs/midman-sandbox.md`).

## Fixes and Problems

### `judge.rs`
- **Linker not found in the sandbox.** The first run of the judge's tests with bubblewrap failed in the test build with ``linker `cc` not found``: `/usr/bin/cc` is a link through `/etc/alternatives`, which is not in the sandbox. The judge now passes the real file as the linker. Found by the test, fixed.
- **A test failure said nothing.** A failed test run gave `passed: false` and no reason; the first error is now the first line of what the run wrote to standard error, or the exit status.

### `scan.rs`, `eval.rs`, `judge.rs`, `commands.rs`
- **Mutation testing.** 55 changes, one at a time, each followed by the tests that cover the file (the unit tests of the module, the judge's tests with the sandbox, or the integration tests): in the scanner (each state and the counting), in the stop at the brace, the counts, the seeds, the table, the JSON, the judge's reading of `rustc` and what it does with the answer, the flag limits, the exit codes, the default backend and the argument checks. 50 were caught by the tests as first written. Five survived and were real gaps, closed with tests, and all 55 are caught: the scanner ignoring the escape in a character literal (an escaped quote followed by a brace), the table's cut at 400 characters (the test used the constant it was testing), `tests_run` always true in the JSON, every sample written with the first seed (the table showed the right seeds, the text did not differ between samples), and a failed test run not described (the test only reached the case where nothing was written to standard error). The runner of the mutation tests was killed once in the middle of a run and left a changed `judge.rs`: found by comparing the sources with the copies before anything else, restored, and the run continued from the next change.
- **Open: slow tests.** The tests that use the sandbox take about 80 seconds in the library and 18 in the integration tests, because every reference body is compiled and linked in a sandbox; nothing was done about that.
