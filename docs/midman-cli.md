# midman-cli

## Overview
The `midman` command: describe a trained model, write text with it, or talk to it a line at a time. It is a thin layer on `midman-runtime`: it reads the files, parses the arguments, times the run and writes the report.

Status: working on Linux with a random model; **not run on a trained model or on GitHub yet** (`cli.yml` is the run that does that). 15 tests (1 unit test, 14 in-process and binary tests with a small random model). Standard library plus path dependencies; `midman-tools` is used only for its strict JSON value and writer, as `mid-cli` does with `mid-reflect`.

The conventions are the ones of `mid-cli` in the mid-engine docs (`docs/mid-cli.md`): `--json` gives one JSON document on one line with a `schema`, a `command` and an `ok`; exit codes mean something; arguments are parsed by hand; output a program can rely on comes first.

## Commands
| Command | What it does |
|---|---|
| `midman info` | The shape of the model, its parameters, vocabulary and window, and whether the tokenizer has the fill-in-the-middle tokens |
| `midman generate` | Writes text for `--prompt` (or `--prompt-file`, `-` is standard input); with `--suffix` (or `--suffix-file`) it fills the gap between the two. `--samples N` writes N texts with seeds `seed`, `seed+1`, ... |
| `midman repl` | One prompt a line from standard input (`\n` in a line is a newline, `\\` a backslash); a text for each; `/quit` or the end of input leaves |
| `midman help`, `midman --version` | The commands, and the version |

Flags: `--weights FILE` and `--tokenizer FILE` (the two files of a run; required for `info`, `generate` and `repl`), `--preset NAME` (default: worked out from the weights), `--max-new`, `--temperature`, `--top-k`, `--top-p`, `--repetition-penalty`, `--repetition-window`, `--seed`, `--special` (read special-token text in the prompt as the token), `--keep-special` (let the model write special tokens), `--json`. A flag is `--name value` or `--name=value`; there are no positional arguments.

**Exit codes:** 0 done; 1 the thing asked failed (the file is not a checkpoint, the tokenizer is not the model's, the model could not write); 2 a usage error; 3 the environment is wrong (a file is missing or unreadable). With `--json` an error is a report with `ok: false` and an `error` of a `kind` (`failed`, `usage`, `environment`) and a `message`, on standard output.

**Streams:** the text goes to standard output as it is written (the prompt first, then the new text, then the suffix of a fill); the numbers go to standard error (`generate: sample 1: 80 new tokens (the limit of new tokens) in 1.20 s, 66 tokens/s`). With `--json` standard output has the one document: the samples with their text, the tokens given, cut and written, why it stopped, the seconds and the tokens a second. `repl --json` writes one such line for each prompt.

## Modules

### `lib.rs`
**What it does:** Crate root: the modules `args`, `commands` and `error`, and `run`, which takes the arguments and the three streams so that the whole command line can be tested in-process.

### `main.rs`
**What it does:** The binary `midman`: passes the arguments and the standard streams to `run` and exits with its code.

### `error.rs`
**What it does:** `Kind` (`Failed`, `Usage`, `Environment`) with the exit code and the name of each, and `CliError`.

### `args.rs`
**What it does:** Reads the command line by hand: the command, the global flags (`--json`, `--help`/`-h`, `--version`/`-V`, in any place) and the flags of the commands. A flag a command does not take, a flag given twice, a value that is not a number, a switch with a value and an unknown command or flag are usage errors that say which.

**Decisions:** `midman info --help` lists the commands rather than being an error. `--` is not special: there are no positional arguments, so there is nothing to protect.

### `commands.rs`
**What it does:** `run` and the commands. The model is loaded after the arguments are checked, so a usage error never costs the time of a load. `generate` writes each sample as it comes; `repl` unescapes each line and uses the next seed for each prompt.

**Decisions:**
- **Text is written as it is produced,** so a person sees it grow and a pipe gets it at once; a write error (a closed pipe) stops the writing and is reported as a failure.
- **The numbers go to standard error,** so standard output is only the text and a script can use it as it is.
- **The prompt can come from standard input once** (`--prompt-file -`); asking for both the prompt and the suffix from it is a usage error.
- **`repl` has no history:** each line is a prompt of its own. The models are base models trained on code and docs; a conversation format is not decided (Q32).

**Tests:** 2 unit tests (the escapes of `repl`; the request built from no flags is the runtime's default, which may end the text); the rest are in `tests/cli.rs`.

**Tests (mutation):** 17 changes to `args.rs`, `error.rs` and `commands.rs`, one at a time, each followed by all the tests of the crate. All were caught. A later change (the request's `no_end` set to true) was first not caught, and the unit test above was added for it. (One change was first written so that it did not compile, which proves nothing: the first runs counted that as a catch; the harness now tells the two apart and the change was rewritten.)

### `tests/cli.rs`
**What it does:** 14 tests, in-process on a random model of the Smoke shape (the files are made once) and once as the real binary: `info` in text and JSON; `generate` writing the prompt then the text, repeatable, and with `--name=value`; the JSON report with its numbers; samples with the next seeds; a fill (the prefix, the middle and the suffix); a prompt from standard input and from a file; a long prompt cut and the report saying how much; ten kinds of usage error (each exits 2 and says what is wrong), and a usage error as a JSON report; a missing file (3), a file that is not a checkpoint and a tokenizer of another model (1); `repl` with a blank line, an escape and `/quit` (and the end of input), and `repl --json`; `help` in all its forms, `help --json` and the version; and the binary's exit codes and streams.

## Using it
**On a runner:** `cli.yml` builds `midman` and `midman-server`, runs them on the artifact of a Train run and writes the summary.

**On the phone (not verified):** the usual route is Termux: `pkg install rust git`, clone the repository, then `cargo build --release -p midman-cli -p midman-server` (the workspace has crates that need more than the apps do, so name the packages), and copy `weights.safetensors` and `tokenizer.txt` from the Train artifact. A build on a phone is slow and may need `CARGO_BUILD_JOBS=2` to stay inside the memory. None of this has been tried.

## CI and Workflows
`ci.yml` runs the tests with the others. `cli.yml` runs the command line on a real model (`docs/ci-and-workflows.md`).

## What is not verified
- **A trained model has not been run through it.** The tests use a random model; `cli.yml` has not been run on GitHub.
- **Termux, macOS and Windows** are untried. The code uses nothing outside the standard library, so it should build; whether the files and the terminal behave is not known.
- **`repl` on a terminal** was tested with piped input only; the `> ` marker goes to standard error.

## Fixes and Problems

### Open
- No chat format (Q32): `repl` is completion, line by line.
- No `agent` command: the agent loop needs a prompt that fits the window of the models that exist (Q39).
