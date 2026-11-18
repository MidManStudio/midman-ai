# midman-agent

## Overview
The agent loop. A model is shown the tools, a task and what has happened so far; it writes a reply; a reply with a call in it is run through the tools of `midman-tools` in a sandbox and the result goes into the next prompt; a reply with no call is the answer. The loop runs under a budget, records every step, and then scores the episode with checks on the workspace (a command that exits 0, a file with the right text), which is a reward that needs no judge.

Status: working on Linux (it stands on `midman-tools` and `midman-sandbox`). 22 tests (13 unit, 9 integration tests with scripted models, the real tools, a real sandbox and a real workspace). There is no model in the crate: a `ScriptedModel` plays recorded replies, and the trained network goes behind the same `Model` trait later. **No trained MidMan model has run in it** (see "What is not verified").

Dependencies: `midman-foundation`, `midman-sandbox` and `midman-tools`; the tests use no others.

## Modules

### `lib.rs`
**What it does:** Crate root: the modules `agent`, `model` and `task`, and what they export (`Model`, `ScriptedModel`, `Task`, `Check`, `Score`, `run_checks`, `run_episode`, `Config`, `Episode`, `Step`, `Outcome`, `extract_call`, `render_prompt`).

### `model.rs`
**What it does:** The trait `Model` (`reply(&mut self, prompt) -> Result<String>`) and `ScriptedModel`, which says recorded replies in order, keeps the prompts it was given (`prompts()`) and says how many replies are left (`remaining()`). A script that has run out is an error, and that ends the episode with `ModelFailed`.

**Decisions:** The model gets one string and returns one string. Tokenizing, the context window and sampling belong to the model behind the trait, so the loop is the same for a script, for the trained network and for any other source of text.

**Tests:** 2 unit tests: the order and the kept prompts, and the exhausted script (it still keeps the prompt it was asked).

### `task.rs`
**What it does:** `Task` (a name, the prompt, a list of `Check`s), the four kinds of `Check` (`Shell`: a command line run with `bash -c` in the workspace exits 0; `FileEquals`; `FileContains`; `Missing`), `run_checks` (runs them in order in the workspace of the `Env`) and `Score` (one `CheckResult` for each, with what was checked and why it failed; `passed()`, `total()`, `all_passed()`, `reward()`).

**Decisions:**
- **The reward is the share of checks that passed** (0 to 1; 0 if there are none, and `all_passed` is false then), not a pass or fail, so a task with several parts gives a signal for partial work. A task with no checks has no score (`None`), not a score of 0.
- **Checks read the workspace, not the transcript.** What the model says it did does not count; the files and the exit status do. A check that cannot be run counts as failed, with the reason.
- **`Shell` checks run through the sandbox of the episode** (so with its limits and its policy: `bash` has to be allowed), in the workspace, and pass only on `Exited(0)`: a command that timed out or was killed has not passed.
- A file check reads at most 1 MiB.

**Tests:** 3 unit tests in the file (the reward arithmetic and its edges, the descriptions, the detail kept only for a failure) and the checks of `tests/episode.rs`, which run each kind against real files and a real shell: a command with exit status 3, a file with other text, a missing file, a text that is not in a file, a path that is there when it should not be.

### `agent.rs`
**What it does:** `run_episode(model, registry, env, task, config) -> Episode`. Each turn it builds the prompt (`render_prompt`), asks the model, and looks in the reply for a call (`extract_call`). No call: the reply is the answer and the episode ends (`Answered`, with the reply trimmed). A call: it goes to `Registry::dispatch_text` and the step records the reply, the call and the tool's result. The episode also ends on `TurnLimit` (`max_turns`, 20), `WallLimit` (`wall_time`, 600 s, checked before each reply), `Unreadable` (`max_unreadable`, 3 calls in a row that were not calls) and `ModelFailed`. Afterwards, however it ended, the checks of the task run and the `Episode` has the steps, the outcome, the score, the registry's records of this episode's calls and the time.

**Decisions:**
- **A call is the first `{...}` in the reply that has `"tool"` in it.** The braces are matched with strings and escapes understood, so braces inside a string do not count. An object that never closes is returned up to the end of the reply, so the tools can say what is wrong with it. A reply with braces and no `"tool"` (a piece of code, a sentence with a struct in it) is an answer, not a failed call. The cost: an answer that contains a JSON object with the word `"tool"` is read as a call.
- **A call that is not a call is answered, not skipped.** `InvalidArguments` and `UnknownTool` come back as the result in the next prompt (the registry's message already says what is wrong and lists the tools), and three in a row end the episode. Any other result, a failure included, is a call that was made and resets the count: a model that keeps asking for a file that is not there is wasting turns, which `max_turns` bounds, and not misreading the format.
- **The prompt is plain text with three markers**: the tools (`Registry::prompt_text`), `### Task`, then `### Assistant` and `### Result` for each step, ending with `### Assistant` as the cue. These are not the special tokens of the tokenizer: the turn markers of a chat format are not chosen yet (the question is open, below), and plain text works for any model.
- **A prompt over `max_prompt_bytes` (64 KiB) loses its oldest steps, a whole step at a time,** and says so at the start of the history (`(the first N steps are left out)`); the tools and the task never go. If nothing fits, the prompt is the tools, the task and the cue.
- **Checks run after any ending** (a turn limit, an unreadable model, a model that failed) so the reward is always about what is in the workspace.
- **The registry's records are sliced per episode**, so running several episodes through one registry keeps each one's calls apart.
- It does not interpret the answer and does not stop the model from calling a tool after it has found the answer: the checks decide whether the work is done.

**Benchmarks:** None; the loop is string work around the calls.

**Tests:** 8 unit tests in the file (the call in a reply: the cases that are calls and the ones that are not, braces and quotes and escaped quotes inside strings, an object that does not close; the prompt exactly, cut from the front, and exactly at its limit; the default limits) and the 9 tests of `tests/episode.rs`.

**Tests (mutation):** 20 changes to `agent.rs`, `task.rs` and `model.rs`, one at a time, each followed by all the tests of the crate. 15 were caught. 5 survived: the prompt limit one byte off, a call that needs only the word `tool` and not the key `"tool"`, a backslash that does not escape, an answer that is not trimmed, and the search for the next object resuming after the candidate instead of one character on. Four were real gaps and have tests now (a prompt exactly as long as the limit; `fn f(tool: &str) { tool; }` is not a call; a brace between escaped quotes; a reply with spaces around the answer) and were caught. The fifth is equivalent: a candidate that has no `"tool"` has no `"tool"` in any object inside it, so resuming after it finds the same call.

### `tests/episode.rs`
**What it does:** Episodes with scripted models, through the registry with all the built-in tools, a plain-backend sandbox and a real workspace, 9 tests: an agent that writes a broken script, runs it, fixes it with `apply_patch`, runs it again and answers, scored by three checks (the output of the script, the text of the file, a file that must not exist), with the calls recorded as `write_file`, `shell`, `apply_patch`, `shell` and the prompts showing the results the model saw; the score taken after a failure, with the eight kinds of pass and failure and the details; a task without checks; calls that are not calls (an unknown tool, missing arguments, an object that does not close) answered with the tool's message and ended by the third; a valid call resetting the count and a failing tool never counting; the turn limit, the wall limit (a zero budget asks the model nothing), a script that runs out and a turn limit of zero; an answer with braces and no call; a history cut from the front under a small prompt limit; each episode recording only its own calls.

The sandbox is the plain backend, because the tests give the model no real model-written commands (the scripts are fixed text). A real agent runs model-written commands and needs bubblewrap (`docs/midman-sandbox.md`).

## CI and Workflows
`ci.yml` runs the tests of this crate with the others. Nothing here needs more than the plain backend.

## What is not verified
- **No trained MidMan model has run in the loop.** The only models are scripts. How well a model of this project writes a call in the JSON format of `midman-tools`, counts the lines of a hunk header, or uses the results, is not known.
- **The prompt does not fit the models that exist.** The tools and the task alone, with no steps, are 3,266 bytes (the prompt of the six built-in tools), which is on the order of a thousand tokens; the Tiny and Mini presets have a window of 256 tokens and Small 512. An agent needs a shorter tool prompt (names and parameters only), a larger window, or both. That is a decision for the model, not for the loop.
- No run on GitHub (the crate is built and tested by `ci.yml` as the others are, and has not been run there).

## Fixes and Problems

### `tests/episode.rs`
- The sandbox needs its scratch directory to exist (the test rig made the workspace's directory and not the scratch one); the first run failed with the reason in the error.
- Two expectations were wrong and were corrected against the real output: the file tool says `created sum.sh (105 bytes)`, not `wrote`, and a prompt limit of 600 bytes over the floor was not small enough to cut six steps, so the test used 300.

### Open
- **The turn markers of a chat or agent format (Q32).** The prompt uses plain-text markers. If the tokenizer gets special tokens for turns, the format changes in `render_prompt` and in nothing else; the eight approved tokens (D14) stay as they are.
- **A model adapter for `midman-inference`** (tokenize the prompt, generate with a stop on the end-of-text token, decode): not written, because the window of the models that exist is too small for the prompt (above).
- **Episodes as training text.** The shell calls of an episode can be written as terminal sessions (`midman-tools::terminal`); that and the use of the reward for training are not built.
- The wall limit is checked between replies, so a model that never returns is not stopped by it; a model that runs in this process needs its own limit.
