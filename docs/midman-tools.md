# midman-tools

## Overview
The tools an agent may call, on top of `midman-sandbox`: a strict JSON reader and writer (a model's call arrives as text), schemas that check a call's arguments and report every problem at once, a registry that takes a call as text, runs the tool and cuts a long result for the model, and six built-in tools: a shell, four file tools and a patch tool. A terminal-session formatter turns commands, outputs and exit statuses into training text with the tokenizer's `<|command|>`, `<|output|>` and `<|exit_status|>` tokens.

Status: working on Linux. 132 tests (89 unit, 22 integration tests of the tools, 3 of the terminal text, 4 with bubblewrap, 10 of the patch tool, 3 of the patch tool against `git apply`, 1 doctest). Tested here, not run on a GitHub runner (the tests need the sandbox crate's requirements; see `docs/midman-sandbox.md`). It has no agent loop yet: nothing decides which tool to call. That is `midman-agent`, and it has no model to drive it that can use tools.

Dependencies: `midman-foundation` and `midman-sandbox`. The tests also use `midman-tokenizer`, and the patch tests use `git` (a test says "skipped" and passes where `git` is missing, unless `MIDMAN_REQUIRE_GIT` is set). Everything is the standard library: no JSON crate.

What an agent gets from it:
- `shell`: run a command in the workspace and get the exit status, standard output and standard error. Every call starts a new shell; files stay, variables and the working directory do not.
- `read_file`, `write_file`, `list_dir`, `replace_in_file`: work on the same workspace directory as the shell, so what a command writes is there for the file tools and the other way round.
- `apply_patch`: put a patch in unified diff format (what `git diff` writes) on one or more files, all or nothing, in the way `git apply` places it. It makes files and removes them too, and `check_only` says whether a patch would apply without changing anything.

How safe it is is the sandbox's business, and the tools add to it two things. First, the file tools run in the supervisor, outside the sandbox, on a directory that a command has been writing to, so they never follow a link: a command can leave a link to a host file, and a read through it would hand the file to the model. Second, a call is checked before anything runs.

Limits:
- One call at a time, one workspace per agent. The file tools check a path and then use it, which is sound only while nothing else changes the workspace in between; the registry is not thread-safe and takes `&mut self`.
- The result a model sees is bounded (`Registry::new(max_result_bytes)`, at least 128 bytes), and the text of a long result keeps its head and its tail.
- No network tool, no tool that starts a process other than a shell, no search tool (use `grep` through the shell).
- The call format is JSON: `{"tool": "name", "arguments": {...}}`. The turn markers of a chat or agent format are not chosen yet (`docs/midman-tokenizer.md`), so nothing here decides how a model is asked to write a call, only how a call it wrote is read.
- A tool's parameters are flat: strings, integers, numbers, booleans and arrays of those. No nested objects.

## Modules

### `lib.rs`
**What it does:** Crate root. Declares the modules and re-exports the types a user needs. Its documentation has a doctest that makes a registry, writes a script with `write_file`, runs it with `shell` and checks the output, so the path from the text of a call to a result in a sandbox is compiled and run in every `cargo test`.

### `json.rs`
**What it does:** `Value` (null, boolean, integer, float, string, array, object), `parse` and `to_json`. `Value::get`, `as_str`, `as_i64`, `as_f64`, `as_bool`, `as_array` and `type_name` read a value.

**Decisions:**
- The parser is strict, as RFC 8259 is: no comments, no trailing commas, no single quotes, no leading zeros, no `.5` or `1.`, no raw control characters in strings (all of 0x00 to 0x1F are tested, not only newline and tab), no lone surrogates in `\\u` escapes, no byte order mark, no text after the value. An error has the byte offset of the problem and a message.
- **A key twice in an object is an error.** The meaning would depend on which one a reader takes, and for a tool call a model that wrote one twice has made a mistake worth telling it about.
- Nesting deeper than 64 is an error, not a stack overflow: a model, or a text pretending to be one, can write a hundred thousand `[`. Objects count the same way. Tested at 64, 65 and 100,000.
- A number without a fraction or exponent that fits an `i64` is an `Int`; any other number is a `Float`, and one that is not finite (`1e999`) is an error. So `10` and `10.0` differ, and a schema decides what a parameter accepts (an integral float is accepted for an integer parameter).
- Objects keep the order of their keys; lookup takes the first match, and there is only one.
- Writing is compact. A float that is whole is written with `.0`, so it reads back as a float; a float that is not finite, which JSON cannot say, is written as `null`. Strings escape `"`, `\\` and the control characters (`\\b \\f \\n \\r \\t` and `\\u00XX`); everything else, including `U+2028`, is written as it is.

**Tests:** Fourteen: the literals; integers and floats (fifteen cases, including the largest and smallest `i64` and the first number past it); strings with every escape and a surrogate pair; arrays and objects nesting with their order kept; fifty-three texts that are not JSON; every control character refused raw and a space and DEL allowed; the offsets and messages of errors; a repeated key; nesting at the limit and past it; the exact output of writing; values that read back as themselves; five hundred random values (a seeded generator, with quotes, backslashes, control characters, accents, a euro sign and a crab in the strings) that round-trip; the accessors; the printed form of an error.

### `schema.rs`
**What it does:** `Kind` (string with length bounds or a list of allowed values, integer with a range, number with a range, boolean, array of a kind), `Param` (name, description, kind, required, default), `Schema`, `Args` and `Problem`. `Schema::validate(&Value)` checks the arguments of a call and returns them with the defaults filled in, or every problem. `Schema::describe()` writes the parameters in words; `Schema::to_json_schema()` writes them as a JSON Schema object.

**Decisions:**
- **Every problem is reported, not the first.** A model that is told one thing at a time spends a turn on each; a reply that lists all of them can put them right at once. That includes the items of an array: too many items and a bad item are both reported (the first version returned early and hid the bad items; a test expectation found it).
- Types are strict: `"5"` is not an integer, `"true"` is not a boolean, and the message says what was given (`the string "5"`, `the number 5.5`, `an array of 3 items`, `null`), quoting at most 40 characters of a string.
- A parameter that is not in the schema is a problem and the message lists the real ones: a misspelled name would otherwise be ignored and the default used, and the call would do something other than what was meant.
- An integral float is an integer (`10.0` is 10), a fraction is not, and a float too big for an `i64` is refused by its own check: without it `1e30` would saturate to the largest integer and be accepted by a parameter whose range is the whole type (found by mutation testing).
- `null` for an optional parameter means it was left out; for a required one it is a wrong type.
- A schema is checked when it is made: names (lower case letters, digits and `_`, not starting with a digit, at most 64 bytes), no name twice, and every default valid for its kind. A mistake of the person who wrote a tool shows when the tool is made, not when a model first calls it.
- `describe` and `to_json_schema` are tested for their exact text: what a model reads is part of what the crate does.

**Tests:** Fourteen: good arguments with defaults; bounds inclusive at both ends of integers, numbers and string lengths; every problem at once with its path; array items by position; strict types (eleven cases); integral and fractional floats and a float too big for an integer; `null` for optional and required parameters; empty strings; arguments that are not an object; the checks of a schema when it is made (names, a name twice, defaults); the description line by line; the JSON Schema exactly; long strings quoted short.

### `tool.rs`
**What it does:** `ToolSpec` (name, description, schema), the `Tool` trait (`spec` and `call`), `Env` (the sandbox and the workspace a tool works with), `ToolResult` (a `Status`, the text a model sees, and for a command that ran to its end the exit status) and `Status` (`Ok`, `Failed`, `InvalidArguments`, `UnknownTool`, `Denied`, `TimedOut`).

**Decisions:** A command that exits with a status other than 0 is `Status::Ok` with the status in `exit_status` and in the text: the tool did what was asked, and a failing build or test is exactly what the model has to read. `Failed` is for a tool that could not do it (a file that is not there, a command that was killed). The coarse status is for programs that count calls (a reward, an evaluation); the text is for the model.

### `registry.rs`
**What it does:** `Registry`: `register`, `names`, `specs`, `prompt_text` (how to call a tool and each tool with its parameters, for the prompt), `dispatch(env, name, &Value)`, `dispatch_text(env, text)` (a call as the model wrote it) and `records` (one `CallRecord` per call: tool, status, time, whether the result was cut, its size). `truncate_middle` cuts a text.

**Decisions:**
- A call is `{"tool": "name", "arguments": {...}}` and nothing else may be in the object (a member that is no part of a call is reported); `arguments` may be left out for a tool that takes none. A call that is not valid JSON, not an object, or without a string `tool` gets a reply that says what a call looks like. An unknown tool gets the list of the real ones.
- **A tool that panics does not take the agent down.** The call is caught and the result is `Failed` with the message ("The tool `x` crashed: ..."), for a panic with a string, a formatted message or anything else. A long agent run is worth more than the process that happens to hold a bad tool.
- **A long result is cut in the middle**: the first two thirds and the last third of what fits, with a line that says how many bytes are left out. The end of a compiler's output or a test run is where the answer is, so a cut that keeps only the start loses it. The result is never longer than the limit, and never cuts a character (tested at four widths of character and at several limits). A limit below 128 bytes is raised to 128; below that there is no room for the line, and a text is then simply cut at the start.
- Every call is recorded, including calls that never reached a tool, under the name the call gave or `(unreadable)`.
- A tool name can be registered once.

**Tests:** Ten: a registered tool with checked arguments and defaults; an unknown name lists the tools; invalid arguments say every problem and the parameters; nine kinds of text that are not a call; a panicking tool (a message and no message) and the registry still works; a name registered once; a long result cut in the middle and recorded; the prompt; truncation (character boundaries at four widths, the count in the marker, the two thirds and one third); a limit too small for a marker, and the minimum.

### `builtin.rs`
**What it does:** The tools `shell`, `read_file`, `write_file`, `list_dir` and `replace_in_file`, and `register_builtin`, which adds those five and `apply_patch` (`patch.rs`).

**Decisions:**
- **`shell`** runs `bash -c <command>` (or `sh`; `bash` is the default, because bash and POSIX `sh` are the dialects of the first work, which is not settled with you) through `Sandbox::run_in` in the workspace. The command is one argument of `-c`: no text of ours is put in a script, so quotes, backticks and `$(...)` in a command are the shell's to read and nobody else's. The result is `exit status: N` and then the standard output and the standard error as two sections (only those with something in them; `(no output)` otherwise). A status over 128 and up to 192 gets a line that says it usually means a signal, and which (a command ended by a signal inside bubblewrap comes back as 128 plus the signal). A timeout, an output flood, a signal and a refusal by the policy each have a status and words of their own, and what was printed before is kept.
- **`read_file`** shows lines with their numbers, in parts (`start_line`, `max_lines`, at most 2000 lines), with a footer that says where to go on. A file that is not valid UTF-8 is shown with replacement characters and says so. An empty file, a start past the end, a directory, a missing file, a file over 1 MiB and a path through a link each have a message.
- **`write_file`** replaces or creates (it says which), makes directories, and takes content up to 1 MiB.
- **`list_dir`** sorts, shows the kind of each entry and the size of files, never follows a link, and says when there are more than 500.
- **`replace_in_file`** takes an exact text that must be in the file once. Not found, found more than once (it says how many), `old` the same as `new`, and a file that is not UTF-8 all change nothing and say so. It says at which line the change was made. Matches are the non-overlapping ones `str::matches` finds, so `aa` in `aaa` is found once.
- The file tools use `Workspace`, which refuses a path through a link (see `docs/midman-sandbox.md`, section `workspace.rs`).

**Tests:** Three unit tests in the file (the names of signals, the sections of the output with the newline added only where missing, and each way a command can end with its status and words), and the 22 integration tests of `tests/tools.rs`, which call the tools through the registry.

### `patch.rs`
**What it does:** Applies a patch in unified diff format to the files of a workspace. `parse` reads the text into a `Patch` (files, each with hunks of context, removed and added lines), `apply` puts it on anything that implements `Files` (look at a path, read, write, remove; `WorkspaceFiles` is the workspace), and `ApplyPatch` is the tool `apply_patch`, with the parameters `patch`, `check_only` and `zero_context`. All of a patch is applied or none of it: every file is worked out in memory first, a problem in any file changes nothing, and the reply lists the problem of every file that has one.

**Decisions:**
- **`git apply` is the reference, and the tests hold it to that.** A reward in the plan for post-training is `git apply --check`, so a patch that this tool takes and git refuses would make the reward lie. Hunks are therefore placed as `git apply` places them: the search starts at the line the new text starts at (`new_start`), in the file as the hunks before it left it, and looks at that line, then one after, one before, two after, two before, and so on; a hunk that starts at line 0 or 1 is held to the start of the file, and one without a line of context after its last change to the end of the file, with no way out if its lines are elsewhere. `zero_context` is `--unidiff-zero`: it takes those two rules away, for a patch made with `git diff -U0`. When a hunk is refused for those rules, the message says where its lines are and which rule it hit.
- **Where it is stricter than git, on purpose, and says so.** (1) Git compares bytes, so a last line marked `\ No newline at end of file` matches the start of any longer line, or a line that has a line break, and the whole line is replaced. This tool finds the same place and refuses, naming the line. (2) Hunks must come in the order of the file and must not overlap; git applies a hunk that landed before the one preceding it. (3) A hunk that only adds lines and has no context goes, in git, at the end of the file whatever its header says; here that is refused unless the header says the end or `zero_context` is set. In the differential test a refusal like these is counted separately and may only come with those words.
- **A miscounted hunk is an error, not a guess.** A hunk is as long as its header says. Fewer lines, more lines or a line that does not start with a space, `-` or `+` is refused with the count the header gave and the line that disagrees; `git apply` would ignore the extra lines. An empty line inside a hunk is an empty context line (the space was lost), and blank lines between hunks and files are skipped.
- **What is read.** `diff --git` lines and the lines under them (`index`, `new file mode 100644`, `deleted file mode`), plain `--- ` and `+++ ` lines (a name ends at a tab), `/dev/null` for a file that is made or removed, a leading `a/` or `b/` taken off a name once, `\ No newline at end of file` on any line, and the entries `git diff` writes for an empty file, which have no `---` line. Refused with a message that says what to use instead: renames and copies, mode changes and new files with another mode, binary patches, names in quotes, a patch with Windows line endings in its headers, the same file named twice.
- **Files are lines with a flag.** A line is its text and whether a line feed ends it; a carriage return stays in the text. A file must be UTF-8 (as `replace_in_file` has it) and at most 1 MiB after the patch. Lines cannot be put after a last line that has no line break.
- **A write that fails puts the files back.** `apply` writes the files one after the other; if one write fails, the files written before it (and the half-written one) are written back from what was read, or removed if they were new, and the problem says whether that worked. The tests inject the failures through the `Files` trait.
- **Messages are written for the model.** A hunk that does not fit says the nearest place in the file, how many of its lines agree there, and the first line where it does not: the line the hunk expects and the line the file has, with a note where they differ only in spaces, tabs or a carriage return, or in the line break at the end. A patch that is not a patch (`parse` fails) is `InvalidArguments` with the line number and a picture of a patch; one that does not apply is `Failed`.
- `Workspace::remove_file` (`docs/midman-sandbox.md`) was added for this: it removes a regular file, never follows a link, and removes the directories that this leaves empty, as `git apply` does.

**Benchmarks:** None; a patch is text of up to 256 KiB and a file of up to 1 MiB, and the search for a hunk is a scan.

**Tests:** 44 unit tests in the file (the parts of a patch; the git header lines; made and removed files; the marker for a missing line break; the refusals of text that is not a patch, each with its line number and message; the placement rules one by one with a file in memory: the forward-first order, line 1 and the end, zero context, a hunk out of order and one that touches the one before; the messages; all or nothing; a failed write and a rollback that fails too; the size limit exact; a line number far past the end), the 10 tests of `tests/patch.rs` and the 3 of `tests/patch_git.rs`.

**Tests (mutation):** 46 changes to this file and to `Workspace::remove_file`, one at a time, each followed by the unit tests, the tool tests, the comparison with git (120 cases) and the workspace tests. 38 were caught. 8 survived, and each was a real gap: the clamp of the expected line to the length of the file (without it a header with a huge line number makes the search walk to it: a test runs the search in a thread and gives it 5 seconds), the guard on insertions with no context when `zero_context` is set, the order check off by one line, the exact match of a last line at the end of the file, the choice of the nearest place in a message, `same_but_space` on equal texts, the `zero_context` parameter of the tool, and the kind check of `remove_file` for something that is neither a file nor a directory (a FIFO). A test was added for each and the 8 were run again: **all 46 changes are caught** (none was equivalent).

### `terminal.rs`
**What it does:** `Turn` (command, output, exit status), `Turn::from_outcome`, `Turn::render` and `render_session`: `<|command|>` the command `<|output|>` what it printed `<|exit_status|>` the status, turns one after the other with nothing between them.

**Decisions:** The three markers are the special tokens approved for terminal sessions; a test compares the text of the constants with the tokenizer's and encodes a rendered session, which gives exactly one special token for each marker in the order of the session. A command that was ended by a signal has the status a shell reports for it (128 plus the signal), a timeout has 124 (as `timeout` says), an output flood 141, and a refused command -1. The output of a turn is standard output and then standard error: the order in which they were written is not known. Read as plain text, as the training data is, the markers are text and not special, so a command that happens to contain the text `<|output|>` cannot confuse a session that is read as plain text; where a session is read with the special tokens recognized, that is the caller's to avoid.

**Tests:** Two unit tests for the format, two for the statuses and the order of the output, and the three tests of `tests/terminal.rs` (the constants against the tokenizer's, a rendered session encoded with the markers recognized and as plain text, and a session made by the sandbox itself: success, a failing command, a timeout, a kill and a refusal).

### `tests/common/mod.rs`
**What it does:** A rig (a sandbox, a workspace and a registry with the built-in tools), `call` and `shell` for calling a tool with arguments given as pairs, and helpers for values and for a directory of the test's own.

### `tests/tools.rs`
**What it does:** The built-in tools called through the registry with a real sandbox, 22 tests: the shell (the status and both streams; a failing command is a result, not a failure of the tool; files stay between calls and variables and the directory do not; the command is one argument and nothing is interpolated; the shell can be chosen and is bash by default; the limits end a command and the result says which; a shell the policy does not allow is refused); `read_file` (numbering, parts, a start past the end; empty, binary, missing, a directory, over 1 MiB, unsafe paths; links that a command made are not followed); `write_file` (creating, replacing, directories, quotes and unicode through JSON; links, unsafe paths, a directory, a file where a directory is needed, content over 1 MiB); `list_dir` (sorting, kinds, sizes, the default path, more than 500); `replace_in_file` (one match with the line, several lines, deleting; none, several, the same, whitespace, overlapping matches, binary, missing, empty `old`, an unsafe path); the checking of arguments and the replies; the prompt; a big result cut in the middle with its end kept; the records; and a small job from start to finish with only the tools (write a script, run it, read it, fix it with `replace_in_file`, run it again).

### `tests/bubblewrap.rs`
**What it does:** The tools with the bubblewrap backend, 4 tests, which need `bwrap` and say "skipped" where it is missing unless `MIDMAN_REQUIRE_BWRAP` is set: the file tools and the shell see the same directory, which is `/work` inside; the shell cannot see a host file, `/home`, `/root`, `/etc` or `/var`, does not get a variable of the supervisor, and cannot reach a listener of the host; a link made by the shell does not lead any of five tool calls out of the workspace; the limits hold.

### `tests/terminal.rs`
**What it does:** The terminal text against the tokenizer: see `terminal.rs`.

### `tests/patch.rs`
**What it does:** The tool `apply_patch` called through the registry with a real sandbox and workspace, 10 tests: a patch on a file a command wrote, and the command sees the change; `check_only`; a patch that does not fit changes nothing (even the file that would have applied) and says where; text that is not a patch is `InvalidArguments` with a picture of a patch, and the arguments are checked first (empty, too long, a wrong type, an unknown parameter); files made in new directories and removed with the directories they leave empty; paths above the workspace, absolute paths and paths through a link a command left (a file, a directory, a file made through a link, a link removed) are refused and the host files are untouched; a file that is not text and a directory; a job from a broken script to a fix to a passing run; the tool in the prompt and its calls in the records; `zero_context`.

### `tests/patch_git.rs`
**What it does:** The tool against `git apply` on patches that `git diff` writes, 3 tests. The first makes one to three files per case (some in a directory) with lines from a small vocabulary that repeats (so places are ambiguous), carriage returns, empty lines and a last line without a line break; changes them; takes the patch from `git diff` with 0 to 5 lines of context; and applies it with both programs to the old files, to changed versions of them (twice) and to the new files (where it is already applied). They must agree on whether it applies and on every byte of the result; the tool may refuse where git applies only with one of the three messages of the section `patch.rs`, and is counted for it. The patch applied to the old files must give the new ones. The second makes and removes files (empty ones too) and applies the patch where the file is absent, present or different; the third reads a patch made with `--no-prefix` as `git apply -p0` does. `MIDMAN_GIT_CASES` (150) and `MIDMAN_GIT_SEED` set the size and the seed; where `git` is missing the tests say \"skipped\", unless `MIDMAN_REQUIRE_GIT` is set.

## CI and Workflows
`ci.yml` and `benchmarks.yml` list `midman-tools` in their package choice. The plain-backend tests need only what Ubuntu has; the bubblewrap tests skip where `bwrap` is missing (see `sandbox.yml`); the tests against `git apply` need `git`, which the runners have.

## Mutation testing
Changes to the source, one at a time, each followed by the whole suite (a list of exact old and new texts, the file restored after, a run that still passes counted as a survivor; the baseline passed first). 69 were listed: `json.rs` 17 (the depth limit for arrays and for objects, a repeated key, a leading zero, a bare decimal point, an empty exponent, the lone surrogate, the way a pair is combined, one control character, carriage return as whitespace, integers read as floats, a number out of range, whole floats written without `.0`, `\\b`, a space written as an escape, text after the value, array nesting unlimited), `schema.rs` 20 (every bound of integers, numbers and strings, a fraction or a huge float taken for an integer, unknown parameters, `null`, a missing required parameter, bad names, a name twice, a bad default, an underscore to start a name, a name one byte too long, how much of a string is quoted, the style of an array path, `additionalProperties`, `minLength`, a string for a boolean), `registry.rs` 11 (a tool twice, the two thirds, the reserve for the marker, a text of exactly the limit, the smallest limit, a tail inside a character, a panicking tool, a member that is no part of a call, missing arguments, the minimum result size, and one control that changes nothing), `builtin.rs` 15 (the default shell, the edges of the signal hint at 128, 129 and 192, a signal name, a line too many, the last line alone, a footer when nothing is left, a replaced file reported as created, the list limit, the file size limit, a text that is not found, two matches, the line of an edit, an edit that changes nothing, a binary file edited as text) and `terminal.rs` 6 (the statuses of a signal, a timeout, an output flood and a refusal, standard error left out, the order of the parts).

Of the 69: one is the control, which passes as it must; one is equivalent (a fallback to `bash` in the shell tool that the default in its schema makes unreachable); and 67 changes were real. The first run caught 57 and the runner then stopped at the 63rd change, which left one file changed; it was restored from a copy and every file compared. The rest were run again after the tests were put right: a huge float accepted as an integer (a test added), a change that did not compile and one whose target text did not match (both rewritten), and the changes that had not run. One change was added (the default shell in the schema). **All 68 real changes were caught.** Before the run, reading the list showed five behaviours that no test could fail for (control characters other than newline and tab in a string, the default shell, the exact edges of the signal hint, the names of signals, the status of an output flood); they were tested first.

## What is not verified
- Nothing of this crate has run on a GitHub runner. The sandbox it stands on has (`docs/midman-sandbox.md`).
- `apply_patch` was compared with the `git` of the machine it was written on (2.43); a runner has a newer one. The placement rules of `git apply` were read from its behavior, by experiment, and not from its source.
- No model has written a patch. Whether a small model can count the lines of a hunk header, which this tool requires, is not known; the messages say the counts to use.
- No model has called these tools. The format of a call, and how a model is taught to write one, is not decided.
- The text of the tool descriptions and of the replies was written to be clear to a reader; whether a small model reads them well is not known.

## Fixes and Problems

### `schema.rs`
- **An array with too many items hid its bad items (found by a test whose expectation was right).** The check of the length returned before the items were looked at. Both are reported now.
- **A float too big for an integer was accepted by a wide range (found by mutation testing).** `1e30` saturates to the largest `i64`. It has its own check now.

### `patch.rs`
- **The first version had a way out that git does not (found by the differential test).** A hunk that starts at line 1 and was not at the start of the file was tried again anywhere, and so was one with no context after it. Git does neither: those two rules are hard. A hunk with no context at all, as a small file produces, was applied where git refused it. The way out was removed and the message that replaces it says which rule the hunk hit.
- **The search began at the wrong line for a deletion (found by reading git's behavior).** Git starts at `new_start`, not at `old_start`; they differ by one for a hunk that only removes lines. The tool starts where git starts.
- **Hunks were held in order by shrinking the search, which made the result differ from git (found by the test).** A second hunk that git placed before the first was moved after it. The search is now git's, and the order is checked afterwards and refused with a message.
- **Git puts an insertion with no context at the end of the file whatever its header says (found by probing).** `-U0` patches applied without `--unidiff-zero` insert at the end. That is refused here unless the header says the end.
- **Git matches a last line without a line break against the start of a longer line (found by the differential test, three disagreements in 1,000 cases).** It compares bytes. The tool reproduces the place and refuses, so the two never apply different things. The rule is in the section above.
- **A test of the first message of an unreachable branch.** The message for a hunk whose lines are only above the end of the previous hunk could not be produced by the search; the order check made it reachable and it has a test.

### `registry.rs`
- A test expected the wrong record for a call that was not valid JSON; the call is `(unreadable)`. The test was wrong, the code was not.

### `tests/tools.rs`
- **A test wrote a file at the root of the machine.** It ran `cd /; echo data > note.txt` in that order, as root, with the plain backend, which is not an isolation boundary, so `/note.txt` was written on the host. The order was wrong in the test, and the file was removed. It is the sandbox crate's own point made by accident: the plain backend is for code that is trusted, and a test is such code only if it is read twice.

### `Cargo.toml`
- `Cargo.lock` was rewritten as version 4 by Cargo 1.91 once more, and put back to 3.

### Open
- An agent loop (`midman-agent`) and a format for asking a model to call a tool.
- A search tool; `grep` and `git` through the shell do for now. The patch tool is done (`patch.rs`); an eval harness that scores a run by exit status is next.
- A patch format that does not need line counts (the anchor operations of `mdix-scaffold`'s `lib_patch.py`, or search and replace blocks) if a small model cannot write hunk headers.
- Nested parameters, if a tool ever needs them.
- A per-call time limit (the limit is the sandbox's, the same for every call).
