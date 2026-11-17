# midman-sandbox

## Overview
Runs one command at a time under supervision: a policy says what may run, limits say how much it may use, and the result says how it ended, what it wrote and what the supervisor did. There are two backends:

- `Backend::Plain` supervises an ordinary child process: a cleared environment, a scratch directory as its working directory, resource limits, a time limit, a cap on output, and the end of the whole process group when it is done. **It is not an isolation boundary.** The command can read and write anything the user running it can and can use the network. It is for code that is not hostile, on a machine that can be thrown away, such as a CI runner.
- `Backend::Bubblewrap` runs the command inside `bwrap` with a minimal root, namespaces of its own, no network unless the policy allows it, and no capabilities. This one is an isolation layer where the kernel allows it, and the tests below show what it does and does not let through.

Status: working on Linux. Tested in this repository's development environment (root, kernel 6.18, bubblewrap 0.9.0, dash) and on a GitHub runner (the first run of `sandbox.yml`: an ordinary user, Ubuntu 26.04.1, kernel 7.0.0-1019-azure, bubblewrap 0.11.1 installed by the workflow). On the runner the first try of a sandbox worked without lifting any restriction, and all 92 tests passed with bubblewrap required (49 unit, 16 bubblewrap, 26 plain-backend, 1 doctest), so the isolation tests ran there and did not skip. That was the first version of the crate; the version with `Workspace` and `remove_file` has 116 tests here (66 unit, 31 plain-backend, 18 bubblewrap, 1 doctest) and has not run on a runner yet.

What each backend gives (the right column is what the tests in `tests/bubblewrap.rs` check against the real kernel):

| Concern | Plain | Bubblewrap |
|---|---|---|
| A command that runs too long | wall-clock limit, the process group killed | same, and the namespace goes down with it |
| CPU, memory (address space), file size, open files, core files | `prlimit` | same |
| Output without end | cut at the limit, the command killed, the result says so | same |
| Secrets in the supervisor's environment (a token) | not passed on: the environment is cleared | same |
| Processes left running in the background | the process group is killed | killed with the namespace, also those that left the group |
| Processes that leave the group (a session of their own) | **not killed**; the supervisor stops waiting for their output after half a second and says so | killed |
| Writing outside the scratch directory | **not prevented** | prevented: `/usr` is read-only, the root is read-only, only `/work` and a private `/tmp` of a set size are writable |
| Reading host files | **not prevented** | prevented: only `/usr` and what the policy lists are visible |
| The network | **not prevented** | denied by default (a loopback interface of its own); allowed only by the policy |
| Seeing or signalling other processes | **not prevented** | prevented: a process namespace of its own |
| Privileges | those of the user | all capabilities dropped |
| A kernel vulnerability | no | no: the kernel is shared |

What this crate does not do: it has no `seccomp` filter, no `cgroup` limits (so a fork bomb or a total memory limit for the whole tree is not handled: the limits are per process), no limit on the number of processes, and it does not collect files the command wrote (reading them back safely needs more care than a first version should take: a command can leave a link in its scratch directory that points at a file of the host). A command's results are what it printed and its exit status.

Limits and requirements:
- Linux. It uses `/proc`, `prlimit` (util-linux) at `/usr/bin/prlimit` and `bwrap` at `/usr/bin/bwrap` (the Debian and Ubuntu places; `Sandbox::with_tools` changes them), and `/bin/sh` for `kill`. On macOS it compiles and `Sandbox::new` refuses with the reason. On Windows it does not compile.
- `Sandbox::new` runs `/usr/bin/true` through the whole mechanism, the limits and bubblewrap included, and refuses the sandbox with what the tool said if that fails. A sandbox that cannot do what it was asked is an error when it is made, never a command that runs without it.
- The plain backend cannot deny the network and says so: `Sandbox::new` with `Network::Denied` and `Backend::Plain` is an error.

## Modules

### `lib.rs`
**What it does:** Crate root. Declares the modules and re-exports `Policy`, `Network`, `Backend`, `Limits`, `Sandbox`, `Spec`, `Outcome`, `Finish`, `Stream`, `Event`, `EventKind`, `Workspace`, `Entry` and `EntryKind`. Its documentation has a doctest that runs `echo` through the plain backend with an argument that looks like a command substitution and checks that it is printed as text.

### `policy.rs`
**What it does:** `Policy` (the programs that may run, `Network`, host paths shown read-only inside bubblewrap), `Network` (`Allowed`, `Denied`) and `Backend` (`Plain`, `Bubblewrap`). `check(policy, spec)` returns the reason a command is refused, or nothing.

**Decisions:**
- A program is allowed only by exact match with an entry of the list (`sh` does not allow `/bin/sh`, `./sh` or `shh`), and an empty list allows nothing. Programs given by a path are allowed by listing that path.
- Every piece of the spec that reaches a command line, an environment or the file system is checked before anything is created: a NUL byte in the program, an argument, a variable name or value; a variable name that is empty or has `=`; a file path that is empty, absolute, has `..`, or names no file (`.`); a read-only path that is not absolute. Characters that mean something to a shell mean nothing here: there is no shell, the program and the arguments are separate words.
- The checks for a file path overlap (an absolute path also has a root component, an empty path has no components). The reason each gives is tested, because a test of the verdict alone does not notice one of them being removed.
- A refused command is not an error of `run` but an `Outcome` with `Finish::Denied(reason)` and an event, so a program that runs many commands handles it like any result. Nothing is created or started for it.

**Tests:** Ten: the exact match (seven near misses), an empty list, programs given by a path, the empty name and NUL even when listed, NUL in an argument and that shell characters are only text, variable names and values (six cases), file paths (twelve cases) and the reason each rule gives (seven), read-only paths, and the defaults.

### `limits.rs`
**What it does:** `Limits`: `wall_time`, `cpu_seconds`, `memory_bytes`, `file_bytes`, `open_files`, `tmp_bytes` and `max_output_bytes`. `prlimit_args` turns the process limits into `prlimit` options.

**Decisions:**
- The limits are set with `prlimit`, not with a shell script and `ulimit`. `dash` and `bash` disagree about the unit of `ulimit -f` (blocks of 512 or of 1024 bytes), and a script would have to carry the program and its arguments, which is how a command line becomes an injection. With `prlimit` every number is in bytes or seconds and the command stays a list of words. `--core=0` is always set.
- Every value is a number, so no text can reach the command line through a limit. Zero is a limit, not "unset".
- Defaults: 10 seconds of wall time, 10 of CPU, 64 MiB of file size, 256 open files, 64 MiB of private `/tmp`, 1 MiB of output per stream, no memory limit (programs that reserve address space they do not use, such as `rustc`, need a generous one or none).
- `tmp_bytes` is the size of the private `/tmp` of a bubblewrap sandbox. It is in memory, so without a limit a command could fill half of the machine with files.

**Tests:** Four: no limits still forbids core files, each limit becomes one option in a fixed order (and `tmp_bytes` is not one), zero is a limit, the defaults.

### `audit.rs`
**What it does:** `Finish` (`Exited`, `Signaled`, `TimedOut`, `OutputLimit(stream)`, `Denied(reason)`), `Event` (a time since the call began and a kind), `EventKind` (`Denied`, `ScratchCreated`, `WorkspaceUsed`, `Spawned`, `OutputLimit`, `TimedOut`, `GroupKilled`, `KillFailed`, `StreamStillOpen`, `Ended`, `ScratchRemoved`) and `Stream`.

**Decisions:** The events are the record of what the supervisor did, in order. Two of them say that something is wrong without stopping the command: `KillFailed` (the kill of the process group failed, with what the shell said) and `StreamStillOpen` (a process outside the group still holds a stream open). A bubblewrap sandbox reports a command that a signal ended as an exit status of 128 plus the signal, or as the signal; `Finish::Signaled` is what the plain backend gives.

### `scratch.rs`
**What it does:** `Scratch`: a new directory `<root>/midman-sandbox-<pid>-<count>-<nanoseconds>` with mode 0700, files written into it, and removal with everything in it.

**Decisions:** The name cannot exist already (`create` fails if it does and a new name is made, up to 16 times), so two sandboxes at once, in one process or several, never share a directory. Removal does not follow links, so a link that the command left in the directory cannot make the supervisor delete something outside it. The files of the spec are written before the command starts, into a directory that is new, by paths checked by the policy, so no path leads through a link the command made.

**Tests:** Eight: new, private and named for the process; 200 in a row never collide; a missing root is an error; the drop removes everything; `remove` at once and twice; removal does not follow a link out; files with their directories; a file where a directory is needed.

### `workspace.rs`
**What it does:** `Workspace`: a private directory (mode 0700, in a new directory under a root you give) that stays between commands and is removed with everything in it when dropped. `write_file(relative, data)` makes the directories and replaces a regular file; `read_file(relative, max_bytes)`; `list(relative, max_entries)` returns the entries sorted by name with their kinds and the sizes of files and whether there were more; `kind(relative)` says what a path is or that it is not there; `remove_file(relative)` removes a regular file and then the directories that this leaves empty (never the workspace itself). `Sandbox::run_in(&spec, &workspace)` runs a command in it.

**Decisions:**
- **No operation follows a link.** A command that ran in the workspace can have left a symbolic link in it that points at a file or a directory of the host, and the supervisor reads and writes the workspace from outside the sandbox: a read through the link would hand a host file to whoever asked, and a write would change it. Every part of a path that exists is looked at with `symlink_metadata`, and a path that passes through a link is refused, as is a last part that is one (only `kind`, which reports what a path is, accepts a link as the last part and says it is a link). Links to a file, to a directory, dangling, to a file inside the workspace, at the end of a path and deep inside it are all tested.
- Paths are checked first as the policy checks them (relative, no `..`, no NUL), and `""` and `"."` are the workspace itself.
- The check and the use are two steps, which is sound only while nothing else changes the workspace in between. Run one command at a time in a workspace and do not use its operations while one runs. A hard link cannot be made to a host file from inside bubblewrap, which does not show the host; under the plain backend, which is not a boundary, a command could read the file itself.
- Directories made for a file are mode 0700. A failed read or listing makes no directory.
- **`remove_file`** (added for `apply_patch`, which removes files) refuses a path through a link like every other operation, removes only a regular file (a directory, a link, a FIFO and a missing path are errors), and prunes the directories above the file that are left empty, as `git apply` does, stopping at the first that holds something. The pruning uses `remove_dir`, which fails on a directory that is not empty, so it cannot remove anything but an empty directory, and the workspace itself is never removed.
- `read_file` has a size limit that the caller sets and the message says how big the file is. A name that is not UTF-8 is listed with a replacement character.
- `Sandbox::run_in` is `run` with the workspace in place of a scratch directory: the files of the spec are written into it by the checked operations (a file whose path passes through a link that an earlier command made is an `Err`, and nothing is written outside), the working directory is the workspace (`/work` inside bubblewrap), the event is `WorkspaceUsed` and nothing is created or removed. A command the policy refuses writes none of its files.

**Tests:** Seventeen unit tests in the file: new, private and removed; files written, read and replaced (a shorter write leaves nothing of the old file); the size limit exact; paths that leave the workspace; a link to a host file never followed (read, write, kind); a link to a host directory never followed (read, write, list, and deeper down); a dangling link and a link to a file inside; directories and special files; `kind` for files, directories, links, nothing and a path through a link; listings (sorted, typed, sized, cut with a flag, exact); a name that is not UTF-8; a failed read makes no directory; directories are private; the workspace itself is not a file and says so; a file removed with the directories it leaves empty and not those that still hold something, nor the workspace; `remove_file` refusing a directory, a link (and one that leads to a host file, which survives), a missing path, a path above the workspace and a FIFO. And in the integration tests: a workspace keeps what commands write and is not removed, the files of a spec go in and stay, two workspaces share nothing, a link left by a command is not followed by the supervisor (read, write, list and the files of the next command; plain backend), a refused command changes nothing, and under bubblewrap the workspace is `/work` and keeps what is written and a link made inside the sandbox does not lead the supervisor out.

**Tests (mutation):** 20 changes to the new code, one at a time: the empty path, links followed, a link in the middle of a path, a file used as a directory, a read that makes directories, directories readable by others, writing over a directory, a file of exactly the limit, a directory read as a file, a listing not sorted, more reported at exactly the limit, directories with sizes, the kinds swapped, a missing directory an error for `kind`, the workspace written as a file, a file listed as a directory, the event, the files of the spec, a refused file ignored, and a scratch directory not removed. 18 were caught at once; one target did not match after formatting, and one survived because a link in the middle of a path is also refused further down as "not a directory", so only the message differed. The test now asserts the message. Both were run again and caught: **all 20.** `remove_file` has 3 more changes in the mutation run of `docs/midman-tools.md` (the workspace removed with its empty directories, no pruning, the kind check): all caught, the kind check only after a test with a FIFO was added.

### `command.rs`
**What it does:** Pure functions that build the command lines and the environment: `effective_env`, `plain_command` and `bwrap_command`. Nothing here starts a process, so every flag is tested without one.

**Decisions:**
- The environment of the command is `PATH`, `HOME` and `TMPDIR` (the scratch directory for the plain backend, `/work` and `/tmp` inside bubblewrap) plus the spec's own variables. Nothing is taken from the supervisor's environment.
- The bubblewrap command builds the root from nothing: all namespaces new (`--unshare-all`, with `--share-net` only when the policy allows the network), `--die-with-parent`, `--new-session` (no terminal to inject input into), `--cap-drop ALL`, `/usr` read-only with `/bin`, `/sbin`, `/lib` and `/lib64` as links into it, `/proc`, `/dev`, a private `/tmp` of the set size, the policy's read-only paths, the scratch directory writable at `/work` (the working directory), the root made read-only, the environment cleared and set from the list.
- **The order of the mounts matters** and is tested: a later mount covers an earlier one at the same place. `/tmp` comes before the read-only paths (one under `/tmp` would be hidden by it), and the root is made read-only after every mount.
- The program is run as `prlimit <limits> -- <program> <args>` inside, so a program whose name looks like an option stays after the separator.

**Tests:** Twelve: the environment (defaults, bubblewrap paths, overrides), the plain command, a program that looks like an option, the minimal root and every namespace and flag, the network after `--unshare-all`, read-only paths bound at their own place, the size of `/tmp` set before it is made, the order of the mounts, the environment as sorted `--setenv` pairs, and the command after the last separator.

### `run.rs`
**What it does:** `Sandbox::new(policy, limits, backend)` (checks and probes), `with_scratch_root`, `with_tools`, and `run(&Spec) -> Outcome`. A `Spec` has the program, its arguments, extra environment, standard input and files to put in the scratch directory. An `Outcome` has the `Finish`, standard output and error (each cut at the limit), the time and the events. A sandbox holds no state of a run, so one serves any number of commands, at the same time too.

**Decisions:**
- **The process group is killed at the end of every run**, not only on a timeout, because a command can end with a background job running. The command is started as the leader of its own group, and the whole group is killed with `kill -s KILL -- -PID` through `/bin/sh`.
- **The end of the process is detected without letting go of its process id**: a process that has ended but has not been waited for is a zombie and still owns its id, so the group can be killed by that id with no chance that the id has meanwhile gone to another process. This reads `/proc/<pid>/stat`; where `/proc` cannot be read it falls back to `try_wait`.
- **The readers of the output are not joined.** A process outside the group (one that made a session of its own with `setsid`) keeps the pipes it inherited open for as long as it likes, and a supervisor that waited for their end would wait with it, past the wall-clock limit. The readers write into a shared buffer; after the process and its group are gone the supervisor waits up to half a second for the streams to close, takes what was read and says `StreamStillOpen` if they did not.
- Output is capped per stream. A command that writes more is killed and the result says `OutputLimit(stream)`. Exactly the limit is not over. If a command wrote too much and ended at once, the supervisor can see it end before its reader has counted the bytes; that is checked again after the streams close, so output is never cut without the result saying so.
- Standard input is written by a thread of its own, so a command that does not read it cannot stall the supervisor.
- A command that cannot be started, or a scratch directory that cannot be made, is an `Err`: it says that the machine is not as expected, not what the command did. A command that fails to start because the program does not exist is a failed command (exit status 127 from `prlimit`, with its message on standard error).

**Tests:** Fifteen unit tests in the file: the reader (up to the cap, one byte past it, reading on past the cap so the command is never stuck, a zero cap, adding up across reads, a failing stream), the state letter of `/proc/<pid>/stat`, a running process and a missing one, the end of a process found without `/proc`, a zombie that still owns its id and is gone after the wait, a group that does not exist (the error says something), a real group killed, the verdict (what the supervisor did first, then output found over the limit late, standard output before standard error, then the exit status), when a late overflow is recorded, and exit codes against signals.

**Tests (mutation):** Changes to the source, one at a time, each followed by the whole suite (a list of exact old and new texts, the file restored after, a run that still passes counted as a survivor; the baseline passed first, and the output went to a file because a leaked process had once held the pipe of the harness open). Three runs, 60, 30 and 5 changes. The first covered `policy.rs` 10, `limits.rs` 4, `command.rs` 18 (every isolation flag: the network, the capabilities, the new session, the root made read-only, the environment cleared, `/usr` read-only, the links, the size of `/tmp`, the order of `--setenv`, the read-only paths, the scratch directory writable), `scratch.rs` 4 and `run.rs` 24 (zero time, the network claim of the plain backend, the probe, the process group, the working directory, the environment, each stream's flood check, the deadline doubled, the kill of the leader only, the cap off by one, more than the cap kept, the `/proc` fallback, the zombie, the exit code, the events, the files). It caught 56; two targets matched nothing after formatting and were fixed, and two survived: the test of the default `PATH` compared it with the constant it was meant to check (it now compares the literal), and the late check of output over the limit, which a repeated real command could not reach. The second run repeated everything in `run.rs` after the verdict was made a pure function and added the changes to it: 29 of 30 caught. The third tested the function that decides what to record: 3 of 5 caught. **Two changes are known to survive**, both lines of glue in `supervise`: the call that passes whether the supervisor ended the run to `late_output_limit`, and the line that records the event. The decisions themselves are tested; reaching the glue needs a command that ends before its reader has counted its output, an order of events that cannot be forced from outside.

### `tests/common/mod.rs`
**What it does:** Helpers for the tests that run real processes: a plain sandbox, a scratch root of the test's own, `alive`, `is_dead` and `gone` (which wait up to two seconds, because a killed process, and one in a namespace that the kernel is taking down, takes a moment to die), `processes_with` (searches `/proc/*/cmdline`, so it also sees the processes of a pid namespace under their host ids), and a spec for `sh -c`.

### `tests/run.rs`
**What it does:** The plain backend with real processes, 31 tests (the last five are the workspace tests described under `workspace.rs`): arguments are passed as they are (`$(touch pwned)`, backticks, `;`, `*` and options are only text); exit codes and the two streams; standard input of 1 MiB, and 4 MiB to a command that never reads it; the environment is cleared (a variable of the test process does not reach the command; the spec's variables and `PATH` win); the scratch directory is the working directory, is removed, and is named under the root; the events of an ordinary run in order with rising times and the process reaped (no zombie); files are there at the start; refused commands start nothing and create nothing (an unlisted program, a path that would leave the scratch directory, NUL, a bad variable name); a timeout kills the command and the background job it started, and the events say so; a timeout comes on time (1 s limit, between 1.0 and 1.9 s); a job left in the background is killed at the end of the command and does not hold up the result; six sleeping children are all gone after a timeout; a flood on either stream is cut at the limit and the command killed; the limit exactly is fine and one byte more is not; output over the limit is reported when the command ends at once (40 rounds); the CPU limit ends a busy loop; the file size limit ends a command that writes too much (SIGXFSZ) and not one that stays under it; the memory limit stops a command that takes 100 MiB and does not stop it without the limit; a missing program is a failed command that says so; bytes that are not text come back exactly; twelve commands at once share nothing (twelve scratch directories); a process that leaves the group cannot hold up the result, and a timeout still returns on time with one (both on a watchdog thread, so a supervisor that does not return fails the test instead of stopping the run); nothing is reported open when every process is in the group; a sandbox that cannot do what was asked is refused when it is made (zero time, the network denied with the plain backend, missing or failing helper programs, a missing scratch root); the sandbox reports what it was made with.

### `tests/bubblewrap.rs`
**What it does:** The bubblewrap backend with the real kernel, 18 tests (the last two are the workspace tests described under `workspace.rs`). They need `bwrap` and permission to make namespaces. Where that is missing they say "skipped" on standard error and pass, unless `MIDMAN_REQUIRE_BWRAP` is set, in which case they fail with the reason; a run that is meant to prove the isolation sets it. The tests: the root of the sandbox holds exactly `bin dev lib lib64 proc sbin tmp usr work`, the working directory is `/work` and `HOME` and `TMPDIR` are the sandbox's; a file of the host at its host path is not there and neither are `/home`, `/root`, `/etc`, `/var`, `/opt` and `/mnt`; `/usr` and the root cannot be written and `/work` and `/tmp` can; the private `/tmp` has the size it was given (a 4 MiB file does not fit in 1 MiB; 512 KiB does; `df` says 1024 K); files given to the command are in `/work`, and the scratch directory and a marker written to the sandbox's `/tmp` do not remain on the host; the environment is exactly the one given and a variable of the test process does not reach it; a listener of the host cannot be reached with the network denied and can be with it allowed, and a denied sandbox has one network interface, the loopback; the process namespace shows at most a few processes, not the test's own, and no capability (`CapEff` is zero); a timeout ends every process in the namespace; a job left in the background dies with the command; a process that leaves the group with `setsid` still dies with the namespace; read-only paths are visible and cannot be written, and one that does not exist is skipped; the limits, the output cap and exit codes work through bubblewrap; a path of the host cannot be read through the name of the scratch directory; a sandbox whose `bwrap` is missing or fails is refused; the process that was started is waited for, so no zombie is left.

## CI and Workflows
`ci.yml` and `benchmarks.yml` list `midman-sandbox` in their package choice. `sandbox.yml` is the workflow for learning whether the bubblewrap backend works on a runner: it installs `bubblewrap`, tries a sandbox, lifts the user-namespace restriction if asked, and runs these tests with bubblewrap required (see `docs/ci-and-workflows.md`). Its first run passed everything (see Status). On `ubuntu-latest` in `ci.yml` the plain-backend tests run (they need `/usr/bin/prlimit`, `/bin/sh`, `dash` or `bash`, `head`, `dd`, `tr`, `yes`, `env`, `setsid`, all of Ubuntu's base) and the bubblewrap tests skip with a message, because `bwrap` is not installed there. What `sandbox.yml` showed is that `sudo apt-get install bubblewrap` before the tests is enough for an ordinary user on a current runner; `ci.yml` has not been changed to do it.

## What is not verified
- The first run on a GitHub runner passed everything. It does not show other runner images, and it does not explain why an ordinary user could make a user namespace with `kernel.apparmor_restrict_unprivileged_userns` at 1 (the workflow's `sysctl` step was not needed and so has never run). That was not investigated.
- In the development environment the user is root; the runner is the ordinary-user case.
- The isolation was tested against what a command can do, not against an adversary: there is no `seccomp` filter, the kernel is shared and `/usr` is visible.
- The behaviour of a killed process in the pid namespace is tested for what is observable (it is gone within two seconds, not at once).

## Fixes and Problems

### `run.rs`
- **The group kill did not work (found by tests that hung).** The first form was `kill -KILL -- -PID`, which `dash` refuses ("Illegal number"), and the error was thrown away (`2>/dev/null`), so every timeout waited for the command to end by itself. It is `kill -s KILL -- -PID` now, and the error is no longer thrown away: a failed kill is an event (`KillFailed`) and the direct child is killed instead. Lesson kept in the code's comment: a supervisor that hides the failure of its own kill is worse than none.
- **A process that left the group held the supervisor (found by reading why a mutation run timed out).** The readers were scoped threads that had to be joined, so a process with a session of its own that held the pipes kept `run` from returning for as long as it lived. The readers are detached now, with a half-second wait for the streams to close and an event when they do not.
- **Output over the limit could be reported as a normal exit (found by a parallel run).** A command that wrote 1000 bytes into a limit of 999 and ended at once could be seen to end before its reader counted them. The flag is checked again after the streams close; a test repeats it 40 times.
- **The id of a reaped process could be reused (found by thinking about the kill).** Killing the group by the id after `try_wait` has reaped the leader leaves a moment in which the id could belong to another process. The end of the process is now read from `/proc` as a zombie, which still owns its id, and the group is killed before the process is waited for.
- **The unit tests started shells that held the test run's output open (found when `cargo test | grep` never returned).** A shell spawned with the test's own standard streams and killed without its `sleep` child kept them open for 11 hours. They use null streams and `exec`.
- **Name clash.** `Result` in this file is the foundation's one-parameter alias; the function that returns a string error uses `std::result::Result`.

### `command.rs`
- **The root of the sandbox was writable (found by a test).** bubblewrap's root is a tmpfs; writes to it reach no file of the host, but they used memory. `--remount-ro /` after the mounts closes it.
- **A read-only path under `/tmp` was invisible (found by a test).** The `/tmp` tmpfs was mounted after the read-only binds and hid them. It is mounted before, and the order is tested.
- **`/tmp` had no size (found by thinking about what a command can fill).** `--size` sets it; `Limits::tmp_bytes` is the knob and 64 MiB the default.

### `workspace.rs`
- **`kind` refused a link as the last part (found by two tests).** `resolve` refused every link, but `kind` is the operation that is meant to report what a path is, including that it is a link. A flag lets only `kind` accept a link as the last part; every other operation still refuses it.
- **A link in the middle of a path was refused for the wrong reason (found by mutation testing).** With the guard weakened, the check further down ("not a directory") still refused it, so the verdict was the same and only the message differed. The test asserts the message.
- **Mutated runs wrote into the crate directory (found when files appeared there).** A change that removed the working directory made test commands write `big`, `made.txt`, `mine`, `small` and `sub/` into the crate; they were removed, and the test that catches that change is the one that checks where a command works.

### `policy.rs`
- **Two checks could be removed without a test noticing (found by mutation testing).** An absolute path and an empty path are also refused by the component check below them, so removing the first checks left every verdict the same. The test now asserts the reason of each rule.

### `Cargo.toml` and tests
- `Cargo.lock` was rewritten as version 4 by Cargo 1.91 once more; line 3 was put back to 3.
- Clippy `unnecessary_map_or` in a test, and one `Result` alias clash, on the first lint.

### Open
- A workspace has no size limit: a file is limited in size (`file_bytes`) and the private `/tmp` of bubblewrap has a size, but the number of files in a workspace is not limited.
- No cgroups: a fork bomb or a total memory limit for the whole tree is not handled; the wall-clock limit and the group kill end it, but not before it has run.
- No `seccomp` filter. The plan for a filter follows the Codex CLI (`codex-rs`).
- The processes of the plain backend that leave their group are not ended; use bubblewrap for code that might.
- `midman-tools` (the commands an agent may run, on top of this) is not built.
