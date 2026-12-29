# midman-tpu

## Overview
The TPU probe: a small program that loads a PJRT plugin (`libtpu.so` on a TPU), compiles matrix products of the model's sizes written in StableHLO, runs them on the first device and reports the billions of operations a second, checking the numbers. It exists to decide, with measurements, whether a TPU backend is worth building (a TPU has a quota of its own on Kaggle, apart from the GPU's). It is not a backend: nothing is trained.

Commands: `probe --plugin PATH [--gflop N] [--repeat N] [--only NAMES] [--json]`, `help`, `version`. Exit 0 done, 1 a number was wrong or a program failed after others ran, 2 usage, 3 the environment (the plugin cannot load, no device). No external crate: the plugin is loaded at run time with `dlopen`, so the program builds anywhere and needs no TPU to build.

## Modules

### `main.rs`
**What it does:** Reads the arguments and exits with the code of `run`.

### `lib.rs`
**What it does:** Declares the modules and re-exports `run`.

### `pjrt.rs`
**What it does:** The calls of the PJRT C API the probe needs: load the plugin and its function table, initialize, make a client, find the first device, compile MLIR text, copy a matrix to the device, run a program, wait for its event, copy a result back, and destroy what it made.

**Decisions:**
- **Hand-written bindings, not a crate.** The probe needs fifteen calls. Their positions in the function table and their argument layouts follow `pjrt_c_api.h` of openxla/xla at commit `db7aa29e0cf6499ea23258269c4fc31c49b2d155`. The API only adds functions at the end and fields at the end of the structs, so an older plugin works with these.
- **The compile options are six bytes of protobuf** (`executable_build_options` with one replica and one partition), written as a constant instead of adding a protobuf crate.
- **C strings are byte constants**, because `c"..."` literals need a newer Rust than the oldest the project checks.
- **The plugin is never closed:** a plugin keeps threads of its own.
- `unsafe` is allowed in this module only; every block says why it is sound.

**Tests:** the sizes of the argument structs, and that a missing library and a library that is not a plugin are refused.

### `programs.rs`
**What it does:** The shapes, the two precisions and the StableHLO program.

**Decisions:**
- **A loop that adds up `(a + i) x b`.** The `+ i` stops the compiler from doing one product and multiplying, and the whole matrix is the result, so no sum or slice of it can be moved inside the product. The expected value of every element is exact, so a wrong program shows.
- **`fast` and `exact`:** `precision = [DEFAULT, DEFAULT]` (on a TPU, bf16 products added in 32 bits) and `[HIGHEST, HIGHEST]`.
- **Shapes:** a small one that shows padding, the products of a Mini training step (4,096 rows: 16 sequences of 256 tokens), two of a model of about 30 million parameters, and a 4,096 square near the peak.

**Tests:** operation counts and iteration counts (at least 1, at most `i32::MAX`), the expected value, the pieces of the program text for both precisions, the shape names.

### `probe.rs`
**What it does:** For each shape and precision: upload the two matrices, compile, run once untimed and check the first element (within a part in a thousand), time the other runs and take the middle one.

**Tests:** the middle time and the closeness rule.

### `commands.rs`
**What it does:** The command line, the text table and the JSON.

**Tests:** flags and defaults, every usage mistake, a plugin that cannot load (exit 3), help and version, the JSON with a wrong row (`ok` false).

### `tests/cpu_plugin.rs`
**What it does:** The whole probe against a real plugin named by `MIDMAN_PJRT_PLUGIN` (a CPU plugin is enough); skipped when the variable is not set, so ordinary runs need no plugin. It checks that every value is right, the reported rate is operations over time, and the iteration count of `small`.

**Tried:** passes with the CPU plugin of `gomlx/pjrt-cpu-binaries` v0.117.2 (PJRT API 0.117).

**Tests (mutation):** 24 changes, one at a time, to `programs.rs`, `probe.rs`, `commands.rs` and `scripts/kaggle_tpu.py`. With the plugin all 24 are caught (one survived at first: a failed kernel with a good-looking report counted as success; a test was added). **Without the plugin, as in CI, five survive** (wrong loop bound, wrong sum, wrong shift, rounding down, a wrong rate): only the plugin test can see them, so run it when the programs or the probe change.

## CI and Workflows
The ordinary `ci.yml` builds and tests the crate (the plugin test skips itself). `tpu-probe.yml` runs the probe on a Kaggle TPU; see `docs/ci-and-workflows.md`.

## What is not verified
- **Never run on a TPU.** Run so far only on the CPU plugin, and the Kaggle job rehearsed with it. Both Kaggle runs got an ordinary CPU machine (see `tpu-probe.yml` in `docs/ci-and-workflows.md`), so whether `libtpu.so` accepts these compile options is still open. Kaggle's web editor is reported to give a real TPU (kaggle-cli issue 1197, September 2026): open the pushed kernel, pick the TPU under Settings, Accelerator, and use Save and Run All. Not tried with this account.
- **A TPU backend is parked** until a push through the API gets a TPU: without that every training run would have to be started by hand.
- The speeds are one chip's; the eight chips of a v5e-8 would need the work split between them, which is not built.
- The timed run is one program that multiplies many times, so it leaves out the cost of starting programs, which a training step pays once.

## Fixes and Problems

### `pjrt.rs`
- **The function positions were wrong at first and the probe crashed (segfault in `PJRT_Event_Await`).** The script that counted them missed table entries whose macro wraps to a second line, so every position after the first wrapped entry was too low: `Execute` was really another function that returns success and writes nothing. Found by the CPU plugin and `gdb`; fixed by counting all entries and checking the count against the number of declarations.
