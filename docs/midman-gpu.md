# midman-gpu

## Overview
The GPU spike for MidMan, as a command line (`midman-gpu`) and a library (`midman_gpu`).

Status: one command is built, `probe`. It times three hand-written CUDA kernels that multiply matrices, on the matrices of MidMan's own models, next to the CPU kernel the project trains with, and checks every kernel's answer against a reference worked out on the CPU in `f64`. It exists to answer one question before anything else is built: **is a free GPU worth a GPU backend?**

**Result (GPU probe run 2, Kaggle T4, 2026-12-05):** the question is answered: yes. The best kernel (`regtile`) ran at 1,973 to 2,215 GFLOP/s on every shape of the Mini and Small models (about a quarter of the T4's peak for `f32`), against 6 to 30 GFLOP/s for one CPU thread (66 to 190 times, and about 30 times the runner's 63 GFLOP/s whole-step figure), with every kernel right to 6e-5 or better. `tiled` ran at 870 to 974 and `naive` at 431 to 568, so the card, not the code's cleverness, is what gives most of the speed. NVRTC was found under CUDA 13.0 and the `cudarc` route worked. The twice-over bar in "What would count" was met.

**Next stage (drop 44): `ops`.** A matrix product is only about 56 percent of the instructions of a CPU training step (a callgrind count of a Mini step), so putting only the products on the card would give at most about twice the speed. A useful backend keeps the whole step on the card. `ops.rs` is the first piece: the CUDA kernels of the forward pass, the backward pass and the optimiser (23 kernels), each tested on the CPU against the CPU model's own operation and its gradient. The orchestration (the order of the launches and the buffers between them), the CUDA side that runs it and a training workflow on Kaggle are the next stages and are not built.

The question came out of the compile-rate result and the research that followed it (3 December 2026). MidMan trains on CPU, at about 3,057 tokens a second for the 3.4M Mini model on a 4-core runner, which is about 63 billion operations a second (6 x 3,443,136 parameters x 3,057 tokens). That puts a 30M model at weeks and a 100M model at most of a year. Free GPU time exists: Kaggle gives about 30 hours a week of a T4, and a workflow can push a kernel there from GitHub, which is the way the phone already works. The user approved adding the `cudarc` crate for this on 3 December 2026. The probe is the cheap first step: if the kernels written here reach a good share of what a T4 can do on the shapes of Mini and Small, a GPU backend is worth the work, and if they do not, the money is saved.

What would count (a judgement, not a measurement): about 1,000 GFLOP/s or more on the Mini and Small shapes is 16 times the runner's 63 and makes a backend worth building; under about 300 GFLOP/s (5 times) it does not. The matrix product is not all of a training step (attention, normalisation, the optimiser and the copies are the rest), so the speed of a whole step will be lower than the speed of the product.

`probe` needs a build with `--features cuda` and a machine with an NVIDIA driver; without them it says so and exits 3. The workflow `gpu-probe.yml` builds it on Kaggle and runs it there.

## Modules

### `lib.rs`
**What it does:** Declares the modules and re-exports `run`. `gpu` exists only with the `cuda` feature.

### `main.rs`
**What it does:** Collects the arguments, calls `midman_gpu::run` and exits with its code.

### `kernels.rs`
**What it does:** The three CUDA kernels as source strings, and how each is launched. `naive`: one output for each thread, every operand read from global memory. `tiled`: the same through 32 x 32 tiles in shared memory (1024 threads in a block). `regtile`: 64 x 64 tiles of the output for each block of 16 x 16 threads, 4 x 4 outputs for each thread, `BK` = 16, the tile of `a` stored transposed in shared memory; every value read from shared memory is used four times. All are `f32`, row-major, `a` is `m x k`, `b` is `k x n`. `Kernel::grid(m, n)` gives the blocks in x (columns) and y (rows), rounded up.

**Decisions:**
- **Source strings compiled by NVRTC when the program runs,** not PTX or a cubin committed to the repository: no `nvcc` is needed to build, nothing generated is stored, and the source is readable in the same file as the Rust that launches it.
- **Plain CUDA C that is also C++.** Only `__global__`, `__shared__`, `threadIdx`, `blockIdx`, `blockDim` and `__syncthreads` are CUDA's, so `tests/kernels_host.rs` can run the kernels on the CPU with macros. That is how they were checked before any GPU was available.
- **Three kernels, not one,** so the result says how much of the card's speed is in the kernel and how much in the hardware: if `naive` and `regtile` are close, the card is not the limit.
- **`f32` only.** Training stays `f32` (D2). Tensor cores and half precision are a later question.
- **Not tuned.** `regtile` is the textbook register tile; no vectorised loads, no double buffering, no autotuning. A number below the card's peak says what hand-written kernels reach without tuning, which is what the decision needs.

**Tests:** 2 unit tests: the grid covers the output rounded up with columns first (including `2048 x 192` for the 64 x 64 tile: 3 across, 32 down); each kernel has its own entry point, a block of at most 1024 threads, tiles that fit the block, and shared memory under 48 KiB.

**Tests (mutation):** 6 changes, one at a time: the grid's two axes swapped, the grid rounding down, and four changes inside the kernel source (the naive kernel with the wrong stride, the register-tiled kernel loading `a` wrongly and subtracting, the tiled kernel reading `b` transposed). All were caught: the first two by the unit test, the other four by `tests/kernels_host.rs`.

### `ops.rs`
**What it does:** The CUDA kernels of a MidMan training step as one source string (`SOURCE`), and how each is launched (`Launch`, `linear`, `matmul`, `sum_of_squares`, `single`). Arrays are row-major `f32`; activations are `[rows, width]` with `rows = batch x time` and the heads of a row side by side. The 23 kernels: `matmul` (the register-tiled product with strides for each matrix, so one kernel gives `a x b`, `a x b^T` and `a^T x b`, and with `beta` either writes the product or adds it to what is there); `embed_fwd` and `embed_bwd`; `rmsnorm_fwd`, `rmsnorm_bwd_dx` and `rmsnorm_bwd_dw`; `rope_fwd` and `rope_bwd` (the rotation of the two halves of a head, and the turn the other way for the gradient); `attn_fwd` (causal attention, one thread for each query, an online softmax so the table of weights is never kept, grouped key/value heads), `attn_bwd_prep`, `attn_bwd_dq` and `attn_bwd_dkv`; `swiglu_fwd` and `swiglu_bwd`; `add`, `add_inplace`, `copy_f` and `zero_f`; `ce_fwd_bwd` (the loss of each row and its gradient) and `mean_f`; `sumsq` and `clip_factor` (the global norm and the clipping factor, on the card); and `adamw`. `adamw_scalars` and `decay_factor` work out on the host the numbers the optimiser kernel is given, as `midman-optim` does.

**Decisions:**
- **Plain CUDA C that is also C++,** compiled by NVRTC when the program runs, as `kernels.rs` does, so `tests/ops_host.rs` can run every kernel on the CPU.
- **The model's operations written out, not a general autograd.** The model is one fixed architecture (pre-norm blocks, rotary positions, grouped heads, SwiGLU), so each operation has a forward kernel and a hand-derived backward kernel. A tape on the card would be more code and slower for no use here.
- **Strides instead of transposing.** The backward pass needs `dx = dy x w^T` and `dw = x^T x dy`; the product kernel takes the stride of each matrix, and loads a tile in the order that suits the stride, so no matrix is ever transposed in memory.
- **Attention keeps no table of weights.** Each thread runs through its keys once, holding a running maximum, a running sum and the output in registers; the backward pass rebuilds the weights from the saved log of the sum. A table for a Small model at 512 positions would be tens of megabytes for every block; and the backward kernels read what the forward kernel saved and nothing else.
- **No atomics where the order matters.** The gradient of a key and a value (`attn_bwd_dkv`) has a thread for each key that loops over the queries after it and over the query heads that share it, and the gradient of a norm weight (`rmsnorm_bwd_dw`) has a thread for each column that loops over the rows, so those sums are in the same order every time. The two atomic sums are the embedding gradient (rows that name the same token) and the sum of squares, which is one addition for each block.
- **Gradients are added to, not written, where a branch joins another.** `rmsnorm_bwd_dx`, `rmsnorm_bwd_dw` and the embedding gradient add to the buffer, because a norm sits on a residual branch and a weight may be used more than once; the caller zeroes the buffers at the start of the step. The attention gradients and the product (with `beta` 0) write.
- **The norm of the gradient and the clipping factor are worked out on the card** (`sumsq`, then `clip_factor`), and `adamw` reads the factor from the card, so a step needs no trip to the host until the loss is wanted.
- **The tail of the kernels is guarded, not padded:** every kernel checks its index against the size, so a launch may have more threads than numbers.
- **One thread for each row (the norm, the loss), for each query (attention) and for each key (the key and value gradients)** is the simplest shape that is right. It does not fill a card (a Mini batch has 2,048 rows against the tens of thousands of threads a T4 wants) and the reads are not coalesced. It is the first version, to be timed before it is changed.
- **A head of at most 128 numbers** (`MAX_HEAD`); the models have 32 to 64.

**Tests:** 7 unit tests: every entry is a kernel in the source and every kernel an entry, with no name twice; a line of threads covers its elements rounded up and never has no block; the product's grid has 64 x 64 tiles with columns first and blocks of 16 x 16; the sum of squares has the block size the kernel assumes and caps its grid; the head size of the source and the constant agree; the optimiser's scalars equal the CPU optimiser's (step 1, a late step and a step-3 value worked by hand); only matrices and embeddings are decayed.

**Tests (mutation):** 68 changes to the source text and the helpers, one at a time, each followed by the unit tests and `tests/ops_host.rs`: the product (strides swapped for `a` and for `b`, both edge checks made an or, the first barrier removed, the write edge, `beta` read when it is 0 and ignored, the block axes), the embedding (the wrong row, assigning instead of adding), the norm and its two gradients (no `eps`, no weight, the sum one short, the cube missing, overwriting, the weight left out of the dot, no `inv`, a row short, a bound off by one), the rotation and its inverse (both signs, the position), attention (the key/value head by modulo, the diagonal left out, no scaling, no running maximum, the log of the sum without the maximum, the same product twice in `dsum`, no `dsum`, the scaling of `dq`, the head group, the diagonal in the key gradient, the scaling of `dk`, the value gradient from `ds`, the wrong row of `dsum`), the activation (the sigmoid's sign, the gate gradient's sign, the up gradient), the three element kernels (including a bound off by one), the loss (no maximum, not divided by `n`, no one-hot, the mean over `n - 1`), the sum of squares (the stride, assigning, a reduction that is too short, not squared), the clipping (the norm doubled, the factor always 1), the optimiser (no decay, the moment weights swapped, no bias term, no clipping, no square) and the host helpers and the grids. 67 were caught in the first run. 1 survived: the attention kernel without the running maximum, which is the same function on any scores that do not overflow; the test now has a case where the scores are in the hundreds (a spread of 20 on `q` and `k`), where the CPU softmax is fine and the unstable one overflows, and it is caught. All 68 are caught.


### `cpu.rs`
**What it does:** `random_matrix` (numbers from -1 to 1, the same for the same seed), `rows_ref` and `matmul_ref` (the product worked out in `f64`), `sample_rows` (the first row, the last, and two between: a big product is checked on four rows, not all), `max_rel_err` (the largest difference divided by one plus the wanted number's size) and `time_tensor_matmul` (the best of some runs of `midman-tensor`'s matrix product, on one thread).

**Decisions:**
- **The CPU number is `midman-tensor`'s own matrix product,** with its `avx` feature on (chosen at run time only if the CPU has AVX), single-threaded. It is the kernel the project trains with, so it is the fair thing to compare with; the training loop's 63 GFLOP/s is across the runner's cores and includes everything else, so read the probe's speedup as GPU against one CPU thread and divide by the number of cores for the training comparison.
- **The check is on sampled rows,** because the full reference for a 4096-cube product costs minutes. A wrong kernel is wrong everywhere; a wrong edge is caught by `tests/kernels_host.rs` on small sizes.

**Tests:** 6 unit tests: a product worked out by hand, and one row of it; matrices repeat for a seed, differ for another and stay in range; the sampled rows are spread and never outside; the error is relative for large numbers and absolute for small (both directions); lists of different length are refused; the tensor library times a small product.

**Tests (mutation):** 3 changes: the reference reading `b` with the wrong index, the sampled rows repeating, the error no longer relative. All were caught.

### `probe.rs`
**What it does:** What to measure and how. `SHAPES` are the products of the models: `mini_attn` (2048 x 192 x 192), `mini_up` (2048 x 192 x 512), `mini_head` (2048 x 192 x 4096), `small_up` (4096 x 384 x 1024), and three squares (1024, 2048, 4096) that show what the card does when the matrices are large. `measure` times a batch of products, doubling it from one until it takes at least `--min-ms` milliseconds (default 300), and returns the seconds for one. `Findings` holds the card, every row and the CPU numbers; it says which row is the best correct one for a shape, the speedup over the CPU, and writes the table and the JSON.

**Decisions:**
- **A row is right if its error is at most 1e-3** (relative, see `cpu.rs`); a fast kernel that is wrong measures nothing, so the best row of a shape is the fastest *correct* one, and the exit code is 1 if any kernel was wrong.
- **The CPU is not timed above 20 billion operations** (the 4096 square, 137 billion, would take minutes on one thread for a number that is already clear).
- **One product is run before timing starts,** so loading and caches are not in the number.
- **The shapes are the models' own,** with the rows of a training batch (2048 for Mini, 4096 for a Small block at 16 sequences), because a GPU that is fast on big squares and slow on these is no use here.

**Tests:** 9 unit tests: the operations are two for each term and the shapes are distinct and positive; the shapes are the models' matrices; a row is right up to the tolerance, inclusive; `measure` doubles the batch until the window is filled and reports one product (sizes 1, 1, 2, 4, 8 with 5 ms products); `measure` stops at the first error, whenever it comes; the CPU is timed only on shapes it can do in seconds; the best row is the fastest correct one and the speedup uses it; the text has a line for each row and marks the best and the wrong; the JSON has the device, every row and the best of each shape.

**Tests (mutation):** 7 changes: the operations without the factor 2, the batch growing by one instead of doubling, the tolerance made exclusive, the best row allowed to be a wrong one, the best row the slowest, the speedup multiplied instead of divided, the CPU limit inverted. All were caught.

### `gpu.rs`
**What it does:** The CUDA side, built only with the `cuda` feature. `open` takes card 0, compiles every kernel with NVRTC and loads it; `run_shape` copies the matrices to the card, times each kernel with `measure`, copies the answer back and checks the sampled rows. The one `unsafe` call in the crate is starting a kernel (`cudarc` makes it `unsafe` because the driver trusts the arguments), with a `SAFETY` comment, and this file alone opts out of the workspace's `unsafe_code = "deny"`.

**Decisions:**
- **`cudarc` with `dynamic-loading`:** the driver and NVRTC are found when the program runs, so it builds on a machine with no CUDA. Its `cuda-12020` bindings are the oldest that fit; a newer driver offers every function of an older version.
- **A missing driver can panic in the loader,** so `open` catches that and gives an error with the same exit code as a missing card.
- **Optional (`cuda`, off by default):** the workspace builds, lints and tests with no external crate; only the Kaggle build asks for `cudarc` (MIT or Apache-2.0) and its one dependency `libloading`.

**Tests:** none that run: this file is checked by the compiler and by `tests/cli.rs` (a machine with no card gives exit 3). **Nothing here has run on a GPU** (see "What is not verified").

### `commands.rs`
**What it does:** `probe`, `help`, `version`, parsed by hand, with `--json` giving one document on one line (`schema`, `command`, `ok`, and an `error` with `kind` and `message` when it failed) and the exit codes of `docs/mid-cli.md`: 0 done, 1 a kernel was wrong, 2 usage, 3 environment. `probe` takes `--shapes A,B` (labels, each once), `--min-ms N` (1 to 60000, default 300), `--skip-cpu` and `--json`. Usage mistakes are found before the CUDA check, so they are the same on every build.

**Tests:** 3 unit tests (the flags and each mistake; the shapes chosen once each and the unknown ones refused; the kernel count) and the 5 of `tests/cli.rs`.

**Tests (mutation):** 4 changes: the top of `--min-ms` made exclusive, the shapes not deduplicated, `version` accepting `--skip-cpu`, the environment error given exit code 1. All were caught; the first would have survived, and the test of the limits (`tests/cli.rs`) was written when it was listed, before the run.

### `tests/kernels_host.rs`
**What it does:** Runs every CUDA kernel on the CPU before a GPU is spent on it. A C++ compiler builds the kernel source with `__global__` as nothing, `__shared__` as `static`, `threadIdx` and `blockIdx` as per-thread variables and `__syncthreads()` as a `pthread` barrier; the harness starts a real thread for every CUDA thread of a block, block after block, and compares the product with a reference in `double` on seven sizes (1 x 1 x 1, 5 x 7 x 3, 37 x 53 x 29, 64 x 64 x 64, 100 x 17 x 130, 33 x 70 x 65, 2 x 200 x 3): some divide the tiles, most do not. All three kernels are within 1e-4 on all of them. It skips, saying so, where there is no `c++` or `g++`.

**Tests:** 3: every kernel is right; the harness sees a tiled kernel that drops the last partial tile (worst error above 0.01); the harness sees a register-tiled kernel that loses its closing barrier (caught within six runs: a barrier that is missing makes a thread overwrite a tile another is still reading).

### `tests/ops_host.rs`
**What it does:** Runs every kernel of `ops.rs` on the CPU and compares it with the CPU model. The kernel source is built as C++ with the macros of `kernels_host.rs` (a real thread for every CUDA thread of a block; `atomicAdd` under a lock), together with a small driver. A test makes its inputs in Rust, writes them to a file, runs the driver, which launches the kernels with the geometry `ops.rs` gives, and reads the buffers back. What each kernel should write is worked out with the CPU model's own operations and their gradients from the autograd: `rms_norm`, `RotaryTables`, `causal_attention` (with the grouped heads permuted as the model does), `silu`, `cross_entropy`, `clip_global_norm`, `global_norm`, `AdamW` over three steps and `Tensor::embedding`; the product is checked against an `f64` sum. Every buffer is given one more number than it has, a guard, and a kernel that writes past the end of any array fails the test and the array is named.

**Decisions:**
- **The oracle is the CPU model, not a second copy of the formulas.** The gradients of the norm, the rotation, the attention and the activation are the autograd's, so a derivation that is wrong in the kernel is not wrong in the same way in the test.
- **Differences are relative to one plus the wanted number,** at 2e-4 for the product and the norm, 5e-4 for the attention gradients (a long sum in `f32` against another order of summation) and 1e-6 for the optimiser.
- **The sizes are chosen for the edges:** the product at six sizes that do not divide the tiles and in all four layouts with `beta` of 0 (and a NaN in the output, which must not be read) and 0.5; the attention with one, two and all query heads for each key/value head, a head size of 32, a single position and scores in the hundreds; the sum of squares over three blocks.
- **A race is not found.** The threads of a block run in parallel on the CPU, so a missing barrier is found (kernels_host.rs does), but an atomic that is not atomic is found only by luck, and the test does not try.

**Tests:** 10, one for each group of kernels: the product in four layouts, six sizes and two values of `beta`; the embedding and its gradient with rows that name the same token; the norm and its gradients at three sizes; the rotation and its inverse; attention and its three gradients at five sizes; the activation and its gradients; add, copy and zero with a number past the end; the loss and its gradient; the norm of the gradient and the clipping factor (above and below the limit); and three optimiser steps for a matrix and a norm weight against `AdamW`.


### `tests/cli.rs`
**What it does:** The command line in-process and once as the real binary: help and version in text and in one line of JSON; each mistake refused with exit code 2 and its message (and as a document with `--json`); the limits of `--min-ms` are inclusive; a build without `cuda` says so with exit 3 and a machine with no card exits 3 (or 0 where there is one).

## CI and Workflows
`gpu-probe.yml` builds and runs the program on a Kaggle GPU (see `docs/ci-and-workflows.md`). The other workflows build and test the crate without the `cuda` feature; the tests that need a C++ compiler skip where there is none.

## What is not verified
- **The training kernels have not run on a GPU.** Only the matrix product has (the probe, 2026-12-05, a T4). The kernels of `ops.rs` are checked on the CPU, thread by thread, and compile as C++; whether NVRTC accepts them, what they cost and whether the one-thread-for-each-row shape is fast enough are not known. `gpu.rs` and the `cudarc` calls are checked by the compiler and, for the product, by the probe.
- **The speed of a whole step is not known.** The product is measured (about 2,000 GFLOP/s on a T4); the rest of a step is not, and the estimate that a Mini step might run at 0.6 to 1 TFLOP/s overall, a 30M model in about one to two weekly quotas, is mine, not a measurement.
- **The first run on Kaggle never started (2026-12-05).** The kernel stayed queued for 60 minutes; it had asked for a GPU with the deprecated `enable_gpu` flag only, which Kaggle's documentation says gives a P100 that is not usable with the default image. The metadata now asks for `NvidiaTeslaT4` (`docs/ci-and-workflows.md`, `kaggle_gpu.py`). Whether that was the cause is not known until the probe runs again.
- **Kaggle's side is from web pages, not from an account.** The weekly GPU quota (about 30 hours), the T4s, the retirement of the P100 (one source says 15 September 2026), the need for a phone-verified account for GPU and internet, and that `kaggle kernels push` accepts the metadata that `scripts/kaggle_gpu.py` writes, are all unconfirmed until the workflow runs. Whether Kaggle's terms allow this use should be read before it is relied on.
- **The CUDA libraries were found on Kaggle** (probe run 2: `libnvrtc.so` under `/usr/local/cuda-13.0` and the path through `cudarc` with the `cuda-12020` feature worked); that is known for that image on that day.
- **One card, one stream, `f32`.** No multi-GPU, no tensor cores, no half precision, and nothing beyond the kernels.

## Fixes and Problems

### Open
- A real run on a T4 (the next step).
- If the product is fast enough: the rest of a training step on the card (the transposed products of the backward pass, attention, normalisation, `AdamW`), device-resident parameters and a data path; a `Backend` choice in `midman-tensor`.
- Use of tensor cores (half precision with `f32` accumulation) is a separate decision.

### `kernels.rs`, `tests/kernels_host.rs`
- **A broken kernel that was not broken.** The first test of the harness removed a bounds check on the load of `b`, and the harness passed: an out-of-range load is multiplied by a zero from the other operand and lands in an output that is never written, so the change cannot be seen. The test now uses a kernel that really is wrong (the last partial tile is dropped), and a second one that loses a barrier.

### Mutation testing
20 changes to the pure parts (6 in `kernels.rs`, 3 in `cpu.rs`, 7 in `probe.rs`, 4 in `commands.rs`), one at a time, each followed by the tests that cover the file. All 20 were caught. `gpu.rs` has no mutation testing because nothing in it can run here.
