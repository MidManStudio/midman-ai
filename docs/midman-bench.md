# midman-bench

## Overview
Criterion benchmarks for the midman-ai crates, in a package of their own under `benches/`. Four bench targets hold 71 benchmarks in 30 groups (80 on a CPU with AVX, which adds nine scalar twins, described below): tensor kernels and the cost of autograd, the `midman-nn` layers, whole-model forward and training steps, and the optimizer. The package also compiles a small set of C kernels (`c/baseline_kernels.c`), so the Rust kernels can be compared with a plain C implementation of the same operation. A fifth target, `inference`, holds 6 benchmarks in 3 groups (the decode step and the prefill of `midman-inference` against the training model's forward pass); the counts above are those of the first four.

The package is separate because criterion pulls in `clap_builder`, which needs a Cargo that understands edition 2024 (about 1.85 or newer). Cargo resolves a package's whole manifest, dev-dependencies included, before it builds any target from it, so a criterion dev-dependency inside a library crate would raise the toolchain requirement for that crate's tests as well. Kept here, the requirement stops at this package. See "Toolchain walls" in `docs/workspace-cargo.md`.

Conventions every bench file follows:
- A benchmark id is `group/variant`, and a group holds the variants that are compared with each other.
- A variant named `baseline-*` is a reference implementation of the same operation (plain loops over raw slices). `scripts/bench_summary.py` puts a ratio against it and a badge next to every other variant in the group. Each baseline is checked against the code under test in the setup, before anything is timed, and the benchmark panics if they disagree, so two different computations are never compared.
- A variant named `baseline-c-*` is the same operation in plain C, called through the safe wrappers in `src/lib.rs`. It is registered after the Rust baseline, so the Rust baseline stays the group's denominator and the C variant gets its own ratio against it. In a group with C variants the summary also adds a `vs fastest C` column that compares every variant with the fastest C one. The C kernels use the same algorithm and the same order of floating-point operations as the Rust baselines, with fused multiply-add and fast-math off, so a difference between them comes from the compiler and the memory access pattern and not from a different computation. The C compiler is printed once at the start of each bench run and shown in the summary header.
- A variant ending in `-scalar` is a twin of the variant before it that runs with `midman-tensor`'s scalar matrix kernels forced on, so one run shows what the AVX kernels change. It is added only where the AVX kernels are in use (x86_64 with AVX); elsewhere it would repeat the variant it twins, so it is left out. The setup checks first that both backends give the same bits.
- A variant named `unit-*` is only a cost denominator, such as the forward pass. The summary shows a plain multiple for the other variants and no badge, because a backward pass costing about three forward passes is expected, not a regression.
- Throughput counts elements per second: floating-point operations for matrix products, tokens for training steps, parameters for model construction, array elements otherwise.

Dependencies: `midman-foundation`, `midman-model-config`, `midman-tensor` (built with its `avx` feature), `midman-nn`, `midman-model`, `midman-optim`, `criterion` (a workspace dependency, with `html_reports`) as a dev-dependency, and `cc` as a build dependency that compiles the C kernels. The package has a library target (`src/lib.rs`) holding the C wrappers and their tests, and a `build.rs`. It needs a C compiler on the machine: `gcc` on the Ubuntu runners, `clang` on macOS.

The numbers below come from one local run on a shared single-CPU sandbox: release build without LTO, criterion timings shortened to a 1 second warm-up, 2 seconds of measurement and 10 samples. They check that the benchmarks and the parser work and show rough proportions. They are not reference figures. Reference figures come from `benchmarks.yml`, which uses the real bench profile.

The C comparison numbers below come from a second local run on the same sandbox, with gcc 13.3: the bench profile (fat LTO) for `tensor_ops` and `nn_layers`, a release build without LTO for `optim_step`, and criterion shortened to 0.3 seconds of warm-up, 0.5 seconds of measurement and 10 samples. Same caveats: one noisy single-CPU machine, so read the ratios and not the microseconds.

## Modules

### `tensor_ops.rs`
**What it does:** Benchmarks the `midman-tensor` kernels: square matrix products at three sizes, the linear-layer and attention-score product shapes of the Smoke preset, softmax, SiLU, a broadcast add, a two-layer MLP with and without autograd, and filling a matrix with normal random values.

**Decisions:**
- The matrix-product baseline is the textbook i-j-k loop. The library kernel uses i-p-j order, so the comparison also shows what loop order buys.
- The MLP group has three variants of one computation: `unit-forward-untracked` (no graph is built), `forward-tracked` (a graph is built and dropped) and `forward-backward`. The first two show the cost of recording the graph, the third the cost of `backward`.
- Sizes follow the Smoke preset (width 64, 4 heads, feed-forward width 176).
- The matrix product, softmax, SiLU and broadcast add each have `baseline-c-*` variants. The product has two: `baseline-c-ijk` (the same loop order as the Rust baseline) and `baseline-c-ikj` (inner loop along a row, which a compiler can vectorize). Both sum every element in the same order as the Rust baseline, so they give bit-identical results to each other. The fastest C variant is the reference in the `vs fastest C` column, so for the product it is the ikj version, the best plain C a person would write.
- This package builds `midman-tensor` with its `avx` feature. On a CPU with AVX, the `midman-tensor` variants of the three square product groups, the two linear-layer groups and the two attention-score groups run the AVX kernels, and each has a `midman-tensor-scalar` twin, and each of those groups also a `midman-tensor-fma` twin with the fused multiply-add kernels (not the same bits, so its results are not compared with the others', only its time; it is left out where the CPU has no FMA). The ratio columns then show the AVX kernels against the baselines, and the twin shows the scalar kernels against the same baselines. The other groups (the layer benchmarks, `matmul_backward_*`, `mlp_*`) run the AVX kernels without a twin; the whole-step twins in `model_step.rs` cover their combined effect.
- Four groups track the operations that the performance work changed. `matmul_backward_smoke_gate` and `matmul_backward_smoke_head` time a linear layer's forward product (`unit-forward`) and the forward pass plus the backward pass (`forward-backward`), so the ratio between them is what the backward pass costs in forward passes; it includes a `sum_all`, which is small. `mean_last_axis_512x64` compares `mean_axis` with a plain row-sum loop. `broadcast_mul_column_512x64` compares a multiply by a per-row column, the form RMSNorm uses, with a plain Rust loop. Both of those check the plain loop against the tensor operation before timing.

**Benchmarks:** (one noisy local run, see above)
- Matrix product, 32 / 96 / 192 square: 4.9 us / 91.5 us / 875 us against 24.8 us / 637 us / 5.42 ms for the baseline, which is 5 to 7 times faster, at 13 to 19 GFLOP/s against 2.6 to 2.8.
- Linear layer shapes: 164 us (gate) and 266 us (head), about 16 to 18 GFLOP/s. Batched attention scores: 20.5 us at T=32, 235 us at T=128.
- Softmax over 256 rows of 128: 217 us against 132 us for the baseline (1.64 times slower).
- SiLU over 65,536 values: 198 us against 187 us (1.06 times).
- Broadcast add of a 512-vector to a 256x512 matrix: 305 us against 128 us (2.39 times slower).
- Two-layer MLP: 650 us untracked, 677 us tracked (1.04 times), 2.10 ms with `backward` (3.23 times).
- Filling a 1024x1024 matrix with normals: 20.4 ms, about 51 million values per second.
- Against plain C (second local run): `midman-tensor` is 1.13, 1.16 and 1.12 times the C ikj product at 32, 96 and 192 (4.5 / 97.8 / 774 us against 4.0 / 84.0 / 690 us). C ijk is 0.71 to 0.91 times the Rust i-j-k baseline, so the C compiler beats the Rust compiler by 10 to 30 percent on the same loop.
- Softmax over 256 rows of 128: C 165 us, Rust baseline 117 us, `midman-tensor` 202 us (1.23 times C). SiLU over 65,536 values: C 247 us, Rust baseline 164 us, `midman-tensor` 181 us (0.74 times C). Both C versions are slower than the Rust baselines, which is the opposite of the product; why has not been checked.
- Broadcast add: C 25.7 us, Rust baseline 112 us (4.35 times C), `midman-tensor` 317 us (12.3 times C).
- After the performance changes (a local before and after run with the same settings on the same machine; unchanged reference rows moved by up to 50 percent between the runs, so read the ratios): broadcast add 375 to 31 us (12.1 times faster, level with the C loop at 26 us); softmax 257 to 119 us (2.17 times, now faster than both baselines at 133 and 132 us); broadcast multiply by a column 111 to 14 us (8.1 times); mean over the last axis 176 to 8 us (21.7 times, level with the baseline). The forward-backward cost of a linear layer fell from 5.1 to 4.0 forward passes at the Smoke gate shape and from 7.0 to 3.1 at the head shape (1.21 to 0.86 ms and 2.26 to 1.20 ms).

**Tests:** The baselines, Rust and C, are checked against the tensor operations in the setup (matrix product 1e-4, softmax 1e-5, SiLU 1e-5, broadcast add 1e-6, relative to magnitude). Correctness of the operations themselves is covered by the `midman-tensor` tests, and the C kernels have their own tests in `lib.rs`.

### `nn_layers.rs`
**What it does:** Benchmarks the `midman-nn` layers at the Smoke preset width: attention forward with 4, 2 and 1 key/value heads at three sequence lengths, attention with and without `backward`, RMSNorm, rotary embeddings, the SwiGLU MLP, and a whole decoder block with and without `backward`.

**Decisions:**
- The attention group varies only the key/value head count. Full multi-head is the baseline, so the ratio shows what grouped-query and multi-query sharing change in practice, including the cost of copying each key/value head to its group.
- The RMSNorm baselines are a plain Rust loop over rows and the same loop in C.

**Benchmarks:** (one noisy local run)
- Attention forward, multi-head / grouped-query (2 kv heads) / multi-query, at T=16, 64, 128: 159 us, 1.00 ms and 3.99 ms for multi-head; grouped-query is 0.83, 0.89 and 0.96 times that, multi-query 0.82, 0.84 and 0.93 times.
- Attention with `backward` at T=64: 2.12 ms against 870 us forward (2.44 times). Decoder block at T=64: 7.23 ms against 2.21 ms (3.27 times).
- RMSNorm over 512 rows of 64: 305 us against 22 us for the baseline (13.9 times slower).
- Rotary embeddings at T=128: 116 us. SwiGLU at T=64: 556 us.
- RMSNorm against plain C (second local run): C 23.5 us, Rust baseline 23.8 us (parity), `midman-nn` 216 us (9.2 times C). The two baselines agree, so the gap is not an artifact of how the baseline was written.
- After the performance changes: `midman-nn` 640 to 41 us (15.7 times faster) against 31 us for the Rust baseline and 26 us for C. Run on its own in a harness, the layer took between 93 and 110 us in some runs, and the difference was page faults from the allocator; see `docs/midman-tensor.md`.

**Tests:** Both RMSNorm baselines are checked against the layer in the setup (1e-4). Layer correctness is covered by the `midman-nn` tests.

### `model_step.rs`
**What it does:** Benchmarks whole-model work: a forward pass, forward plus backward, and a full training step (forward, backward, gradient clipping and AdamW) for the Smoke preset (4 sequences of 32 tokens) and the Tiny preset (1 sequence of 32 tokens), and the time to construct each model.

**Decisions:**
- The step groups use tokens as their throughput, so the raw log reports tokens per second.
- Each step group also has a `full-step-fma` variant when the CPU has FMA: the same full step with the fused multiply-add kernels, not the same bits, so there is no check against it, only its time. And each step group has a `full-step-scalar` variant when the AVX kernels are in use. It runs the same full step with the scalar matrix kernels forced on, after a check that both backends give the same loss bits. Its multiple is against `unit-forward`, which runs on AVX, so it reads as the cost of a scalar step in AVX forward passes, not as a like-for-like ratio.
- The Tiny group is slow, so it uses 10 samples and 10 seconds of measurement. Criterion would otherwise warn that it could not finish the default sample count in the default time.
- The full-step variant keeps training the same model, so the loss changes between iterations. The cost of an iteration does not.

**Benchmarks:** (one noisy local run)
- Smoke, 128 tokens: forward 3.39 ms (about 37.8 thousand tokens per second), forward plus backward 15.25 ms (4.50 times, 8.4 thousand tokens per second), full step 15.01 ms. At this size the optimizer and clipping are within the noise of the backward pass.
- Tiny, 32 tokens: forward 8.97 ms, forward plus backward 51.4 ms (5.73 times), full step 55.4 ms, about 580 tokens per second.
- Construction: Smoke 2.30 ms, Tiny 25.4 ms, about 51 million parameters per second.

**Tests:** No assertions beyond the unwraps. Model correctness is covered by the `midman-model` tests.

### `optim_step.rs`
**What it does:** Benchmarks `midman-optim`: an AdamW step over one matrix parameter of 65,536 and of 1,048,576 values, the global gradient norm, and clipping with rescaling over one million values.

**Decisions:**
- The AdamW baselines are a plain Rust loop and a plain C loop of the same update rule, with the same order of floating-point operations. Before timing, one step of each is run on the same data and the results are compared (1e-5), so the baselines really are the same algorithm.
- The clipping benchmark uses a limit small enough that every call rescales, which is the slower path. Gradients are cloned in the untimed setup of each batch.

**Benchmarks:** (one noisy local run)
- AdamW: 78 us against 54 us for the baseline at 65,536 values, and 1.26 ms against 870 us at 1,048,576 values (1.44 and 1.45 times).
- Global norm over one million values: 747 us. Clip and rescale: 1.16 ms.
- AdamW against plain C (second local run): C 63.9 us and 930 us, Rust baseline 54.3 us and 854 us, `midman-optim` 80.9 us and 1.295 ms. That is 1.27 and 1.39 times the C loop, and 1.49 and 1.52 times the Rust loop. The C loop is the slower of the two loops here.
- After the performance changes: 91.0 to 68.4 us at 65,536 values (1.33 times faster) and 1.416 to 1.228 ms at 1,048,576 (1.15 times), against plain loops at 48 to 58 us and 0.86 to 0.96 ms.

**Tests:** Both AdamW baselines are checked against the optimizer in the setup. Optimizer correctness is covered by the `midman-optim` tests.

### `inference.rs`
**What it does:** Benchmarks `midman-inference`: one new token with the key/value cache against the training model's forward pass over the whole text (Smoke at position 64 and Tiny at position 128), and feeding a prompt of 128 tokens to an empty cache against the training forward pass (Tiny). Three groups, six benchmarks: `decode_smoke_pos64`, `decode_tiny_pos128` and `prefill_tiny_t128`.

**Decisions:**
- The baseline of a decode group is `baseline-recompute`: the training model over every token so far, which is what generating a token costs without a cache. It is a reference for the cost of the same result, not a plain-loop twin, so the setup checks that the engine's logits for the last position agree with the model's within `1e-4 * (1 + largest logit)` and the benchmark panics if they do not. The prefill baseline is `baseline-train-forward`, with the same check.
- The decode benchmark feeds one token at position P and then truncates the cache back to P, so every iteration does the same work and the cache does not grow. The cache is filled once, before timing.
- The weights are random (standard deviation 0.3); the time does not depend on their values. Throughput counts tokens: 1 for a decode step and 128 for a prefill.
- Only the Smoke and Tiny shapes. Mini costs about 2.6 times Tiny by its parameter count, which is an estimate and not a measurement.

**Benchmarks:** (one local run, one core of a shared virtual machine, run alone; the ratios are the thing to read)
- Decode, Smoke at position 64: 1.017 ms for the recompute baseline (983 tokens per second) against 28.7 us for the cache (34,900), 35 times.
- Decode, Tiny at position 128: 29.3 ms (34 tokens per second) against 422 us (2,370), 69 times.
- Prefill, Tiny, 128 tokens: 26.0 ms for the training forward pass (4,920 tokens per second) against 16.7 ms (7,660), 1.6 times.
- The GitHub numbers from `benchmarks.yml` have not been taken. No optimization has been made; see `docs/midman-inference.md`, section `engine.rs`.

**Tests:** The setup check described above. The file is checked by `clippy --all-targets -D warnings`; the benchmark itself ran once, locally, with the numbers above.

### `lib.rs`
**What it does:** The library target of the benchmark package. It declares the C kernels with `extern "C"` and wraps each one in a safe function that takes slices and returns a `Vec<f32>` (`matmul_ijk`, `matmul_ikj`, `softmax_rows`, `silu`, `broadcast_add`, `rms_norm`), plus `CAdamW` for the in-place optimizer step and `compiler()` for the C compiler's version string.

**Decisions:**
- All of the package's `unsafe` is here, behind `#![allow(unsafe_code)]` at the crate root with a comment, and every block has a `// SAFETY:` comment. The bench files themselves contain no `unsafe`, so the workspace's `unsafe_code = "deny"` still applies to them.
- Each wrapper checks its buffer lengths with a real `assert!` before it calls C. A wrong length would be an out-of-bounds read in C, so this is a safety check and not a debug aid, and the cost is a few comparisons per call.
- The wrappers allocate their output the way the Rust baselines do (a fresh `Vec` per call), so allocation cost is on both sides of the comparison. `CAdamW::update` works in place, like the Rust AdamW loop.
- The tests live next to the wrappers in this file, so `cargo test -p midman-bench` checks the C kernels without running any benchmark.

**Tests:** 17 unit tests. Each C kernel is compared with the `midman-tensor`, `midman-nn` or `midman-optim` implementation it stands in for (matrix product 1e-4, softmax 1e-5, SiLU 1e-5, RMSNorm 1e-4, AdamW over five steps 1e-5), against known answers (a 2x2 product, SiLU of 0 and 1, an RMSNorm row of `[3, 4]` with and without `eps`), and for edge cases: size zero, no rows, a ragged last row, and softmax over values near 1000, which overflows unless the row maximum is subtracted first. The two matrix loop orders are asserted bit-identical, and wrong buffer lengths are asserted to panic before reaching C.

### `build.rs`
**What it does:** Compiles `c/baseline_kernels.c` into a static library with the `cc` crate and links it into the package.

**Decisions:**
- The standard is C11 and `-Wpedantic` is on, so the kernels stay portable C. Warnings are not errors here, because a new compiler version that adds a warning should not stop a benchmark build.
- `-ffp-contract=off` keeps the C compiler from fusing multiply-adds. Clang on Apple silicon does that by default, and the Rust baselines never do, so without the flag the same loop would compute a different result on a Mac.
- `-fno-math-errno` lets the compiler use the hardware square root and vectorize around it. Rust's `sqrt` has no errno side effect, and without the flag the C version would be slower for a reason that has nothing to do with the algorithm.
- There is no `-march=native` and no `-ffast-math`. A committed build must run on the machine that is not the one that built it, and fast-math would change the arithmetic.
- `cc` reads `CC` and `CFLAGS` from the environment, so a different compiler can be tried without a code change.

### `baseline_kernels.h`
**What it does:** The prototypes of the C kernels, for C and C++ callers. Hand-written.

**Decisions:**
- No header generator is used. The Rust declarations in `lib.rs` are written by hand to match, and the tests call every function, so a prototype that drifts shows up as a failing test.
- The prototypes carry no `restrict`. It is part of the definitions in the `.c` file, where it affects the code, and a top-level `restrict` on a parameter does not change a function's type.
- Lengths are element counts as `size_t`, which is `usize` on the Rust side.

### `baseline_kernels.c`
**What it does:** Plain C versions of the operations the benchmarks time: a square matrix product in i-j-k and i-k-j order, row softmax, SiLU, a broadcast add, RMSNorm and one AdamW step.

**Decisions:**
- Each function does what the Rust baseline does in the same order. In particular every sum is sequential, which the compiler may not reorder without fast-math, so the C and Rust baselines are the same computation and can be compared.
- The pointer arguments are `restrict`, which matches what Rust's slices already promise the compiler (a mutable slice does not alias anything). Without it the C code would be compared at a disadvantage.
- `mmb_matmul_ikj` is the version a competent C programmer would write for speed. It is there so the `vs fastest C` column compares `midman-tensor` with something worth beating, not with the slow textbook loop.
- The functions do not allocate. The wrappers in `lib.rs` own all memory.
- `mmb_compiler` returns `__VERSION__`, so a benchmark log says which compiler produced the C numbers. The number depends on it: gcc and clang vectorize these loops differently.

**Benchmarks:** see `tensor_ops.rs`, `nn_layers.rs` and `optim_step.rs`.

**Tests:** `lib.rs` calls every function in this file. A bit-exact test pins the ikj order against the ijk order, and a large-value test pins the softmax's use of the row maximum.

## CI and Workflows
`benchmarks.yml` runs this package by default. `scripts/bench_summary.py` turns the criterion log into the job summary and `bench-results.json`, and `scripts/test_bench_summary.py` tests it against real captured output. The summary shows the C compiler in its header and adds a `vs fastest C` column to every group that has a `baseline-c-*` variant. The JSON gains `meta.c_compiler`, a `c_reference` per group and a `ratio_c` per row; the site's benchmarks page ignores them for now. See `docs/ci-and-workflows.md`.

`ci.yml` runs the unit tests of this package with the rest of the workspace, on `ubuntu-latest`, which compiles the C kernels with gcc. `benchmarks.yml` with `platforms: all` compiles them with clang on `macos-latest` and with gcc on `ubuntu-24.04-arm` as well. The macOS and ARM builds have not been run yet.

## Fixes and Problems

### `Cargo.toml`
- **The `inference` target needed two path dependencies and a lockfile update.** `midman-inference` and `midman-checkpoint` (to write a checkpoint of the random model) were added, and the first build rewrote `Cargo.lock` as version 4 once more; line 3 was set back to 3, and the diff of the lockfile is only the new dependency lines of `midman-bench` and `midman-inference`. `cargo clippy -p midman-bench --all-targets --locked -- -D warnings` passes.
- **`missing_docs` fired on the macro-generated function.** `criterion_group!` expands to an undocumented `pub fn`, so the workspace's `missing_docs = "warn"` failed `clippy -D warnings`. Each bench file now opens with `#![allow(missing_docs)]` and a comment saying why.
- **The first lockfile update bumped `Cargo.lock` to version 4.** Cargo 1.91 rewrote the version 3 lockfile as version 4 when it added criterion's packages, and Cargo 1.75 cannot read version 4, which would have extended the toolchain requirement to every crate. The lockfile is version 3 again, and Cargo 1.91 keeps it that way on later commands. After a `cargo update` with a new Cargo, check that the line still says `version = 3`.
- **Adding `cc` did it again.** The first build after adding the build dependency rewrote the lockfile as version 4 once more. The line was set back to 3 by hand, `cargo metadata --locked` and `cargo test -p midman-foundation --locked` were checked on Rust 1.75 afterwards, and the three new packages (`cc`, `shlex`, `find-msvc-tools`) are in the lockfile.
- **The library target ran as a bench harness.** Library targets are benchable by default, so `cargo bench -p midman-bench -- --warm-up-time 0.3` also passed criterion's options to the library's test harness, which rejected them, and `--benches` still included the library. `[lib]` now has `bench = false`. A plain `cargo bench -p midman-bench`, as `benchmarks.yml` runs it, printed the library's 17 tests as ignored and was otherwise unaffected. Found while running before and after comparisons by hand.

### `lib.rs`
- **Clippy `chunks_exact_to_as_chunks` on a constant chunk size in the softmax test.** The size is now a local variable, which the lint does not flag. See `docs/workspace-cargo.md`, section "Toolchain".

### `tensor_ops.rs`
- **The scalar twins caught an AVX kernel that was slow without LTO.** A local run with LTO off and 16 codegen units showed `midman-tensor` slower than `midman-tensor-scalar` (406 us against 190 us for the Smoke gate product), the opposite of the fat-LTO result. The cause was iterator adapters in the kernel's inner loop; see `kernels_avx.rs` in `docs/midman-tensor.md`. It is fixed, and the same shapes now run at the same speed in both profiles. CI uses the fat-LTO bench profile and would not have shown it.
- **No CI figures for the AVX kernels yet.** The numbers in `docs/midman-tensor.md` come from the sandbox. The first `benchmarks.yml` run with this change gives the reference figures, and the AMD runners are the ones that matter.
- **Diagnosed and fixed: softmax and the broadcast add were slower than a plain loop.** The broadcast add paid for an index walk that moved once per element (365 us against 16 us for a row loop); the softmax paid for strided indexing and for a maximum loop the compiler does not vectorize (75 of 175 us). Both are fixed in `midman-tensor`, and the broadcast add is now level with plain C. See `docs/midman-tensor.md`.
- **The C loop shows the Rust broadcast baseline was not a floor.** The plain Rust baseline for the broadcast add (a `flat_map` over `zip`) is itself 4.35 times slower than the same loop in C, so the 2.39 above understated the gap: `midman-tensor`'s broadcast add is 12.3 times the C loop. The Rust baseline is kept as it is, because it is the one the history of this benchmark is measured against.
- **Open, not diagnosed: the C softmax and SiLU are slower than the Rust baselines.** C takes 165 us against 117 us for softmax and 247 us against 164 us for SiLU, while the C matrix product and broadcast add are faster than their Rust baselines. Both slow cases call `expf` for every value. Whether the two compilers handle that call differently has not been checked. A vectorizable polynomial `exp` written in plain Rust was only 1.1 to 1.4 times faster than libm in a harness, even with AVX2 and FMA, so exp is not where the time is.

### `nn_layers.rs`
- **Diagnosed and mostly fixed: RMSNorm was 13.9 times slower than a plain loop.** Timing its six operations one at a time showed the two broadcast multiplies (153 us) and `mean_axis` (66 us) as the cost, all fixed in `midman-tensor`; it is now 1.3 times the plain loop in the bench run. What remains in some runs is allocator page faults, an open item in `docs/midman-tensor.md`.

### `model_step.rs`
- **First version had no `unit-*` convention.** The forward pass was named `baseline-forward`, so the summary showed `4.06x` with a failure badge for backward costing four forward passes, which is expected. Forward-only variants are now `unit-forward` and get a plain multiple.

### `optim_step.rs`
- **Diagnosed and partly fixed: AdamW was 1.45 times slower than the plain-loop baseline.** The early-exit gradient check was 28 of 77 us; it is now a single vectorizable pass and the step is 1.33 times faster at 65,536 values. See `docs/midman-optim.md`.
