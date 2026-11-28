# midman-tensor

## Overview
A from-scratch tensor library with reverse-mode automatic differentiation, written for MidMan and used by nothing else. It has no dependencies except `midman-foundation`. It runs on the CPU only.

A `Tensor` is an immutable, reference-counted block of `f32` values with a shape, stored dense and row-major. Cloning a tensor copies a pointer. Every operation returns a new tensor. When any input of an operation tracks gradients, the result records its inputs and a backward closure, and `Tensor::backward` walks that graph in reverse to compute the gradient of a scalar loss with respect to every gradient-requiring leaf. A `Parameter` is a named leaf the optimizer can update in place.

Why it exists: the project decision is to build the tensor, autograd and kernel layers in-house instead of building on a framework. A reference implementation on the CPU comes first because it can be tested completely, and every later backend has to match it.

**What the model needs, and what is here.** The gradient checks cover each operation a Llama-style decoder block uses: embedding lookup, RMSNorm built from primitives, rotary embeddings, causal attention with grouped-query sharing, the SiLU-gated MLP, residual connections, a tied output head and cross-entropy.

**Operations a future backend must provide.** The surface is small on purpose:

| Group | Operations |
| --- | --- |
| Matrix products | three kernels: `A*B`, `A*B^T`, `A^T*B`, applied per batch. Scalar loops are the reference; the optional `avx` feature adds AVX kernels for x86_64 with the same bits |
| Elementwise | `add`, `sub`, `mul`, `div` with broadcasting; `scale`, `add_scalar`, `neg`, `exp`, `ln`, `sqrt`, `powf`, `tanh`, `sigmoid`, `relu`, `silu`, `gelu` |
| Reductions | `sum_all`, `mean_all`, `sum_axis`, `mean_axis`, `softmax`, `log_softmax`, `cross_entropy` |
| Data movement | `reshape`, `permute`, `transpose`, `narrow`, `concat`, `repeat_interleave`, `embedding` (gather, with scatter-add backward) |

Every backward pass is written in terms of the same kinds of kernels (for example, the backward of `matmul` is two more matrix products), so a backend that implements the forward set gets autograd for free.

**Limits.**
- CPU and `f32` only. There is no device abstraction yet and no GPU design. When a second backend arrives, the tensor storage has to be generalized, and every operation will need a kernel for it.
- The default kernels are plain single-threaded loops, written so the compiler can vectorize them. They are the reference first and fast second. The only intrinsics are the optional AVX matrix-product kernels behind the `avx` feature (see `kernels_avx.rs`); nothing uses threads, and there is no NEON or AVX-512 kernel. `docs/midman-bench.md` has the measured speed, including a comparison with plain C.
- Zero-sized axes are rejected. No operation needs them yet, and rejecting them keeps every kernel free of empty-slice cases.
- There are no in-place operations. `reshape` shares data with its input; `permute`, `narrow` and the rest copy.
- There is no no-grad mode. Use `Tensor::detach` or a plain `Tensor::from_vec` to run without building a graph.
- `Tensor::backward` consumes the tensor and cannot be called twice on one graph.

## Modules

### `lib.rs`
**What it does:** Crate root. Declares the modules and re-exports `Tensor`, `Grads` and `Parameter`, and `set_threads`, `threads`, `with_threads` and `available_threads` from `parallel.rs`. The crate docs include a runnable example that differentiates a sum of squares.

**Decisions:**
- The crate has one Cargo feature, `avx`, off by default. `lib.rs` carries the only opt-out from the workspace's `unsafe_code = "deny"`, written as `cfg_attr(all(feature = "avx", target_arch = "x86_64"), allow(unsafe_code))`, so a default build still denies unsafe code and the exception shows in one line, as `docs/RUST_AND_CRATE_GUIDELINES.md` in mid-engine asks. The allowance covers the whole crate when the feature is on; the unsafe code itself is all in `kernels_avx.rs`.
- `kernels` is public so that benchmarks can read the backend and switch it. The kernels themselves stay crate-private.

### `shape.rs`
**What it does:** Shape arithmetic shared by every operation: element counts, row-major strides, NumPy-style broadcasting (`broadcast_shapes`), negative-axis handling (`normalize_axis`), the zero-axis check, the `(outer, len, inner)` split used to walk any axis, row-by-row iteration over strided offsets (`for_each_row`, `for_each_row2`), `sum_to_shape` (the adjoint of broadcasting) and `permute_data`.

**Design notes:**
- Broadcasting is implemented once, with stride 0 on stretched axes, and every elementwise operation and its backward pass reuse it.
- `sum_to_shape` is what turns a gradient at the broadcast output shape back into a gradient at each operand's own shape.
- Broadcast and permuted layouts are walked one row at a time, a row being a run along the last axis. The index moves once per row and not once per element, and the caller's loop over a row is a plain loop over slices that the compiler can vectorize. The earlier walk moved the index once per element and made a broadcast add about 12 times slower (365 us against 29 us for `[256, 512] + [512]`).
- The per-element walkers `for_each_offset` and `for_each_offset2` remain in test builds only. They are the reference that the row walkers, and the operations built on them, are checked against bit for bit.
- `sum_to_shape` adds each output element's contributions in the same order as before (row-major order of the gradient), so no gradient changed by a single bit.
- The functions that take or return an axis accept negative values counted from the end, so model code can write `softmax(-1)`.

### `tensor.rs`
**What it does:** The `Tensor` type, its constructors (`from_vec`, `scalar`, `full`, `zeros`, `ones`, `uniform`, `randn`), accessors (`shape`, `rank`, `numel`, `id`, `data`, `item`), gradient tracking (`leaf_requiring_grad`, `detach`, `tracks_grad`) and the `Grads` map that `backward` returns.

**Design notes:**
- A tensor is `Arc<Inner>`. `Inner` holds the shape, the data (itself an `Arc<Vec<f32>>`, so views can share it), a unique id, the leaf flag and an optional graph node.
- Gradients are keyed by tensor id, not by pointer, so a parameter that is cloned into many places still has one gradient.
- `Grads` holds only leaf gradients. Intermediate gradients are dropped as soon as they have been used.
- `Inner` has a hand-written iterative `Drop` (see Fixes and Problems).

### `autograd.rs`
**What it does:** `make_op`, which every operation uses to create its result, and `Tensor::backward`.

**Design notes:**
- The graph is built eagerly. If no input tracks gradients, `make_op` drops the backward closure and returns a plain constant, so inference builds no graph.
- `backward` walks the graph with an iterative depth-first search, so graph depth is not limited by the call stack, then processes nodes in reverse order. Gradients that reach a tensor from several uses are summed.
- Each backward closure receives a flag per parent saying whether that parent needs a gradient, so constants such as masks and index tensors cost nothing.
- The engine is tested with hand-written closures, separately from the real operations, including a tensor used twice, a diamond-shaped graph and a 20,000-node chain.

### `param.rs`
**What it does:** `Parameter`, a named trainable leaf. `tensor()` hands out a gradient-tracking handle for a forward pass, `update()` changes the values in place, and `set_data()` replaces them (for loading a checkpoint).

**Design notes:**
- `update` edits in place when nothing else holds the parameter, which is the case once the step's graph has been dropped. If a live graph still references the old values, they are copied first so that graph keeps the values it computed with. The parameter's id survives the copy.
- `Tensor::backward` consuming its tensor is what normally lets the graph drop before the optimizer step.

### `ops_elementwise.rs`
**What it does:** `add`, `sub`, `mul`, `div` with broadcasting, `scale`, `add_scalar`, `neg`, and the unary functions `exp`, `ln`, `sqrt`, `powf`, `tanh`, `sigmoid`, `relu`, `silu` and `gelu` (tanh approximation).

**Design notes:**
- `add` and `sub` sum the output gradient straight back to each operand shape. `mul` and `div` evaluate each operand's partial derivative per element pair, then sum to the operand shape.
- Unary operations keep their output so derivatives such as `sigmoid` and `tanh` reuse it.
- `sigmoid` is written so large negative inputs do not overflow.
- The GELU constant is checked against its definition by a test.
- A row of a broadcast result has one of three forms on the last axis: two slices, a slice and one value, or one value and a slice. Each is a plain loop over zipped slices. Any other stride pattern takes a general strided loop. The same loops written over iterator adapters (`copied`, `repeat`, nested `zip`) were vectorized only under fat LTO and ran at a tenth of the speed with 16 codegen units, so the helpers take slices and scalars.
- `binary_op` and `binary_grads` are generic over their arithmetic, so each operation gets its own copy of the loops with the arithmetic inlined, and no function pointer is called per element.

### `ops_reduce.rs`
**What it does:** `sum_all`, `mean_all`, `sum_axis` and `mean_axis` (with `keepdim`), `softmax`, `log_softmax` and `cross_entropy`.

**Design notes:**
- Softmax and log-softmax subtract the row maximum first, so large logits do not overflow. A test uses logits of 1000.
- `cross_entropy` works from the logits directly with the log-sum-exp form and takes the mean over rows. Its gradient is `(softmax - one_hot) / N`.
- `sum_all` accumulates in `f64`, which keeps long sums accurate.
- Softmax over any axis works through the shared `(outer, len, inner)` index split, so attention does not need transposes.
- When the reduced axis is the last one, which is the common case, `sum_axis` and `softmax` and their backward passes work on contiguous slices. Every sum is added in the same order as in the strided loop, so the results are bit-for-bit the same. Tests compare against the strided loop on every axis. `log_softmax` still uses the strided loops; it has not been measured.
- With fast math on and AVX2 and FMA available, the forward softmax over a contiguous axis and the cross-entropy (forward and gradient) use the vectorized exponential of `fastexp.rs` instead of `expf`; the backward softmax needs no exponential. Everything else here is as below.
- The rows of a softmax over the last axis (forward and backward) and the rows of `cross_entropy` (forward and backward) are shared over the threads (see `parallel.rs`). The loss of each row is computed on the threads and the mean is added up in row order on one thread, so the loss is the same bits for every count. `log_softmax` and the strided softmax are not shared.
- The softmax maximum is a `fold`, not a `for` loop with a running maximum. The compiler vectorizes the first form and not the second, and the difference was 75 of the 175 microseconds of a `[256, 128]` softmax.

### `parallel.rs`
**What it does:** Shares work over threads without changing a result. `set_threads(n)` sets how many threads one operation may use (1 to 256, default 1), `threads()` reads it, `available_threads()` is what the machine offers, and `with_threads(n, f)` sets it for the calling thread only while `f` runs, so tests and benchmarks can compare counts side by side. Inside the crate `par_rows` cuts a block of rows into runs of whole rows, as even as possible, and runs each on its own scoped thread (the first on the caller's thread); `par_rows_with` takes the thread count and the minimum of work explicitly.

**Decisions:**
- Rows only. Everything shared here is a block of rows that are each computed alone from read-only inputs: the rows of a product, the rows of a softmax, the rows of a cross-entropy, the matrices of a batched product. The same code computes each row in the same order whatever the count, so the output is the same bits for 1 thread and for 64. Nothing is added up across threads: the cross-entropy loss is computed per row on the threads and then summed in row order on one.
- The default is 1 thread, so a program that never calls `set_threads` runs exactly as before. `Train` has an input for it and `--threads` on the `train` example (0 means all the machine offers).
- Work below 2^18 multiply-adds (a few hundred microseconds at the measured 20 GFLOP/s) stays on the calling thread: starting a thread costs tens of microseconds. An exponential counts as 8 multiply-adds for this. The value is a guess; the effect of changing it is speed only.
- A run executes with the thread setting at 1 (also on the spawned threads), so an operation called inside a run never starts threads inside threads.
- Scoped threads are started for each operation and not kept in a pool. On the one-core sandbox 4 threads cost nothing measurable (1,475 and 1,429 tokens a second with 1 thread, 1,500 and 1,490 with 4, Tiny preset, batch 8 by 256), so the cost of starting them is small next to a step; whether it matters at 4 real cores is for the first `Train` run with `threads` to show, and a pool is the change to make if it does.
- Not shared yet: the elementwise operations, the rotary embedding, RMSNorm, the transposed copy inside `A*B^T`, the optimizer, the zero-filled allocations. They are the rest of the step (see Measured) and are shared when a measurement says they should be.

**Measured** with `valgrind --tool=callgrind` on the Tiny preset (1,315,968 parameters, vocabulary 4,096), one sequence of 256 tokens, three training steps, AVX kernels, fat LTO, on the sandbox (instructions, not time): 2.77 billion in all, of which the matrix kernels 54 percent (`A*B` 36 percent, `A^T*B` 18 percent; `A*B^T` runs through `A*B`), exponentials 16 percent (in the cross-entropy and in the attention softmax, about half each), zero-filled allocation 8 percent, and the rest, 22 percent, in the elementwise operations, the rotary embedding, the norms, the copies and the optimizer. By time, on a batch of 8 by 256, the forward pass is about a third of a step, the backward pass two thirds, and gathering the gradients, clipping and the optimizer under half a percent. So the work that is shared is about 70 percent of the instructions; with that share at 4 cores the step cannot be more than about 2.1 times faster (my estimate, not a measurement), and sharing the elementwise parts as well is what would take it further. The sandbox has one core, so the speedup itself is measured on GitHub.

**Tests:** 10 in the file. Runs are cut as evenly as possible and in order (10 rows on 4 threads are 3, 3, 2, 2; 3 rows on 8 threads are 3 runs); one thread, one row, or work under the minimum is one call; work exactly at the minimum is shared; every row is written once for 6 thread counts and 8 row counts; a zero row length is one call; a run sees one thread, with the process-wide setting at 3, so nested calls stay put; `with_threads` sets and restores on its own thread only and restores after a panic; a panic in a run reaches the caller. The tests that touch the process-wide setting hold a lock so they do not meet. A mutation pass over this file and its users (12 changes: a first row that advances too far, remainder rows dropped, the minimum made exclusive, workers that keep the process-wide setting, rows read from the start in the product, in the transposed product, in the softmax and in the loss, a restarting matrix index, a wrong choice between sharing matrices and sharing rows) found one gap, the workers keeping the setting, which a test now covers. Two changes survive by being equivalent in results: the shortcut for a run that is the whole of `C` in `A^T*B` (it only skips a copy) and the choice between sharing matrices and sharing rows in a batched product (it only changes how many threads are busy).

### `kernels.rs`
**What it does:** The three matrix-product kernels (`C += A*B`, `C += A*B^T`, `C += A^T*B`) and the choice of implementation. The `scalar` module holds the plain loops, which are the reference every other backend must match bit for bit and are always compiled. The functions the rest of the crate calls try the AVX kernels first when the `avx` feature is on and fall back to the scalar ones. The public items are `Backend`, `backend()`, `set_force_scalar()`, `set_fast_math()`, `fast_math()`, `fast_math_active()` and `fast_exp_active()`.

**Decisions:**
- Dispatch is checked at run time, once per product, with `is_x86_feature_detected!("avx")` (the standard library caches the answer), so one binary runs on a CPU without AVX, such as the 2010 MacBook.
- `set_fast_math(true)` is a second process-wide atomic switch, off by default: the dispatching kernels then try the fused multiply-add flavor of the AVX kernels first (see `kernels_avx.rs`), then the exact AVX flavor, then the scalar loops. Unlike `set_force_scalar` it changes the numbers, so it is not flipped casually: lib tests never touch it (they run side by side and some compare bits with the scalar kernels), and the one test that does is alone in its own file, `tests/fast_math.rs`. The thread count is read on the calling thread and the mode is a plain atomic, so the worker threads of a shared product see the same mode, and the answer is the same for every thread count in either mode.
- `set_force_scalar` is a process-wide atomic switch that exists so a benchmark can time both backends in one process. The results are bit-identical either way, so flipping it while other threads multiply matrices changes their speed and nothing else.
- `A*B^T` still copies `B` into a transposed temporary and calls the `A*B` kernel, so it gets the AVX kernel too. See `ops_matmul.rs` for why it is not a dot product per element.
- The kernels moved here from `ops_matmul.rs` unchanged.
- Each product has a threaded form, `gemm_nn_with`, `gemm_nt_with` and `gemm_tn_with` (the plain names use the current thread setting), that shares the rows of `C` in runs and calls the serial dispatching kernel on each. `A*B`: a run reads its rows of `A`. `A^T*B`: a run copies its columns of `A` into a small matrix of its own first (the copy is a fraction of a percent of the product) and computes its rows of `C`. Every element of `C` is still added up from `A[p][i] * B[p][j]` for `p` in ascending order, so the bits are the scalar kernel's for every thread count. `A*B^T` makes its transposed copy of `B` once and shares the product.

**Tests:** The dispatching kernels give the scalar answer bit for bit on whichever backend is active, and the force switch selects the scalar backend and restores the automatic choice. The existing `ops_matmul.rs` tests exercise the dispatching functions. Two more cover the threaded forms: the three products on 6 thread counts (1, 2, 3, 4, 7, 16) and 5 shapes big enough to be shared (rows not a multiple of the count, fewer rows than threads, one row) give the scalar answer bit for bit, and the products add to a `C` that is not zero in the same way.

### `kernels_avx.rs`
**What it does:** AVX versions of `C += A*B` and `C += A^T*B`, compiled only with the `avx` feature on x86_64, in two flavors generated from the same code by one macro: `exact` (the plain names at the top of the module) and `fused`. Both share one routine that reads `A` through a row stride and a column stride, so the transposed form needs no second kernel. The fused flavor is used only when the program asks for it with `kernels::set_fast_math`.

**Decisions:**
- The exact flavor is AVX, not AVX2 and not FMA. It needs only 256-bit float loads, broadcasts, multiplies, adds and stores plus masked loads and stores, all of which are AVX. A fused multiply-add rounds once where the scalar loop rounds twice, and would change the last bits of every result, so the exact flavor uses a separate multiply and add, and the project's default speed-ups stay bit-identical to the scalar loops.
- The fused flavor (2026-11-02, after the user said speed from SIMD was wanted) is the same code with `_mm256_fmadd_ps`, compiled with the AVX and FMA target features, and needs both on the CPU. It does half the instructions for the same flops. Each product step is rounded once, so its results are not the scalar kernel's, but they are exactly those of a sequence of `f32::mul_add` in ascending `p`, which the tests compare with bit for bit, and so they do not depend on the tile shape, the thread count or the run. The two flavors differ in one line (`madd_exact`, `madd_fused`); a macro generates a module of each so the tile code is not copied.
- It is opt-in and process-wide: `kernels::set_fast_math(true)`, off by default, `fast_math_active()` says whether the fused kernels are really in use (they are not without the `avx` feature, without AVX and FMA on the CPU, or with the scalar kernels forced). A computation on a CPU without FMA falls back to the exact flavor, so a run with it on is portable but not the same run on every machine.
- Each element of `C` starts from its current value and adds `A[i][p] * B[p][j]` for `p` in ascending order, exactly as the scalar loop does, so every result is bit-for-bit the scalar one.
- The kernel keeps a tile of `C` in registers across the whole inner loop instead of reading and writing `C` for every `p`. A full tile is four rows by sixteen columns: eight accumulators of eight lanes. Columns left over after the sixteen- and eight-wide tiles use masked loads and stores, so nothing outside the matrices is read or written. Rows left over after the four-row tiles use tiles of three, two or one row.
- The tile loops are plain index loops over constant bounds, not iterator adapters; see Fixes and Problems for what the adapters cost without LTO.
- The tile shape was chosen to fit the sixteen vector registers with room for the `B` vectors and the broadcast, and to give eight independent add chains. The generated code was not inspected for spills, and other tile shapes were not measured.
- The public-facing wrapper validates that the three slices have exactly the lengths of the shapes, and otherwise returns `false` without writing, so the scalar kernel handles unusual inputs with its old behavior (including its panic on a zero-sized dimension). Only after that does it enter the `unsafe` kernel, in one block with a SAFETY comment; each `unsafe fn` has a `# Safety` section.
- Not done, and not measured: cache blocking or packing for matrices much larger than the current shapes (`B` is read with a stride of one row per step), an AVX-512 kernel, and a NEON kernel for aarch64. aarch64 builds keep the scalar kernels, which the compiler vectorizes with NEON.

**Fused flavor, measured** on 2026-11-02 in the sandbox (the same virtualized Xeon, one noisy CPU, release build with fat LTO): a whole Tiny training step of 8 by 256 tokens on one thread ran at 836 to 860 tokens/s with the exact kernels (mean 846) and 1,004 to 1,076 with the fused ones (mean 1,049): 1.24 times as fast, 1.17x to 1.29x in single pairs. That clears the rule of the project's optimization notes (a release-measured gain of at least 10 percent). The kernel-level figure and the figure on a GitHub runner are to come from `benchmarks.yml`, whose matrix-product groups and `full-step` groups now have `-fma` twins, and from a `Train` run with `fast_math` on.

**Benchmarks:** Sandbox numbers from a release build with fat LTO, 2026-10-17, on a virtualized Xeon at 2.1 GHz with one noisy CPU, so read the ratios, not the microseconds. Review date: 2027-01-17. These are to be replaced by the figures from `benchmarks.yml` once it has run with this change.

| Case | Scalar | AVX | Speedup |
| --- | --- | --- | --- |
| square 32 | 13.8 GFLOP/s | 47.5 GFLOP/s | 3.45x |
| square 96 | 19.7 | 58.2 | 2.95x |
| square 192 | 15.9 | 49.1 | 3.09x |
| square 384 | 16.2 | 44.2 | 2.72x |
| Smoke gate 128x64x176 | 19.7 | 57.5 | 2.92x |
| Smoke head 128x64x256 | 16.4 | 55.1 | 3.36x |
| Tiny up 32x128x352 | 16.3 | 56.8 | 3.48x |
| Tiny down 32x352x128 | 17.0 | 59.1 | 3.48x |
| attention scores, T=32 | 14.1 | 49.0 | 3.48x |
| attention scores, T=128 | 18.3 | 50.2 | 2.75x |
| forward and backward of the four linear shapes | 13.5 to 16.8 | 32.4 to 47.3 | 2.40x to 3.01x |
| Smoke training step (b4, t32) | 7.5 to 7.6 ms | 3.8 ms | 1.93x to 2.02x |
| Tiny training step (b1, t32) | 33.1 to 33.7 ms | 21.5 to 21.7 ms | 1.54x to 1.55x |

The same harness with LTO off and 16 codegen units (the weak profile) gives the same AVX speeds, 45 to 57 GFLOP/s on the square sizes and the Smoke gate, and a 2.81x faster Smoke step and 1.69x faster Tiny step. The matrix products show larger speedups there (3.1x to 8.1x) only because the scalar kernel is slower in that profile.

A Smoke training step of six updates ended on the same loss bits for both backends, and so did a Tiny one. The ignored overfit test printed `loss 5.5674 -> 0.0005, accuracy 1.000` on both and took 2.52 s on the scalar kernels and 1.29 s on AVX.

**Tests:** Fourteen tests in the file (six for the exact flavor and eight for the fused one). Fused flavor first: its two kernels are compared bit for bit with a loop of `f32::mul_add` over the same remainders as above (heights 1 to 9, widths 1 to 41, inner sizes 1, 2, 7 and 33, and 0 for the transposed form); the shapes of the Smoke and Tiny presets, up to a 256 by 128 by 4,096 product; signed zeros, infinities and NaN; guard values around `C`; slice lengths that do not match; the check that it differs from the exact flavor in more than a quarter of the elements of a 64 by 128 by 64 product, and only by rounding (below 1e-5 of the sum of the terms' sizes); and that it needs FMA as well as AVX. A test of the whole mode is `tests/fast_math.rs`. A mutation pass over the fused flavor and its dispatch is described there. For the exact flavor: The `A*B` and `A^T*B` kernels are compared with the scalar kernels bit for bit for every height from 1 to 9 and every width from 1 to 41 (which crosses every tile and every masked tail), for four inner sizes, starting from a nonzero `C`, on values of mixed magnitude so a change in summation order shows in the low bits. Others cover the shapes of the Smoke and Tiny presets plus a head 259 wide, signed zeros, infinities and NaN, guard values on both sides of `C` that must survive the masked tail, and slice lengths that do not match the shapes. The suite was mutation-tested: ten plausible bugs were injected one at a time (a shifted tail mask, a wrong leftover-row tile, the inner index run backwards, swapped strides in the transposed form, an unmasked tail store, accumulators that ignore the starting `C` in either tile, a dropped length check in either wrapper, a skipped eight-wide tile) and every one made a test fail.

### `fastexp.rs`
**What it does:** A vectorized `exp` and the row operations built on it, compiled only with the `avx` feature on x86_64 and used only in the fast-math mode (`kernels::set_fast_math`) on a CPU with AVX2 and FMA (`kernels::fast_exp_active()` says when). `exp_scalar` is the function for one number; `exp8` does eight at a time with exactly the same operations, so lane `i` of a result is `exp_scalar` of lane `i` of the input. On top: `exp_sum_into(row, max, dst)` (`dst[i] = exp(row[i] - max)` and the sum), `exp_sum(row, max)` (the sum alone) and `div_mul(row, sum, scale)` (`row[i] / sum * scale`). `ops_reduce.rs` calls them for the softmax over a contiguous axis (forward), for the cross-entropy (forward) and for its gradient (the exponentials are made once, kept in the output row and turned into the gradient in place; the exact path makes them twice).

**Decisions:**
- The method is the usual one: `x = n ln 2 + r` with `n ln 2` taken in two parts so `r` keeps its bits, a degree-6 polynomial for `e^r`, and `2^n` built directly in the exponent bits. The constants are the widely used single-precision ones; they were checked here only by the accuracy test below.
- Not the bits of the library's `expf`. The results are within 3e-7 of the true value relative (measured against `f64`), about 2 units in the last place, and the function flushes to zero near `2^-127`, a little before `expf` reaches the subnormals. That is why it is part of the opt-in mode and the default path is untouched.
- Argument clamp to `[-88.376, 88.376]` so the exponent field stays in range. A NaN passes through the clamp and the result is NaN; `-inf` gives the clamp's small value, not 0, which is below 1e-37 and has no effect on a softmax.
- The sum has a defined order: eight partial sums (lane `l` takes elements `l`, `l + 8`, ...), added as `((0+1)+(2+3)) + ((4+5)+(6+7))`, then the elements after the last whole vector one by one. A different order from the exact path's one running sum, so a fast-math softmax or loss differs from the exact one in the last bits; but the order is fixed, so it is the same bits for every row position, every thread count and every run.
- The elements after the last whole vector are done with `exp_scalar`, which is bit-for-bit the vector code, so a row's result does not depend on its length modulo 8 except through the sum order.
- The safe wrappers check for AVX2 and FMA with an assertion, so a call on a CPU without them panics, and the callers use `fast_exp_active()` first. The `unsafe` is in four places (`exp8`, `sum8`, `exp_sum_impl`, `div_mul_impl`), each a `target_feature` function with a SAFETY note at its call.
- Not vectorized yet: the sigmoid of SwiGLU (`ops_elementwise.rs`), `log_softmax` and the strided softmax. The natural logarithm in the loss is one per row.

**Measured** in the sandbox on 2026-11-02, same virtualized CPU, release build with fat LTO, a whole Tiny training step of 8 by 256 tokens on one thread, alternating the two modes: exact 1,276, 1,310 and 1,279 tokens/s; fast math (the fused kernels and this exponential) 1,654, 1,723 and 1,826: 1.35 times as fast on average (1.30x to 1.43x in single pairs), against 1.24 for the fused kernels alone measured earlier (the sandbox's speed drifts, so only the ratios are comparable). The `expf` of the library was a seventh of the instructions of a step; the exponential's share of the gain is about 10 points.

**Tests:** 9 in the file. Exp of 0 is exactly 1; the scalar function is within 3e-7 of the true value on a grid of 300,000 points over `[-87.3, 20.7]` and at powers of two near zero; for arguments up to 0 it never exceeds 1 and does not fall as `x` rises (to within 2.5e-7); out-of-range arguments are clamped and a NaN stays a NaN; eight lanes equal the scalar function bit for bit on 20,000 random vectors and on the edge values (0, -0, the clamps, infinities, 1e30); the row sum and values equal a scalar definition of the documented order for 52 row lengths including 0 and lengths that are not multiples of 8, and `exp_sum` equals `exp_sum_into`'s sum; the sum is the sum of the stored values to 1e-5 and a softmax built from it sums to 1; `div_mul` is a division then a multiplication on every element; slices of different lengths are refused. `tests/fast_math.rs` checks that the softmax, the loss and the loss gradient each use it (on 40 small inputs for the loss, because one rounded mean can agree by luck), that each is within rounding of the exact value (so a result that merely differs is not enough), and that all of it is the same bits on 2, 5 and the earlier thread counts. **Mutation pass**, 12 changes: the two vector clamps with their operands swapped (which would turn a NaN into the largest argument), the order of the lane sum, the division and multiplication of `div_mul` swapped, a polynomial constant, a value stored after the last whole vector, the rounding of the exponent in the scalar function, the softmax, the loss and the gradient never taking the fast path, the gradient's scale dropped, and the softmax scaled wrongly. All 12 are caught. The two clamp changes were first missed because the edge-value list had no NaN; it has now. Two of the changes first matched no text because `cargo fmt` had reflowed the lines, and were rewritten.

### `ops_matmul.rs`
**What it does:** `Tensor::matmul` and its gradients. The kernels it calls live in `kernels.rs`.

**Supported forms:** `[.., m, k] x [k, n]` (a linear layer: one matrix applied at every leading position) and `[b.., m, k] x [b.., k, n]` (batched matrices, for example attention scores).

**Design notes:**
- Forward uses `A*B`. The backward pass uses `A*B^T` for the left operand's gradient and `A^T*B` for the right operand's gradient.
- `A*B^T` copies `B` into a transposed temporary and runs the `A*B` kernel. The alternative, one dot product per output element, is a strictly ordered float sum that the compiler may not vectorize. It ran at 3.6 to 5.2 GFLOP/s against 16 to 20 for the other two kernels, and an AVX2 and FMA build did not change that. Each output element still adds its products in the same order, so the gradients are bit-for-bit those of the dot-product form: six training steps were compared on every loss, every gradient and every updated parameter. The kernel needs its output to start at zero, as it does at every call site, and a debug assertion checks that.
- For the linear-layer form, the right operand's gradient is a single product over all flattened leading positions, which sums the batch contributions correctly.
- The scalar kernels in `kernels.rs` are the reference for any other backend.
- A batched product shares its matrices over the threads when there are at least as many matrices as threads (one matrix to a thread, each by the serial kernel); with fewer, the matrices are done one after another and the threads share the rows inside each product. The single-matrix form shares the rows of the product. Either way each matrix is computed by the same kernel on the same inputs.

### `ops_shape.rs`
**What it does:** `reshape` (shares data), `permute`, `transpose`, `narrow`, `concat`, `repeat_interleave` and `embedding`.

**Design notes:**
- `permute`'s backward applies the inverse permutation. `narrow` and `concat` are each other's backward.
- `repeat_interleave` repeats each entry in place (`[a, b]` with 2 becomes `[a, a, b, b]`). Grouped-query attention uses it so that consecutive query heads share one key/value head.
- `embedding` takes the indices as a separate slice and shape, not as a tensor, because token ids are integers and carry no gradient. Its backward scatter-adds into the table, so repeated ids accumulate. Out-of-range ids are an error.

### `check.rs`
**What it does:** `grad_check`, which compares autograd's gradients with central finite differences, and `GradCheckReport` with `assert_within` for tests.

**How it works:** The function under test may return any shape. It is reduced to a scalar by a fixed random weighting so that every output element matters. Each input element is perturbed by plus and minus `eps` (default `1e-2`) and the numeric slope is compared with the analytic gradient, using an error scaled by `max(1, |analytic|, |numeric|)`.

**Design notes:**
- Tolerances are loose for `f32` (`2e-2` scaled error in the tests) and the inputs are chosen to avoid kinks and domain edges. A real gradient bug produces errors of order 1.
- The checker itself is tested: it passes correct gradients and fails a deliberately wrong one.
- Later crates (layers, the model) use the same function.

### `tests/grad_ops.rs`
**What it does:** 22 gradient checks. One group covers each operation across its supported shapes and broadcast patterns. The rest cover compositions: a two-layer perceptron, RMSNorm from primitives, causal attention, grouped-query attention, rotary embeddings, a tied-embedding language-model head, and a gated MLP block with a residual.

**Design notes:**
- Behavior checks sit beside the gradient checks: RMSNorm output has unit RMS, causal attention ignores future positions, rotary embeddings preserve vector length.
- The suite was mutation-tested. Eight plausible backward-pass bugs were injected one at a time (a flipped softmax sign, scatter-add replaced by assignment, unbroadcasting that overwrites instead of summing, a missing `1/N` in cross-entropy, a dropped factor in the `powf` and GELU derivatives, a wrong operand in the matmul gradient, and a skipped inverse permutation). Each made at least one test fail.

### `tests/fast_math.rs`
**What it does:** One test of the whole fast-math mode: the default is off; with it on, a forward and backward pass through a small attention head, a loss, a batched product and a linear layer gives the same bits for 1, 2, 3, 4 and 7 threads and for two runs; with it off again the exact results come back; and the fused kernels, where active, change the bits (and where the machine cannot run them, nothing changes), while the loss stays within 1e-4 of the exact one.

**Design notes:**
- The mode is process-wide, so the file has a single test: a second test beside it would see the mode change under it.
- The check that the fused kernels change the bits only runs when they are active, so the test passes on a CPU without FMA, and checks there that nothing changed.
- **Mutation pass** (8 changes, over the fused flavor and its dispatch): the fused multiply-add replaced by the separate one, with its operands swapped, the fused flavor given the exact multiply-add, the `A*B` or the `A^T*B` dispatch never taking the fused path, the `A*B` dispatch always taking it, `fast_math_active` ignoring the scalar switch, and the switch inverted. All 8 are caught. A first run of the pass left three alive (the two dispatches that never take the fused path, and the scalar switch), because the test then compared one chain in which every product used the fused kernels or none did; it is now also run per product (forward, input gradient, weight gradient) and with the scalar kernels forced under fast math. Writing that test found one more thing: with the gradient of a plain `sum` every upstream gradient is 1.0, a product with 1.0 is exact, and the fused and exact kernels give the same bits for the input gradient, so the test weights each output with a random tensor first.

### `tests/threads.rs`
**What it does:** 6 tests that the operations which share their work give the same bits for 2, 3, 4, 7 and 16 threads as for 1, forward and backward: a linear layer's product and both gradients, a batched product with 24 matrices (more than the threads), one with 2 (fewer), a softmax, the cross-entropy loss and gradient, and a chain (scores, softmax, values, projection, loss) shaped like an attention head. Each case is big enough to be shared and has a row or matrix count that is not a multiple of the thread counts.

**Design notes:**
- It uses `with_threads`, which sets the count for the calling test only, so the tests can run side by side.
- The chain case is small for its softmax (under the minimum of work, so that step stays on one thread); the other cases cover each operation by itself above the minimum.

## CI and Workflows
The workspace workflows in `.github/workflows` cover this crate through the package dropdown. See `docs/ci-and-workflows.md`.

## Fixes and Problems

### `shape.rs`
- **The per-element index walk was the main cost of every broadcast.** Timing the stages of RMSNorm one at a time showed each broadcast multiply costing 77 us for 32,768 values, where the same work as a row loop costs 5 to 6 us. A broadcast add of `[256, 512] + [512]` took 365 us against 16 us for a plain row loop; through the row walker it takes 29 us, level with a plain C loop at 26 us. The same walk also served the backward pass of every broadcast, `sum_to_shape` and `permute_data`, and all four now go row by row. Tests compare each of them with the old per-element walk bit for bit, over shapes that cover every mix of kept and stretched last axes, and a mutation run (a missing carry reset, a dropped accumulation, a wrong stride) was caught each time.

### `ops_elementwise.rs`
- **The first version of the row helpers was fast only under fat LTO.** They took iterators (`copied`, `repeat`, nested `zip`). A benchmark run with LTO off showed no speed-up at all, and a harness reproduced it: 374 us against 32 us for slices, at 16 codegen units. Marking the helpers `#[inline]` did not help; a callgrind profile showed scalar code at about 28 instructions per element. They take slices and scalars now, and are fast under both profiles.
- **A function pointer was called per element.** `binary_op` took its arithmetic as `fn` pointers. It is generic now.

### `ops_reduce.rs`
- **`mean_axis` over a short last axis was slow.** It cost 66 us for 32,768 values (a `[512, 64]` input) because the general loop went through one-element chunks. The contiguous path takes 8 us, level with a plain loop, with the same bits.
- **The softmax maximum loop cost 75 microseconds.** A `for` loop with a running maximum is not vectorized by the compiler, and the equivalent `fold` is. Found by counting instructions per source line with callgrind, which showed about 7 per element in `f32::max`. A softmax over `[256, 128]` went from 182 to 103 us in the harness.

### `kernels.rs`
- **The kernels moved here from `ops_matmul.rs`, unchanged.** The scalar loops, the transposed-`B` form of `A*B^T` and their documentation are the same; the only addition is the run-time choice between them and the AVX kernels.

### `kernels_avx.rs`
- **The scalar matrix kernels were the cost of a training step.** A callgrind profile attributed about 71 percent of a Smoke step's instructions to them and their backward closures, and the scalar `A*B` kernel ran at 14 to 20 GFLOP/s in the sandbox. The AVX kernels run at 32 to 59, and a whole step is 1.5 to 2.0 times faster. How much of that comes from the wider vectors and how much from keeping `C` in registers was not separated.
- **The first version was fast only under fat LTO.** The tiles were written with iterator adapters (`iter_mut().enumerate()` and `zip`). With LTO off and 16 codegen units, `Zip::new` was not inlined, which forced the accumulators onto the stack, and the kernel ran at 8 GFLOP/s, slower than the scalar kernel, against 46 to 59 under fat LTO. The disassembly showed 20 calls to `Zip::new` inside the kernel. The tiles are plain index loops over constant bounds now, with no calls in the kernel, and run at the same speed in both profiles. This is the same trap as the one under `ops_elementwise.rs`. The local benchmark run under the weak profile is what showed it; the first CI run would not have, because it uses fat LTO.
- **Open: the Tiny step gains less than its matrix products do.** The matrix products are 2.7 to 3.5 times faster, but the Tiny step only 1.5 times. With glibc told not to return memory to the operating system, the AVX Tiny step went from 21.7 to 18.1 ms and the scalar one from 33.7 to 30.2 ms, so the page-fault cost described under `tensor.rs` is a larger share of a step now. Measured on glibc in the sandbox only.

### `ops_matmul.rs`
- **`A*B^T` ran at a quarter of the speed of the other kernels.** See the design notes. By itself this change took a Smoke training step from 15.0 to 9.9 ms in a harness, and the matrix kernels with their backward closures were about 71 percent of the instructions of a training step in a callgrind profile, so the slowest of the three kernels sat on the hottest path. A debug-only assertion that the output starts at zero guards the one assumption the transposed form adds.

### `tests/grad_ops.rs`
- **Clippy `chunks_exact_to_as_chunks` on a constant chunk size in the RMSNorm and rotary tests.** The size is now a local variable, which the lint does not flag. See `docs/workspace-cargo.md`, section "Toolchain".

### `tensor.rs`
- **Open: large intermediates cost page faults.** Tensors of 128 KB or more that are allocated and freed in a sequence make glibc return memory to the operating system, and the next call takes page faults to get it back. RMSNorm over `[512, 64]` took 93 us with about 943,000 page faults over a harness run, and 29.6 us with 323 when glibc was told not to trim. The Smoke training step, whose tensors are all under 128 KB, changed by 3 percent with the same setting. With the AVX matrix kernels the Tiny training step, which has larger tensors, changed by 17 percent (21.7 to 18.1 ms in the sandbox). Not fixed. The options are a reusable buffer pool in this crate, or setting glibc's thresholds in the binaries; the first changes the data model and the second is Linux-specific. Measured on glibc only. **Update, drop 33:** `train.yml` now sets `MALLOC_MMAP_THRESHOLD_` (32 MiB, the largest value glibc takes), `MALLOC_TRIM_THRESHOLD_` and `MALLOC_TOP_PAD_` on its Train step, so the binary is unchanged and the pool is still not built. Measured in the sandbox with a probe that runs the training step as the benchmarks do (release, fat LTO, fast math, one thread, batch 8 by 256, one warm-up step and four timed ones, three runs of each setting alternating): minor page faults for the Mini preset (vocabulary 4,096) fell from 1,432,474 to 209,584 with the mmap threshold at 1 GiB and to 225,974 with it at 32 MiB, 84 to 85 percent fewer, the same in every run. Setting only the trim threshold and the top pad made it worse, 1,777,461 faults, so the mmap threshold is the setting that matters. Peak memory of the probe went from 795 to 821 MB. The speed is not settled: the sandbox has one noisy core and its speed drifts by 20 percent between runs. Median ratio against the default (the three settings that keep memory in the process): Tiny 1.21 to 1.29, Mini 1.16 and 1.18 in two series and 1.01 and 0.99 in a third, Small (batch 4) 1.02; single pairs ran from 0.83 to 1.38. That clears the 10 percent rule for Tiny and Mini on the better series and fails it on the worse, so it is kept as a setting of the training workflow only (nothing else reads it) until a Train run on GitHub shows the speed. The check: the sandbox ran Mini at 0.446 times the speed of Tiny (914 against 2,048 tokens a second), so a Mini run with the same settings as Train run 14 (6,206 tokens a second for Tiny on the 4-core runner) should reach about 2,800 tokens a second without the setting; clearly more than 3,000 is the gain. With 4 threads the faults of the threads meet at one lock in the kernel, so the gain there may be larger than on one thread (reasoned, not measured). Still open: the allocator for the phone and the browser, where there are no glibc settings.
- **Stack overflow when dropping a deep graph.** With the default recursive drop, releasing a 20,000-node chain of operations overflowed the stack and aborted the process (the `deep_chains_do_not_overflow_the_stack` test reproduces it). `Inner` now has an iterative `Drop` that unlinks parents onto a work list. `backward` already used an iterative search, so only the drop needed this.
