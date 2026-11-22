# midman-quant

## Overview
Low-bit quantization of weights in the way of TurboQuant's MSE quantizer: a group of weights is scaled to unit length, rotated by a random orthogonal map (random signs and a fast Walsh-Hadamard transform), and each coordinate is rounded to the nearest value of a fixed codebook of `2^bits` values that is the Lloyd-Max optimum for the distribution of a coordinate of a random unit vector. A group is stored as its length (f32) and its packed codes; no calibration data is needed. A matrix is quantized in groups along its rows, and `QuantMatrix::matvec` multiplies by a vector without making the weights full size again (the rotation keeps inner products, so the input is rotated once per group and the product is taken against the codebook values).

Status: a reference implementation, working, with the tooling to measure it on a trained model (`checkpoint.rs`, `docs/midman-training.md` section `examples/quant_eval.rs`, the workflow `quant-eval.yml`). 40 tests (35 unit, 5 integration). Plain loops: no intrinsics, no use in the engine, no checkpoint format. **The loss of a real trained model, quantized, has not been measured yet** (one smoke run on a 150-step model has, below); no speed has been measured.

Dependencies: `midman-foundation` (`Rng`, `Error`) and `midman-checkpoint` (`TensorFile`).

## Background: TurboQuant, and what to take from it
Read 2026-11-18. Sources: the paper, Zandieh, Daliri, Hadian and Mirrokni, *TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate* (arXiv 2504.19874, ICLR 2026; https://arxiv.org/abs/2504.19874); the Qdrant account of what a production system kept and dropped (https://pub.towardsai.net/turboquant-in-production-qdrant-vllm-and-what-survived-595d53b8ec45); a community MLX implementation that applies the same rotation and codebooks to weights (https://pypi.org/project/turboquant-mlx-full/0.4.1/).

**The method.** The vector is normalized (its norm kept) and multiplied by a random rotation, which gives every coordinate a known distribution (Beta, close to a Gaussian of variance 1/d) and makes the coordinates nearly independent; each coordinate then gets an optimal scalar quantizer, with the codebooks computed once for the dimension and the bit width. The mean squared error of a unit vector at 1 to 4 bits is about 0.36, 0.117, 0.03 and 0.009, within about 2.7 times of the information-theoretic bound. A second variant keeps inner products unbiased by quantizing at one bit fewer and adding a 1-bit sketch (QJL: the sign of a random Gaussian projection) of the residual. It is data-oblivious and online: nothing is learned from data, so a vector can be quantized as it arrives.

**What to doubt.** The headline figures (6 times less memory, 8 times faster) are for the KV cache and for attention-logit computation on an H100 against 32-bit keys, not for tokens per second. The paper's models are around 8 billion parameters; nothing in it says what happens at 1 to 10 million. The QJL stage was left out of vLLM's module and of Qdrant's, and an independent implementation found that adding it back hurt: **the MSE variant is the practical core, and it is what this crate has.** llama.cpp already rotates before quantizing the cache, so the rotation is the part that matters. The paper is about vectors (cache, search), not weights; the use on weights is the community's (rotation and codebooks applied to groups of weights at conversion time), with results from one source (Qwen2.5-7B at 3 bits: perplexity 8.92, against 13.37 for plain affine quantization at 3 bits), not verified here.

## Design (agreed 2026-11-18: weights first, 4-bit first, MSE variant only)
Decisions, with the reason:
- **Weights, not the KV cache.** Decode is memory-bound on weights: Tiny reads 5.3 MB of f32 weights for a token, Mini 13.8 MB. The cache at the full window of 256 positions is about 1 MiB for Tiny (4 layers, 4 KV heads, head size 32, 4 KiB a token) and about 2.3 MiB for Mini (9 KiB a token): at most about 15% of Mini's bytes. The cache is parked until a model has a long window (the same primitive would serve it: unit-normalize a head's vector of 32, rotate, code).
- **After training, with f32 training unchanged (D2).** Quantization is applied to a trained checkpoint. Training with the quantizer in the loop (so the weights learn to survive it) is possible because the trainer is the project's own; it is not planned.
- **The MSE variant only,** no QJL, for the reason above. Activations stay f32: the product is a quantized matrix times an f32 vector, so no calibration is needed.
- **Groups of 64 along the input dimension,** because the model widths 128 and 192 and the feed-forward width 512 are multiples of 64, and a group of 64 costs one f32 length per 64 weights: 4.5 bits a weight at 4 bits, 3.5 at 3. A group has to be a power of two for the transform. Not tuned.
- **A randomized Hadamard transform instead of the paper's dense random rotation:** O(d log d), no matrix to store (only the signs, from a seed), and the same inner-product-keeping property. **Two rounds** by default, which was a guess; see "Measured here" for what the first measurements say about it.
- **4 bits first.** Bits from 1 to 8 work in the crate; 4 is the first target (error about 0.095 of the size of a product, see below), and 3 and 2 are there to be measured. The embedding and the tied head (about 40% of Tiny's parameters) stay at 8 bits until measured: their errors go straight to the logits.
- **One rotation (one seed) for every group of a matrix and of the model,** as the paper has one rotation for all vectors: the randomness is over the data, not over the groups.

**A checkpoint format (a proposal, not built).** The checkpoint crate reads only f32 and is strict. A quantized checkpoint would be a separate file kind, `weights.q.safetensors`: for each quantized matrix, `<name>.codes` (U8, packed) and `<name>.norms` (F32), and in the metadata `format = midman-quant-1`, `bits`, `group`, `rounds` and `seed` (everything the quantizer is made from), with a reader that refuses a missing tensor, a wrong size or an unknown format as the f32 reader does. The f32 file stays the source of truth.

**The plan, in order (each step is measured before the next):**
1. *This crate:* the quantizer and its tests against the paper (done).
2. *Quality, on a trained model (the tooling is built: run `quant-eval.yml` on a Train run made after `train.yml` began to save the held-out sets):* quantize the weights of a trained checkpoint, decode them to f32 and run the existing held-out evaluation; the number to read is the loss against the f32 loss of the same checkpoint (Tiny's, 3.917 at step 2000). The runs to compare: 8, 4, 3 and 2 bits; rotation off; plain absmax at the same bits; the head at 8 and at 4 bits. This needs a workflow, because the checkpoints are artifacts of GitHub runs (the sandbox has none).
3. *Speed, Rule 0 first:* profile decode (what share is the matrix-vector product, whether it is bound by memory or by arithmetic at these sizes: Tiny's 5.3 MB may fit in the cache of a runner, and 4-bit weights are 0.7 MB). Then a scalar quantized product in `midman-inference` (Tier 1), measured against the f32 one on the runner in alternating runs. AVX only with a release-measured gain of at least 10% (Tier 2), behind a feature and runtime detection, with the scalar loop compiled and tested.
4. *The format and the engine path,* only after steps 2 and 3 say it pays.
5. *The cache,* when a model has a window long enough that it matters.

## Modules

### `lib.rs`
**What it does:** Crate root: the modules `baseline`, `checkpoint`, `codebook`, `pack`, `quantize` and `rotation`, and the re-exports `Codebook`, `Config`, `QuantMatrix`, `Quantizer`, `Rotation`, `roundtrip`, `standard_grid`, `Method`, `Policy`, `Report` and `TensorReport`.

### `codebook.rs`
**What it does:** `Codebook::lloyd_max(bits, dim)`: the `2^bits` values (and the boundaries between them) that minimize the mean squared error of rounding one coordinate of a random point on the unit sphere of dimension `dim`, whose density on [-1, 1] is proportional to `(1 - x^2)^((dim - 3) / 2)` (for a large `dim`, a Gaussian of variance `1/dim`). `index(x)` is the code of the nearest value, `value(code)` the value, `distortion()` the expected squared error of a unit vector rounded coordinate by coordinate (the sum over the coordinates).

**Decisions:**
- **Lloyd's algorithm on a grid, in f64.** The density is cut into 20,000 points over 8 standard deviations (at most the whole of [-1, 1]), the values start where the probability is cut into equal parts, and the iteration stops when no value moves by more than 1e-7 of a standard deviation (at most 1,000 rounds). The codebook is made symmetric after each round, because the density is. It is the same every time. The first version integrated over all of [-1, 1] with 40,000 points and a tolerance of 1e-13, which took 13 seconds for the tests; looking only where the mass is is faster and has more points in each cell (at 8 bits and a large dimension a cell is a few thousandths of the range).
- Dimension from 4 (the semicircle) to 65,536, bits from 1 to 8; anything else is an error.

**Tests:** 6 unit tests: for a large dimension the values and the errors are the Gaussian Lloyd-Max ones (0.7979 for one bit, 0.4528 and 1.5104 for two; 0.3634, 0.1175, 0.03454, 0.009497 for 1 to 4 bits, within 1.5%); sorted, symmetric and the right size for 1 to 8 bits; less error with more bits, the same every time, and the small dimension against the large one; the nearest centroid, at the middles and beyond the ends; the arguments that are refused; and the exact values in dimensions 4 and 5, where the density is known in closed form (the mean absolute value is 4/(3 pi) and 3/8).

### `rotation.rs`
**What it does:** `fwht(x)`, the Walsh-Hadamard transform in place, scaled by 1/sqrt(n) so that it keeps the length and is its own inverse; and `Rotation::new(dim, rounds, seed)`, which multiplies by random signs and applies the transform `rounds` times (`apply`), and undoes that in reverse (`invert`). With no rounds it is the identity.

**Decisions:** The signs come from the project's `Rng` (one bit each), a set for each round. The map is orthogonal, so it keeps lengths and inner products, which is what lets the product be taken in the rotated space. The dimension must be a power of two from 2 to 2^20 and the rounds at most 8.

**Tests:** 6 unit tests: the transform against the Hadamard matrix of 4 and against a one-hot vector (all values equal to 1/sqrt(n)); its own inverse and length-keeping for sizes 2 to 1,024; orthogonality and the keeping of inner products, and the inverse, for several sizes and numbers of rounds; the seed (same, different, different between rounds, about half the signs positive) and the identity; what one round does to a one-hot vector (two sizes only, all equal) against two rounds; and the arguments that are refused and the panic on a wrong length.

### `pack.rs`
**What it does:** `pack(codes, bits)`, `unpack(bytes, bits, out)` and `packed_len(count, bits)` for codes of 1 to 8 bits, the first code in the lowest bits of the first byte; a code that does not fit continues in the next byte. A group of a power of two of at least 8 takes a whole number of bytes at every width.

**Tests:** 4 unit tests: the size; the layout, bit by bit, for 1, 3, 4 and 8 bits; a round trip for every width and for lengths from 0 to 1,000; the panics (a code too big, a width of 0 or 9, too few bytes).

### `quantize.rs`
**What it does:** `Config` (bits, group, rounds, seed; the default is 4, 64, 2), `Quantizer` (a codebook and a rotation; `quantize_group` gives the codes and the length of a group, `dequantize_group` makes the weights again, `quantize_matrix` does a matrix), and `QuantMatrix` (`norms`, `packed`, `to_f32`, `storage_bytes`, `bits_per_weight`, and `matvec`, the product with a vector on the packed form).

**Decisions:** A group is scaled to unit length with its length kept in f32 (a group of zeros has length 0 and codes for zero). The product is `sum over groups of length * dot(codebook values, rotated input)`: the input is rotated once per group for all rows, and a row unpacks its codes group by group; nothing is dequantized. A weight that is not finite is refused. The columns must be a multiple of the group. The quantizer that made a matrix is part of it, so a matrix can always be read.

**Tests:** 7 unit tests: a group comes back with the error the codebook predicts; the zero group (its codes are those of zero) and the length of a group; the shape and the storage of a matrix (4.5 bits a weight at 4 bits and a group of 64, 3.5 at 3, 9 at 8 bits and a group of 32); the product on the packed form against the product of the decoded weights, for five widths and shapes; the same matrix every time; what is refused, with the reason; and the configurations that cannot work.

### `baseline.rs`
**What it does:** `absmax_group(x, bits, out)`: the plain baseline the quantizer is measured against. A group is rounded to a symmetric uniform grid of `2^bits - 1` levels whose largest magnitude is the group's absolute maximum (one f32 scale for the group); a group of zeros stays zeros. Bits from 2 to 8.

**Decisions:** It has the same overhead as the quantizer (one f32 for each group), so a comparison at the same bits and the same group is fair. It lives in the crate and not in a test so that the evaluation can use it.

**Tests:** 3 unit tests: the grid on a known group (the extremes are exact), the zero group and the refused widths and the length panic, and less error with more bits on Gaussian data. (The first version of the last test used data that happens to lie on the grid at 7 bits and so had no error there; random data is used now.)

### `checkpoint.rs`
**What it does:** The round trip of a whole checkpoint through quantization, so that a quantized model can be evaluated by the code that evaluates f32 ones. `roundtrip(file, policy)` quantizes and decodes the tensors the `Policy` names and returns a file of the same names, order, shapes and metadata with a `Report` (for each tensor: the method, the group, the squared error and the squared size, the bits a weight takes; for the file: `error()`, `bits_per_weight()` over every weight including those that stayed f32, `quantized_weights()`). `Method` is `Keep`, `Tq { bits, rounds }` (this crate's quantizer) or `Absmax { bits }`. `standard_grid(bits, head_bits, ablations, group, rounds, seed)` is the list of configurations the evaluation runs, with names: `f32`; for each width `tq4`, and with ablations `tq4-norot` and `absmax4`; and with 4 among the widths `tq4-rounds1`, `tq4-head-f32` and `tq4-head4`.

**Decisions:**
- **Which tensors.** The names that end in `_proj.weight` are the body; `embed_tokens.weight` and `lm_head.weight` are the head (the embedding is tied to the head in the models that exist); everything else (the norms) stays f32.
- **Groups run along the input axis.** A projection is stored `[in, out]`; it is turned so that each output's weights are a row, and the groups run along the input, which is the axis the product sums over. The embedding is stored one token to a row and is quantized along the row. A test compares the result with the same thing done by hand with the matrix API.
- **A group that does not divide the row gets a smaller one.** The group is the largest power of two at most the wanted one, at least 8, that divides the length of the row; a row that no such group divides keeps its f32 tensor, and the report says so (group 0). The cost is in the report: a group of 8 pays 4 bits a weight for its length.
- The whole policy is checked first (the group a power of two from 8 to 4096); a tensor that is to be quantized but is not a matrix, or has a weight that is not finite (infinity included), is an error and not a silently wrong result.

**Tests:** 11 unit tests in the file (nothing quantized gives the same bytes; names, order and metadata kept; a projection against the matrix API done by hand, for three shapes; the head along its rows with the arithmetic of the report; the baseline against `absmax_group` row by row; the group fallback and a tensor kept; what is refused; the grid with its names and policies; the tied head and a separate `lm_head`; the labels).

### `tests/distortion.rs`
**What it does:** The quantizer against the paper and against a baseline, 5 tests, with the numbers printed (`--nocapture`); see "Measured here".

## Measured here
All with the sandbox's CPU, on random data; nothing here is a model.

**The paper's numbers (random unit vectors, 1,500 of each, two rounds).** Mean squared error of a unit vector, measured, for dimension 64, 128 and 256; the paper's rounded figures, and the Gaussian Lloyd-Max values they are the roundings of:

| bits | d = 64 | d = 128 | d = 256 | paper | Gaussian |
|---|---|---|---|---|---|
| 1 | 0.3572 | 0.3600 | 0.3630 | 0.36 | 0.3634 |
| 2 | 0.1149 | 0.1158 | 0.1174 | 0.117 | 0.1175 |
| 3 | 0.0333 | 0.0337 | 0.0345 | 0.03 | 0.03454 |
| 4 | 0.00912 | 0.00922 | 0.00948 | 0.009 | 0.009497 |

The paper's number for 3 bits (0.03) is a rounding of 0.0345; the test holds the measurement to the Gaussian value within 8% and to the paper's within 16%.

**Against plain absmax at the same bits (Gaussian groups of 64; relative squared error):** 2 bits 0.114 against 0.516 (4.5 times less), 3 bits 0.0330 against 0.0632 (1.9 times), 4 bits 0.00905 against 0.01159 (1.3 times). On groups with two outliers of about 12 times the size of the other weights (4 bits): no rotation 0.201, one round 0.0081, two rounds 0.0086, absmax 0.044. The advantage is real and largest where weights are not Gaussian; on well-behaved weights at 4 bits it is a factor of 1.3, not of 5.

**What the number of rounds does.** On one-hot groups (a single nonzero weight), 4 bits, rounds 0 to 3 give 0.465, 0.0060, 0.0132 and 0.0086. Any rotation rescues the vector, and more rounds are not monotonically better: one round makes all coordinates the same size, which happens to be near a codebook value. This was the opposite of what the test first assumed (that one round would be bad and two better); the default of two is closer to the Gaussian the theory assumes, but which number is best on real weights is for the loss measurement to say.

**The product (random 128 x 512 matrix, 64-groups):** relative error of the result against the f32 product, and the square root of the codebook's distortion, which predicts it: 2 bits 0.349 (0.338), 3 bits 0.185 (0.183), 4 bits 0.0966 (0.0956), 8 bits 0.0096 (0.0095); 2.5, 3.5, 4.5 and 8.5 bits a weight. So a 4-bit product is wrong by about a tenth of its size on Gaussian data. Whether that matters for a trained model is the question of step 2 of the plan.

**A trained model, once (smoke; 2026-11-19).** The tooling was run end to end on a Tiny model trained for 150 steps on the Rust sources of this repository (a corpus of about a megabyte: the model is barely trained, its loss is 6.65 on the docs and 5.58 on the tests, and **none of what follows says anything about the long run**; it shows that the pipeline works and what its output looks like). The f32 row reproduces the numbers the trainer printed for the same weights (6.653358 and 5.579226) to four decimals, which checks the evaluation against the trainer. Mean held-out loss over the two sets, change from f32, head at 8 bits:

| width | quantizer (rotated) | no rotation | absmax |
|---|---|---|---|
| 8 | -0.0001 | +0.0006 | +0.0001 |
| 4 | +0.0025 | +0.0031 | -0.0006 |
| 3 | +0.0059 | +0.0121 | +0.0089 |
| 2 | +0.0484 | +0.0392 | +0.1749 |

At 2 bits the quantizer is 3.6 times better than absmax; at 3 bits it is somewhat better; at 4 bits and above all three are within noise of each other on this model (the 4-bit absmax row is better by 0.0006, which is less than the difference between the two sets' changes). Rotation does little here, as on the Gaussian groups of the first tests: it helps where weights have outliers, and these have few. One round against two at 4 bits: +0.0014 against +0.0025, also within noise. **A finding about Tiny:** its feed-forward width is 344, which no group above 8 divides, so the down projections get groups of 8 and pay 4 bits a weight for their lengths (the 4-bit row averages 6.59 bits a weight, not 4.6). Mini's 512 does not have that problem; for Tiny the last group of a row would have to be padded to a power of two, which is not built.


**Tests (mutation):** **`baseline.rs` and `checkpoint.rs` are only partly mutation-tested:** 20 changes were planned and the run was killed (the session ended) after the first 14, which were all caught (the absmax bits, top level and zero group; the head names; the group fallback bounds; the transpose; the policy and matrix checks; infinity; the orientation of a projection; the bits a weight of the baseline; the squared norm). The 15th was left in the source by the kill and was found and put back by hand; the last 5 (the report's error, its bits a weight, the count of quantized weights, absmax for 1 bit, the rows of the extra grid and the label) were not run. `quant_report.rs`, `evaluate_model` and the example have no mutation testing. **This is owed.** 28 changes to the four source files, one at a time, each followed by all the tests of the crate (the bounds of the bits, the dimension, the group and the rounds; the integration range of the codebook; the exponent of the density; the boundaries between values; when Lloyd stops; the scale of the distortion; the Hadamard scale and sign; the signs; the order of the inverse; the packed length, the carry between bytes, the fit check and the mask; the zero group; the checks of the matrix; the rotation of the input and the sum over groups in the product; the bits a weight takes): **all 28 were caught** on the first run. Two gaps were predicted before the run and closed with tests first: a wrong exponent of the density would have passed the large-dimension tests (so the codebooks of dimensions 4 and 5, where the density is known exactly, are tested), and a zero group coded as NaN would have decoded to zeros all the same (so its codes are checked).

## CI and Workflows
`ci.yml` runs the tests of this crate with the others (the whole crate takes about 10 seconds in a debug build, almost all of it the Lloyd-Max codebooks).

## What is not verified
- **No model has been quantized.** The loss of a trained checkpoint, quantized, is the number that decides whether this is worth continuing, and it has not been measured. Everything above is about random data.
- **No speed.** The product is plain loops that unpack and look up; whether it is faster than the f32 product at these sizes is unmeasured and may well be slower (the unpacking costs arithmetic). Rule 0 comes first.
- The randomized Hadamard transform is not compared with the paper's dense random rotation; both are measured only against the paper's numbers and the Gaussian limit, on random and on two kinds of awkward data.
- The QJL inner-product variant is not implemented, by decision.
- The community's results on weights are quoted, not reproduced.

## Fixes and Problems

### `tests/distortion.rs`
- **The test of the rotation assumed the wrong thing (found by running it).** It said that one round of the transform is bad for a vector with one nonzero weight and two are better. One round is the best of 1 to 3 there (0.0060), and two the worst (0.0132); the test now asserts only what is true (no rotation is bad, any number of rounds is good) and the numbers are in the table.

### `codebook.rs`
- The first Lloyd-Max took 13 seconds for the tests (a grid over the whole range and a tolerance of 1e-13 that 256 values never reach); see the decisions above.

### Open
- **The size of the group (64), the number of rounds (2) and the precision of the head (8 bits)** are defaults, not choices; the loss measurement decides them.
- **Where the quantized weights live:** a separate file kind (proposed) or tensors with a new dtype in the existing format.
- **Quantization-aware training.** Not planned; named because the trainer is ours and it is the other way to make 3 and 2 bits work.
