# midman-inference

## Overview
Text generation from a trained MidMan checkpoint: the weights read into plain vectors, a forward pass that keeps a key/value cache so each new token costs one step, token sampling, generation sessions that stream their tokens, and a UTF-8 stream that turns token bytes into text.

Status: working, one thread, one sequence at a time. A model written by the training example (`weights.safetensors` or the `state.safetensors` of a run) loads and generates, and the logits agree with the training model's to within a few times 1e-5 (see `tests/parity.rs`). Batching several sequences, quantization, threads and a sliding window are not built.

Dependencies: `midman-foundation`, `midman-model-config` and `midman-checkpoint`. The tests also use `midman-model`, `midman-nn`, `midman-tensor`, `midman-optim` and `midman-training` (to build a model and a real training state file to load); the `generate` example uses `midman-tokenizer`. The crate itself does not know the tokenizer: a session takes and returns token ids.

Limits:
- The checkpoint does not hold the model's configuration (`weights.safetensors` has the tensors and two metadata entries). A model is described by a preset and the vocabulary size, which the embedding table gives. `Weights::presets_matching` works the preset out from the shapes; a model that is no preset can be loaded through the library with a `ModelConfig`, but the example cannot run it.
- The window is `max_seq_len` (256 for Tiny and Mini). Positions are absolute (rotary), so there is no sliding window: a generation ends with `ContextFull` when the cache is full.
- One thread. Decoding one token is a matrix-vector product with every weight, so it reads the whole model from memory each step. Nothing is allocated up front, but each call allocates its scratch vectors; that was not profiled.
- Plain `f32` loops, no `fast_math`, no AVX kernels, no quantization. A model trained with `fast_math` loads the same way: the weights are ordinary `f32`.
- Models were trained without fill-in-the-middle (`fim_rate` 0 by default), so the FIM special tokens are only text to them.

## Modules

### `lib.rs`
**What it does:** Crate root. Declares the modules and re-exports `Weights`, `Engine`, `KvCache`, `Rope`, `Sampler`, `SamplerConfig`, `Session`, `GenerateOptions`, `Generation`, `FinishReason` and `Utf8Stream`. Its documentation has a doctest that builds a tiny random model, writes its checkpoint, loads it and generates five tokens, so the path from a checkpoint to text is compiled and run in every `cargo test`.

### `weights.rs`
**What it does:** `Weights::from_file(&TensorFile, &ModelConfig)` reads a model's weights into `Vec<f32>` fields, and `Weights::load(path, &config)` reads the file first. `Weights::vocab_size_of(&file)` returns the first axis of `embed_tokens.weight`. `Weights::presets_matching(&file)` lists the presets whose tensors, by name and shape, are exactly the file's. `num_parameters` and `config` are accessors.

**Decisions:**
- Two kinds of file are read: a weights checkpoint (`format` is `midman-checkpoint`, tensors named as the model names its parameters, the header checked with `check_header`) and a training state file (`format` is `midman-training-state`, `state_version` 1, the parameters under `param/` and the optimizer's moments under `adamw.m/` and `adamw.v/`, which are left unread). A run that stopped on its time budget has a state file and no weights file yet, and its model should be readable.
- Loading is strict, as in `midman-checkpoint`. Every tensor the config implies must be there with exactly the implied shape, nothing else may be there, and every value must be finite. The message names the tensors (up to five, then "and N more"), and says which of the three it is: missing, of another shape (with both shapes), or not expected. A NaN in a trained model is the likeliest way a diverged run shows itself, and it is better refused with the name of the tensor than turned into text that is all one token.
- The expected names and shapes are built from the config in the order the model declares them (`docs/midman-model.md`): `embed_tokens.weight` `[vocab, d]`, per block `blocks.{i}.attn_norm.weight`, the four `attn.*_proj.weight` (`k` and `v` are `[d, kv_dim]`), `mlp_norm.weight`, the three `mlp.*_proj.weight`, then `final_norm.weight` and, for untied models only, `lm_head.weight` `[d, vocab]`. A test compares the total with `ModelConfig::param_count`.
- The constants of the training state file (`param/`, the moment prefixes, the version) are written here, not imported, so that this crate does not depend on `midman-training`. A test loads a state file written by `midman-training` itself, so a change of the format there fails here.

**Tests:** Twelve in `tests/weights.rs`; see there.

### `kernels.rs`
**What it does:** The numeric kernels of a forward step on plain slices: `matmul` (`[rows, k] x [k, n]`), `dot`, `rms_norm`, `silu` and `softmax`. Private to the crate.

**Decisions:**
- `matmul` adds `x[i] * w[i][j]` for `i` in order, one row at a time and with the weight row as the inner loop, so the compiler vectorizes the inner loop without any change of the order of additions. A row gives the same bits whether it is computed alone or with others, which is what makes feeding a prompt whole, in pieces or token by token agree exactly (`tests/parity.rs`).
- `dot` keeps eight partial sums in a fixed order and then adds the tail. Rust does not reorder float additions, so a plain loop would be one long chain; eight lanes let the compiler vectorize it, and the result is the same on every machine. It is used for the attention scores and for the tied output head, where each logit is a dot product with an embedding row.
- No intrinsics, no inline assembly and no AVX feature. Tier 1 of `docs/platform-optimization.md` (what the compiler can do from loops written for it) comes first, and nothing here has a profile yet that would justify more.
- The softmax subtracts the largest score first, so large scores cannot overflow, and divides by the sum as the training code does.

**Tests:** Eight. `matmul` against a plain triple loop with the same order of additions (same bits), each row alone against the same row in a group, and that it overwrites what the output held; `dot` against a sum in `f64` for every length from 0 to 40 (around the lane width and its tail), and nine ones (eight in the lanes and one in the tail); `rms_norm` of a known row, a zero row (finite, zero), and the effect of `eps`; `silu` at 0, 2 and -2; `softmax` as a distribution, with scores of 1000 and with one score.

### `rope.rs`
**What it does:** `Rope::new(head_dim, max_seq_len, theta)` builds the cosine and sine tables, and `Rope::rotate(&mut x, pos)` rotates one head vector as if it sat at position `pos`, which is what a cache needs: the training code rotates `[batch, heads, time, head_dim]` for positions `0..time` and has no start position (`docs/midman-nn.md`).

**Decisions:**
- The tables are computed in `f64` and stored as `f32`, exactly as `RotaryTables::new` does, and the layout is "rotate half" (pairs `(x[i], x[i + half])`). Keys are rotated once, when they are computed, and stored rotated in the cache.
- The code is copied, not imported, so the crate does not need `midman-nn`. Tests (which may use it) compare the tables bit for bit with `RotaryTables`, and the rotation at every position with `RotaryTables::apply`.
- `rotate` panics on a vector of the wrong size or a position past the tables. The engine checks the position against the cache before it rotates anything, so the panic cannot be reached through the public API of the engine.

**Tests:** Six. The tables are the bits of the training tables for three shapes (including head size 2 and 64); the rotation at each position is the bits of `RotaryTables::apply`; position 0 changes nothing and rotation keeps the length of a vector; the dot product of a rotated query and key depends only on the distance of their positions; bad arguments (head size 0 or odd, length 0, theta 0, NaN or infinite); the panic for a position past the tables.

### `cache.rs`
**What it does:** `KvCache` holds, for each layer, the keys and values of every position fed so far, laid out `[position][kv_head][head_dim]`. `len`, `capacity`, `remaining`, `is_empty`, `bytes` read it, `truncate(len)` keeps the first `len` positions and `clear` forgets everything.

**Decisions:**
- One `Vec` per layer for keys and one for values, growing as positions arrive, so a cache costs nothing until it is used (`bytes` is `2 * n_layers * len * kv_dim * 4`; at a full window of 256 positions that is 1,024 KiB for Tiny and 2,304 KiB for Mini). The position-major layout makes appending a token one `extend` and `truncate` a cut, which is what backing up to a point and trying another continuation needs. The price is that the keys of one head are not contiguous over positions; that was not measured to matter at these sizes.
- The cache knows its model's shape (layers, `kv_dim`, window) and the engine refuses one made for another shape, because a cache of the wrong `kv_dim` would be read at the wrong offsets and give wrong numbers rather than an error.
- Between calls every layer holds exactly `len * kv_dim` values. The engine appends rows to the layers during a pass and commits the length at the end; the only things that can fail are checked before the first append, so a refused call leaves the cache as it was.

**Tests:** Five: a new cache; growth of length, bytes and rows; truncate cuts every layer and never grows; clear; the shape check for each of three differences.

### `engine.rs`
**What it does:** `Engine::new(weights)` builds the rotary tables; `forward(&mut cache, &tokens)` feeds tokens after what the cache holds and returns the logits of the position after the last one; `forward_all` returns the logits after every token (used to compare with the training model); `new_cache` makes an empty cache. The engine holds no per-generation state, so one engine serves any number of caches.

**Decisions:**
- The pass is the training model's, by `docs/midman-model.md` and the source of `midman-nn`: embedding rows, per block `x + attention(norm(x))` then `x + mlp(norm(x))`, the final norm and the head. Queries are rotated at their absolute position, keys are rotated and cached, scores are `q . k / sqrt(head_dim)`, and consecutive query heads share a key/value head (`kv_head = head / group`). The training code masks the future with a large negative number before the softmax; here a position simply does not look at the keys after it, which is the same value because the masked weights are exactly 0.
- Each token row is computed independently of the others, so `forward` over a whole prompt, over pieces of it and over single tokens gives the same bits for the last position. This is tested for every split of one prompt.
- All checks come before the first change of the cache: no tokens, a cache of another shape, tokens that do not fit in the remaining positions, an id that is not below the vocabulary.
- `forward` computes only the last row of the final norm and the head. The head is a `d_model x vocab` product, a large share of a small model's work (about 40 percent of Tiny's parameters), so computing it for every prompt token would have wasted most of the prefill time.
- Scratch vectors are allocated in each call. A decode step allocates about a dozen small vectors; whether that matters has not been profiled (Rule 0 of `docs/platform-optimization.md`), so it was not changed.

**Benchmarks:** `benches/midman-bench/benches/inference.rs` (`docs/midman-bench.md`) and the `generate` example. One local run of the benchmark on the sandbox (one core of a shared virtual machine, Intel Xeon at 2.1 GHz, release build, random weights, run alone; the machine drifts by tens of percent between runs, so read the ratios, not the times; the GitHub numbers from `benchmarks.yml` have not been taken):

| Group | Variant | Time | Tokens per second |
|---|---|---|---|
| decode, Smoke, position 64 | recompute (training forward over 65 tokens) | 1.017 ms | 983 |
| decode, Smoke, position 64 | `decode-step` (cache) | 28.7 us | 34,900 |
| decode, Tiny, position 128 | recompute (training forward over 129 tokens) | 29.3 ms | 34 |
| decode, Tiny, position 128 | `decode-step` (cache) | 422 us | 2,370 |
| prefill, Tiny, 128 tokens | training forward | 26.0 ms | 4,920 |
| prefill, Tiny, 128 tokens | `prefill` | 16.7 ms | 7,660 |

The cache makes one new token 35 times cheaper for Smoke at position 64 and 69 times for Tiny at position 128, as it should: the cost of one token without it grows with the length of the text. Feeding a prompt is 1.6 times faster than the training forward pass; the training pass also records a graph for the backward pass, but how much of the difference that is was not measured. At Tiny's size, decoding reads about 5 MB of weights per token, which is about 12 GB/s at 2,370 tokens per second; an estimate for Mini from its parameter count (2.6 times Tiny's) is about 900 tokens per second, not measured. No optimization was made: the numbers are the baseline for one.

**On a GitHub runner** (the Generate workflow with the model of Train run 12: Tiny, 1,315,968 parameters, vocabulary 4,096, one thread): 200 new tokens at 3,159 tokens per second after the first token, and a cache of 812 KiB (203 positions fed). That is 1.3 times the sandbox figure above (2,370 for the same model), which the shared machine of the sandbox would explain, but the two were not measured under the same conditions. The text itself, at a held-out loss of 3.917, has the shape of Rust (brackets, `let mut`, method calls) and none of its sense: it opens brackets it never closes and mixes types. That is what about 3 training tokens per parameter gives; it is a matter of training time, not of the engine, whose logits match the training model's to 1e-5.

The `generate` example on the real files of a Smoke run (60 steps of the real `train` example) gave 5,000 to 23,000 tokens per second while the machine was shared with other work, the numbers varying with what else it was doing; the example prints the time to the first token and the tokens per second of each sample.

**Tests:** `tests/parity.rs` (thirteen). The logits agree with `MidManModel::forward` for five head layouts (multi-head, grouped with 2 and with 1 key/value heads, tied and untied heads), at the longest and at the shortest sequence, and for the real Smoke and Tiny presets, within `1e-5 * (1 + largest logit)`; the measured differences were 1.6e-6 to 3.5e-5 at logits of 4 to 15. Token by token, in any split of a prompt (five splits), `forward` against the last row of `forward_all`, the future never changes an earlier position (bitwise), truncating and feeding again repeats the run (bitwise), two caches on one engine do not touch each other, the longest prompt fits exactly and one more token does not, a refused call leaves the cache as it was (empty, bad id, too many tokens), a cache of another shape is refused, and the size of the cache.

### `sampler.rs`
**What it does:** `SamplerConfig` (`temperature`, `top_k`, `top_p`, `repetition_penalty`, `repetition_window`, `banned`, `seed`; `default()` and `greedy()`) and `Sampler::sample(&logits, &history)`. The steps run in this order: the repetition penalty, the banned tokens, the temperature, top-k, top-p, then one draw.

**Decisions:**
- Greedy (temperature 0) takes the largest logit and the lowest id among equals, uses no random number, and ignores top-k, top-p and the seed. Every other sample uses exactly one `next_f64` of the sampler's own generator (`midman-foundation`'s xoshiro256**), so the same seed, logits and history give the same token on every machine, and a run can be repeated.
- The repetition penalty is the one of the CTRL paper as it is usually implemented: a positive logit is divided by the penalty and a negative one multiplied, once for each distinct token among the last `repetition_window` tokens. It is off by default (1.0).
- Top-k keeps the k largest (ties by lower id first); top-p keeps the fewest tokens whose probabilities, after the temperature, reach `top_p` of the total; the kept probabilities are renormalized by the draw (the target is `next_f64() * kept_total`).
- Probabilities are computed in `f64`. A temperature of 1e-9 is sampling, not greedy, and still finite (the largest logit is subtracted first).
- Anything wrong is an error, never a quiet fallback: a logit that is NaN or infinite, a history or banned id past the vocabulary, every token banned, a negative or non-finite temperature, `top_p` outside `(0, 1]`, a non-positive penalty.

**Tests:** Fifteen, in the file. Greedy (largest, ties, negatives, one logit; ignoring seed and filters); the frequencies of 20,000 draws against 0.1, 0.2, 0.7 within 0.02; temperature 0.5 and 4 against the expected shapes; top-k never returns a cut token and keeps the odds of the rest; top-p keeps the smallest set (three cases) and its odds; both together; the penalty in both directions, applied once per token, with a window and with the window off; banned tokens (greedy, random, all banned); one seed one sequence and another seed another; bad input; bad settings; a tiny temperature samples (a tie gives both tokens) and stays finite.

**Tests (mutation):** 14 of the 77 changes (see the paragraph under `generate.rs`).

### `generate.rs`
**What it does:** `Session::new(&engine, sampler_config)` and `Session::generate(&prompt, &options, on_token)`. A session holds a cache, the history of every token (prompt and produced) and a sampler. A call feeds the prompt after what the session holds, then produces tokens until `FinishReason::MaxTokens`, `StopToken(id)` (the model chose one of `options.stop_tokens`), `ContextFull` (the cache has no room to feed the next token) or `Stopped` (the callback returned false). The callback sees each produced token as soon as it is chosen, which is how the example streams text. `Session::resume(&options, on_token)` continues from where the last call stopped with no new prompt: it feeds the token chosen last and produces tokens as `generate` does. `history`, `cache` and `reset` read and clear the session.

**Decisions:**
- **`resume` is what lets a caller write in small steps.** A call that stops at its limit leaves the last token waiting (see below); `resume` feeds it and goes on. Calling `generate` and then `resume` again and again writes exactly what one `generate` with the sum of the limits writes, for a greedy and for a sampled session (the sampler keeps its place in its random sequence), and `history` and the cache end the same. The browser page and `midman-runtime`'s `Writer` use it to keep control between steps: show text as it comes, stay responsive, stop. `resume` with no token waiting is an error that changes nothing; so is a resume on a full cache. One thing to know when stepping: a step that ends at its own limit reports `MaxTokens` even when the cache is now full too (the limit is checked first), so a caller that steps must also look at `cache().remaining()`; `midman-runtime` does, after its differential test found the case.
- The tokens produced are returned without the prompt and without a stop token, and a stop token is never added to the history. `<|endoftext|>` is the stop token of the example.
- The last token produced is chosen from the last logits but cannot always be fed to the model (when the limit is reached or the cache is full), so it waits in `pending` and is fed first by the next call. A call that produces nothing (`max_new_tokens` 0) feeds the waiting token and the prompt and leaves nothing waiting. This is what makes continuing a session equal to one long prompt, and it is tested with three calls.
- A failed call changes nothing: the prompt is checked by the engine before the cache is touched and the history is extended after.
- A prompt must not be empty (a model needs something to condition on; the example uses `<|endoftext|>`). When the window is full the generation ends instead of dropping old positions, because positions are absolute.

**Tests:** `tests/generate.rs` (fourteen): greedy generation with the cache against the training model run over the whole text for every token (two head layouts, ten tokens each); the callback sees every token and can stop it; a stop token ends it and is not in the output or the history (at the third choice and at the first); zero new tokens; the cache filling (13 prompt tokens in a window of 16 give four tokens and `ContextFull`, a full prompt gives one); continuing a session equals one long prompt, also over three calls with an empty one between; reset; sampling repeats by seed and differs by seed; what the session chose is what the engine says after the same text; bad calls change nothing; bad sampler settings are refused at the start; banned tokens do not appear.

**Tests (mutation):** 77 changes to the crate, made one at a time: a list of exact old and new texts, the change applied, the whole suite run, the file restored, and a run that still passes counted as a survivor. The baseline passed first. The list: `kernels.rs` 10 (input dropped from the product, output not cleared, a lane or the tail of `dot` left out, `d + 1` in the norm, no `eps`, no norm weight, the sign in `silu`, no maximum in the softmax, multiplying by the sum), `rope.rs` 6 (the sign of the exponent, sines in the cosine table, each sign of the rotation, an odd head size accepted, theta 0 accepted), `cache.rs` 6 (`remaining` off by one, `truncate` cutting the wrong amount or not setting the length, `bytes` without the values, the two shape checks), `weights.rs` 13 (the state prefix, the version, the moments read, the `k_proj` shape, the head expected when tied, the list of names at its boundary, only NaN refused, extra tensors allowed, the vocabulary from the wrong axis, a preset that ignores extra tensors, a parameter left out of the count, the header not checked, shapes not checked), `engine.rs` 16 (no attention scale, the wrong key/value head, no MLP residual, keys or queries not rotated, attention that sees the future, no up projection, two off-by-one bounds, every row returned, the cache never advancing, positions restarting, weights ignored in attention, the MLP using the attention norm weights, the final norm using a block's, the cache shape unchecked), `sampler.rs` 14 (the tie rule, the penalty in each direction and once per token, the window, top-k with one more, ascending order, the top-p limit, the draw over the wrong total, no temperature, near-zero temperature as greedy, banned tokens made only unlikely, the two ranges of settings), `generate.rs` 8 (no check before the first token, the waiting token, stop tokens ignored, the full cache one early, the waiting token fed twice, the prompt and the produced tokens missing from the history, the callback inverted) and `utf8.rs` 4. All 77 are caught. Before the run, reading the list showed six tests that could not fail for the change in question, and they were strengthened first (see Fixes and Problems); the run then found two more (the repetition window and a tiny temperature), fixed and caught. No mutant of a kind that cannot change a result (`truncate` to the length it already has) was included.

### `utf8.rs`
**What it does:** `Utf8Stream::push(&bytes)` returns the text that is complete so far, holding back an incomplete character; `finish` ends the stream. A byte-level vocabulary can split one character over several tokens (a crab is four bytes and may be four tokens), so decoding a token at a time would print broken characters.

**Decisions:** Bytes that can never be part of a character become one U+FFFD for each bad sequence (a lead byte followed by something that is not a continuation is one bad sequence of the bytes before the offender, as `str::from_utf8` reports it); an incomplete character left at `finish` is one U+FFFD. The tokenizer's own decoder is not used, because the tokenizer has no streaming decode (`docs/midman-tokenizer.md`).

**Tests:** Six. Whole characters pass through; a three-byte character split in every way; a crab (four bytes) cut at every point; one replacement for a bad byte, for a stray continuation byte and for a lead byte followed by a letter; one replacement for a bad sequence of two or of three bytes; an incomplete character at the end and the state after `finish`.

### `examples/generate.rs`
**What it does:** `cargo run --release -p midman-inference --example generate -- --weights FILE --tokenizer FILE [--prompt TEXT | --prompt-file FILE] [--preset NAME] [--max-new N] [--temperature X] [--top-k N] [--top-p X] [--repetition-penalty X] [--repetition-window N] [--seed N] [--samples N] [--special] [--keep-special]`. Loads the weights (a checkpoint or a state file), works the preset out from the file unless `--preset` says it, loads the tokenizer and checks that its vocabulary is the model's, then writes the prompt and the model's continuation to standard output as it is produced, and the numbers (parameters, prompt length, new tokens, why it ended, time to the first token, tokens per second, cache size) to standard error. With no prompt the model starts from `<|endoftext|>`.

**Decisions:**
- Without `--keep-special` every special token except `<|endoftext|>` is banned, and `<|endoftext|>` ends the text. A model that has not learned much will choose a special token now and then, and printing its name teaches nothing.
- `--special` makes the prompt's `<|...|>` text count as the special tokens; by default they are plain text, as in the training data.
- `--samples N` writes N texts with seeds `seed`, `seed + 1`, and so on, headed by `--- sample i (seed s) ---`, so one tap of the workflow shows several.
- A wrong `--preset` is an error that also says which preset the file looks like.
- A model whose vocabulary does not match the tokenizer's is refused with the reason ("not from the same run"); the Train artifact has both.

**Tests:** None of its own; it is a thin layer over the library, and it was run end to end on real files: a tokenizer of 600 pieces trained on the repository's Rust files with the `train` example of `midman-tokenizer`, shards from `build_shards`, 60 steps of Smoke with the `train` example (loss 5.6, which is nearly uniform: the point was the files, not the text), and then `generate` on its `weights.safetensors` and on its `state.safetensors`. The output was identical byte for byte from the two files; the preset was found from the file; `--samples 3`, an empty prompt, a prompt with a new line, a wrong preset, a missing tokenizer argument and a file that is not a checkpoint gave the results described above.

### `tests/common/mod.rs`
**What it does:** Helpers for the integration tests: `config` (2 layers, width 16, vocabulary 20, 16 positions, any head layout), `model` (a `MidManModel` whose matrices are drawn at a standard deviation of 0.3 and whose norm weights are drawn from 0.5 to 1.5), `weights_file`, `engine_of` (the engine over a model's weights, through the checkpoint path), `bits` and `tokens`.

**Decisions:** The default initialization (0.02) makes every logit nearly equal, which would hide a wrong layer, so the matrices are drawn wider. A fresh model has every norm weight at 1, so a layer that used the wrong norm would use the same numbers and nothing would show; the test model draws them. This was found by reading the mutation list, not by a test failing (see Fixes and Problems).

### `tests/parity.rs`
**What it does:** The engine against the training model, and the cache against itself. See `engine.rs` for the list.

### `tests/weights.rs`
**What it does:** Loading, twelve tests: a checkpoint loads and every value is counted (two layouts); a training state file written by `midman-training` itself loads to the same engine (same bits) as the checkpoint; the optimizer moments are left unread but a stray parameter is an error; a missing tensor is named (and the list of names stops at five and counts the rest, at 5, 6 and 7 missing); an extra tensor is named; a transposed `k_proj` is named with both shapes; six wrong configs and an invalid one are refused; NaN, infinity and minus infinity are refused with the tensor and the element; a file of no known kind, a newer checkpoint version and a newer state version are refused; the vocabulary is read from both kinds of file and refused when the embedding is missing or flat; a preset model is recognized (Smoke, Tiny and Mini, from both kinds of file, and Smoke at another vocabulary) and a custom model, a file with a tensor missing and a file with one added match none.

### `tests/generate.rs`
**What it does:** Sessions. See `generate.rs` for the list. The tests of `resume`: stepping in pieces of 3, 1, 4, 1 and 3 writes exactly the tokens, the history and the cache of one long call (greedy and sampled); a resume sees every token and can be stopped and resumed again; a resume with no token waiting (a new session, a call that produced nothing, a call that ended on a stop token) is an error that changes nothing; a resume on a full cache is too.

**Tests (mutation):** 2 changes to `resume`, one at a time, each followed by the tests of `generate`: allowing a resume with no token waiting, and feeding an extra token. Both were caught. (The loop that `resume` shares with `generate` was mutation tested with `generate` earlier.)

## CI and Workflows
`ci.yml` and `benchmarks.yml` list `midman-inference` in their package choice. `generate.yml` runs the `generate` example on the artifact of a Train run and shows the text in the job summary; see `docs/ci-and-workflows.md`. It was not run on GitHub.

## Fixes and Problems

### `tests/common/mod.rs`
- **The test model could not tell two norms apart (found before the mutation run).** A fresh model has every norm weight at 1, so a layer that used the MLP norm's weights where the attention norm's belong, or the wrong norm at the end, computed the same numbers and every parity test would have passed. The test model now draws the norm weights from 0.5 to 1.5 (the two mutants for it are caught).

### `tests/parity.rs`
- **The tolerance was ten times too loose.** The first version allowed `1e-4 * (1 + largest logit)`, about 20 to 60 times the measured difference. It is `1e-5` now, and all 77 mutants are caught at it.

### `sampler.rs`
- **Four tests could not fail for the change they were written for.** Two were found by reading the list of changes before the run: the test that a token seen many times is penalized once used logits where penalizing it once or four times gave the same winner, and the top-p test only checked that the second token was above 15 percent, which a draw over the wrong total also satisfies. Two were found by the run: the repetition window test used logits where the old token, wrongly penalized, still won, and nothing told a tiny positive temperature from greedy (a tie does: sampling gives both tokens). All four tests were rewritten and the changes are caught.
- **Clippy.** `Option::is_none_or` needs Rust 1.82, and this crate is also checked on 1.75; a `match` replaces it.

### `generate.rs`
- **A token waiting after an empty call was not tested (found before the run).** The test of continuing a session had two calls; the stale-token change needs a call that produces nothing between two others, so a test has three.

### `utf8.rs`
- **A bad sequence of several bytes gave several replacements.** Caught by writing the test for a three-byte character cut after two bytes, before the first run: skipping one byte at a time (the first idea) gives two U+FFFD for one bad sequence.

### `weights.rs`
- **The name list was only tested with many missing.** A mutant that changed where "and N more" begins would have passed, so a test checks 5, 6 and 7 missing.

### `tests/weights.rs`
- **Clippy `type_complexity`.** A closure type in a helper's signature was factored into two aliases.

### `Cargo.toml`
- **`Cargo.lock` was rewritten to version 4 by Cargo 1.91.** The first build after the new dependencies changed line 3; it was put back to 3 so that Cargo 1.75 reads the file, and `--locked` passes on both.

### Open
- Decode allocates its scratch vectors in every call; the head matrix-vector product and the attention are single-threaded; there is no AVX or NEON kernel and no quantization. Each needs a profile first (Rule 0), on the GitHub runner, before it is touched.
- Batching, a sliding window and a chat or terminal-session format are not built. The model configuration is not in the checkpoint; adding it to the metadata written by the trainer would remove the need for a preset (a decision for the user, not made here).
