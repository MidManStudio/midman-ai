# midman-model-config

**The `plus` preset (drop 66):** width 576, 8 layers, 9 heads of 64, feed-forward 1536, window 512: 50,292,288 parameters at a vocabulary of 32,000 and 34,219,584 at 4,096. It sits between `small` and `base` because about 10 hours on two T4s can give a model of that size several passes over the data, and a `base` model less than two tokens a parameter.

## Overview
The architecture configuration of a MidMan model. `ModelConfig` describes a decoder-only transformer, validates it, counts its parameters exactly, and reads and writes a strict TOML-compatible text format. `Preset` names seven standard sizes from about 0.1M to about 1B parameters.

The v0 architecture is a Llama-style decoder: pre-normalization with RMSNorm, rotary position embeddings, grouped-query attention, a gated (SwiGLU) MLP, and no bias terms. These are defaults to start from, not a final design. `ModelConfig` is the single source of truth for the model's shape, and the model crate must build exactly the parameters it counts.

The only dependency is `midman-foundation`.

## Modules

### `lib.rs`
**What it does:** Crate root. Re-exports `ModelConfig`, `ParamBreakdown`, `CONFIG_SCHEMA_VERSION` and `Preset`. The crate docs include a runnable example.

### `config.rs`
**What it does:** `ModelConfig` with ten fields (`vocab_size`, `d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `d_ff`, `max_seq_len`, `rope_theta`, `norm_eps`, `tie_embeddings`), `validate`, `head_dim`, `kv_dim`, `param_breakdown` and `param_count`.

**Parameter formula** (`d` is `d_model`, `kv` is `n_kv_heads * head_dim`, `L` is `n_layers`):
- embedding: `vocab_size * d`
- attention per layer: `2*d*d + 2*d*kv` (query, key, value and output projections)
- MLP per layer: `3 * d * d_ff` (gate, up and down)
- norms: `2*d` per layer, plus `d` for the final norm
- output head: 0 when embeddings are tied, otherwise `vocab_size * d`

**Design notes:**
- Validation names the first bad field. It checks that `d_model` is divisible by `n_heads`, that `n_heads` is divisible by `n_kv_heads`, that the head dimension is even (rotary embeddings rotate pairs), and that the floats are finite and positive.
- Counting uses checked 64-bit arithmetic, so an absurd config is an error instead of a silent wraparound.
- Divisibility is written as `(a / b) * b == a` instead of `a % b == 0`. Newer clippy versions flag the modulo form on unsigned integers and ask for a method this workspace's older toolchains do not have.
- The counts are tested against a hand calculation for the smoke config and against totals computed separately in Python for every preset.

### `text.rs`
**What it does:** `ModelConfig::to_toml_string` and `ModelConfig::from_toml_str`.

**Format:** a flat TOML subset. It supports `key = value` lines, integers with optional `_` separators, floats, booleans, blank lines and `#` comments. There are no tables and no strings. Example:

```
schema_version = 1
vocab_size = 32000
d_model = 384
n_layers = 6
n_heads = 6
n_kv_heads = 6
d_ff = 1024
max_seq_len = 512
rope_theta = 10000.0
norm_eps = 1e-5
tie_embeddings = true
```

**Design notes:**
- Files are strict. Every key is required, and unknown or duplicate keys are errors, so a config never silently falls back to a default.
- The schema version is read first, so a file written by a newer format reports the version mismatch instead of an unknown-key error.
- Floats are written in the shortest form that reads back to the same bits, and a test checks the round trip bit for bit.
- Parse errors carry the line number. Parsed values go through `validate`.

### `presets.rs`
**What it does:** `Preset` (`Smoke`, `Tiny`, `Mini`, `Small`, `Base`, `Medium`, `Large`) with `config(vocab_size)`, `default_config`, `default_vocab_size`, `name`, `Display` and `FromStr`.

| Preset | Layers | d_model | Heads | KV heads | d_ff | Default vocab | Parameters |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `smoke` | 2 | 64 | 4 | 4 | 176 | 256 | 117,056 |
| `tiny` | 4 | 128 | 4 | 4 | 344 | 4,096 | 1,315,968 |
| `mini` | 6 | 192 | 6 | 6 | 512 | 4,096 | 3,443,136 |
| `small` | 6 | 384 | 6 | 6 | 1,024 | 32,000 | 22,909,824 |
| `base` | 12 | 768 | 12 | 12 | 2,048 | 32,000 | 109,529,856 |
| `medium` | 24 | 1,024 | 16 | 8 | 2,816 | 32,000 | 315,933,696 |
| `large` | 20 | 2,048 | 16 | 8 | 5,632 | 32,000 | 1,009,338,368 |

All presets tie the input and output embeddings. Changing only the vocabulary size changes only the embedding count.

**Design notes:** The sizes are starting points chosen so the parameter counts land near round numbers. They are not tuned. The vocabulary is a parameter because it depends on the tokenizer, which does not exist yet.

`mini` (drop 18) is sized for the compute that exists. A 300-minute job at the speed Tiny reached on GitHub (5,120 tokens a second in Train run 12) sees about 92 million tokens, which is 70 tokens per parameter for Tiny. The Chinchilla rule of thumb, about 20 tokens per parameter for compute-optimal training (a figure from the literature, not measured here), would use that budget on a model of about 2.5 million parameters, and about 5 million for four chained jobs. Mini's 3,443,136 is in that range. Its width 192 gives 6 heads of 32 as in Tiny, it has 6 layers, and `d_ff` 512 is exactly 8/3 of the width. Its default vocabulary (4,096) and window (256) are Tiny's, so the same tokenizer, shards and sequence length work for both and their held-out losses are measured on the same text (a test pins that).

Speed against Tiny, measured in the sandbox (one core, release build, batch 8 x 256 tokens, rounds of Tiny and Mini alternating, three of each): with the exact kernels Tiny 1,518, 1,488 and 1,437 tokens a second and Mini 668, 661 and 614 (a ratio of 2.29 on the means); with fast math Tiny 1,884, 1,894 and 1,855 and Mini 743, 783 and 762 (2.46). The sandbox CPU is a noisy shared machine, so only the ratio is used. On a 4-core runner Tiny's 5,120 tokens a second gives about 2,000 to 2,300 for Mini (an estimate until a run says it); the parameter ratio alone would have said 2.6.

**Tests:** Unit tests in the file: every preset is valid at its default vocabulary, the parameter counts match totals computed separately in Python (3,443,136 for `mini` as well), the presets grow in size order, names round trip and ignore case, the error for an unknown name lists the valid ones (`mini` among them), `mini` takes Tiny's vocabulary, window and head size with a width between Tiny's and Small's and an MLP width of exactly 8/3 of it, and a custom vocabulary changes only the embedding. Mutation testing of the `mini` change: 13 changes (its width, layers, `d_ff`, window, heads and key-value heads one at a time, its place in the size order, its name, its default vocabulary, an off-by-one in the expected count, two changes to `configs/models/mini.toml`, and one to the MLP-width test itself), all caught.

### `tests/preset_files.rs`
**What it does:** Keeps `configs/models/*.toml` in step with the presets in code. It checks that each preset's file has exactly the expected text, that each file parses back to the preset, and that no unlisted files sit in the directory.

**Design notes:** The files are the human-readable copy of the presets. If a preset changes in code and the file does not, this test fails and names the file.

## CI and Workflows
The workspace workflows in `.github/workflows` cover this crate through the package dropdown. See `docs/ci-and-workflows.md`.

## Fixes and Problems

### `presets.rs`
- **Adding `mini` moved the index of the larger presets.** `Preset::ALL` is in size order and the C ABI (`midman_preset_config`, and the order of `presets` in `midman_describe`) counts in that order, so `small`, `base`, `medium` and `large` are one place later than before. The web lab builds its list from `midman_describe` and passes the position it was given, so it follows; a caller outside this repository that hard-coded an index would not. There is no such caller yet. The ABI number stays 1 because nothing is released.
