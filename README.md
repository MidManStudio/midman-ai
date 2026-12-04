# MidMan AI

> A coding and game-development model, built and trained from scratch in Rust.

MidMan AI is a Rust workspace for a coding and game-development model, the pipeline that trains it, and an agent runtime around it. Nothing here starts from pretrained weights or a machine-learning framework: the tensors, the automatic differentiation, the kernels, the tokenizer and the data pipeline are written in this repository. Rust and [Ubel Stratum](https://github.com/MidManStudio/ubel_stratum) are the core code domains, shell and terminal material is in scope, and the model is meant to be useful for [Mid Engine](https://github.com/Mid-D-Man/mid-engine) work.

It is early. A first small model (the Tiny preset, 1,315,968 parameters) has been trained on a sample of the real corpus on GitHub's machines: 4.1 million tokens, with a held-out loss of 3.914 against 8.318 for a model that knows nothing. It is a test of the path, not a useful model yet. The table below says what exists.

---

## Crates

Status as of 2026-10-31. Working means it has code, tests and a document in `docs/`. In progress means it works but has known gaps listed in its document. Planned means the crate is an empty stub.

| Crate | Role | Status |
|---|---|---|
| `midman-foundation` | Shared error type and a seeded random number generator | 🟢 Working |
| `midman-model-config` | Model architecture description, exact parameter counts, presets from `smoke` (117,056) to `large` (1,009,338,368) | 🟢 Working |
| `midman-tensor` | CPU `f32` tensors, reverse-mode autograd, matrix products (with AVX kernels behind a Cargo feature) | 🟢 Working |
| `midman-nn` | Linear, embedding, RMSNorm, rotary embeddings, causal attention, SwiGLU, decoder block | 🟢 Working |
| `midman-model` | The decoder-only model: forward pass and loss | 🟢 Working |
| `midman-optim` | AdamW (its state can be saved and restored), warmup-and-cosine schedule, gradient clipping | 🟢 Working |
| `midman-checkpoint` | Weights in the standard safetensors format; the state of a training run is stored in the same format | 🟢 Working |
| `midman-tokenizer` | Byte-level BPE with a trainer, special tokens and a code-and-shell pre-tokenizer | 🟢 Working |
| `midman-data` | License policy, source manifest, secret scrubber, exact and near-duplicate removal, quality filters, token shards, batcher | 🟡 In progress (ingestion works on 501 sources; quality filters and near-duplicate detection exist and are off by default) |
| `midman-api` | Safe Rust API and a C ABI, also compiled to WebAssembly for the website (the lab, and the chat page that runs a trained model in the browser) | 🟢 Working |
| `benches/midman-bench` | Benchmarks with plain C twins as baselines | 🟢 Working |
| `midman-training` | The training loop: steps, held-out loss, a state that can be saved and resumed | 🟡 In progress (one thread; no gradient accumulation) |
| `midman-inference` | Text generation from a trained checkpoint: key/value-cache decoding, sampling (temperature, top-k, top-p, repetition penalty), streaming text, a `generate` example and the Generate workflow | 🟢 Working (one thread; no batching) |
| `midman-quant` | Low-bit weight quantization in the way of TurboQuant's MSE quantizer: a random rotation and Lloyd-Max codebooks per group, packed codes and a product on the packed form | 🟡 Reference only (random data; no model quantized, no speed measured) |
| `midman-sandbox` | Runs a command under a policy and limits and records what happened; a plain supervised backend and a `bwrap` backend with a minimal root, no network and a process namespace of its own (Linux) | 🟢 Working (Linux; tested here and on a GitHub runner) |
| `midman-tools` | The tools an agent may call: a strict JSON reader, checked schemas, a registry that dispatches calls, and a shell, four file tools, a patch tool (`git apply` placement) and a tool that runs mdix-scaffold, working in a sandbox workspace; terminal sessions as training text | 🟢 Working (Linux; no agent loop yet) |
| `midman-agent` | The agent loop: a model, the tools, a task with checks that score the result, and the record of an episode | 🟢 Working (Linux; scripted models only, no trained model has run in it) |
| `midman-ubel`, `midman-game` | Ubel Stratum and game-engine integration | 🔵 Planned |
| `midman-runtime` | Loads a trained model from bytes and writes text with it (long prompts cut to fit the window, fill-in-the-middle, streaming): the one path of every app | 🟡 In progress (trained models have run through it, in `cli.yml` and on the chat page; the text they write is still poor) |
| `apps/midman-cli` | `midman info`, `generate`, `repl`: write text with a trained model from the command line, with `--json` | 🟡 In progress (`cli.yml` has run it on a trained model) |
| `apps/midman-server` | A local HTTP server with a streaming API and a one-page chat to try a model from a browser | 🟡 In progress (`cli.yml` has run it on a trained model) |
| `apps/midman-trainer` | `compile-rate`: has a model write the bodies of 12 short Rust functions, then compiles each with rustc and runs its unit test in a sandbox, so what a model writes is measured. `synth`: makes the in-house training corpus, short Rust functions written by a program from templates and checked by compiling them (the training commands are still the `train` example) | 🟡 In progress (`compile-rate` is checked by a self-check and has run on a GitHub runner; `synth` is tested and not yet trained on) |
| `apps/midman-gpu` | `probe`: times three hand-written CUDA kernels that multiply matrices, on the matrices of MidMan's models, next to the CPU kernel, on a free Kaggle GPU (`gpu-probe.yml`), to decide whether a GPU backend is worth building | 🟡 In progress (the kernels are checked on the CPU; nothing has run on a GPU yet) |

Each crate has a document in `docs/` that holds what it does, the decisions behind it, its benchmarks and tests, and a list of fixes and open problems by file.

## Crate dependency order

```
midman-foundation    (no workspace dependencies)
midman-model-config  (uses foundation)
midman-tensor        (uses foundation)
midman-tokenizer     (uses foundation)
midman-nn            (uses foundation, tensor)
midman-optim         (uses foundation, tensor)
midman-checkpoint    (uses foundation, tensor)
midman-model         (uses foundation, model-config, nn, tensor)
midman-data          (uses foundation, tokenizer)
midman-training      (uses foundation, tensor, nn, model, model-config, optim, checkpoint, data)
midman-api           (uses foundation, model, model-config, nn, optim, runtime, tensor)
midman-inference     (uses foundation, model-config, checkpoint)
midman-sandbox       (uses foundation)
midman-tools         (uses foundation, sandbox)
```

`midman-api` is also what the website runs in the browser.

## Getting started

Any recent stable Rust toolchain builds the workspace. The benchmark package needs Cargo 1.85 or newer; the other crates are also tested on Rust 1.75, per crate with `-p`.

```bash
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo fmt --all -- --check
python3 -m unittest discover -s scripts -p 'test_*.py'
```

The training path can be seen on the smallest size: a model that must learn one fixed batch. That test is ignored by default because it is slow in a debug build:

```bash
cargo test --release -p midman-model --locked -- --ignored
```

Train a tokenizer, build token shards, and check a source manifest:

```bash
cargo run --release -p midman-tokenizer --example train -- \
    --vocab 4096 --out tokenizer.txt --special '<|endoftext|>' training-dir

cargo run --release -p midman-data --example build_shards -- \
    --tokenizer tokenizer.txt --out shards/ < list-of-paths

cargo run --release -p midman-data --example check_manifest -- \
    data/manifest.txt --accepted accepted.txt
```

Train a model on those shards (the state is saved every `--save-every` steps, `--minutes` stops on a time budget, `--resume` continues a stopped run):

```bash
cargo run --release --features avx -p midman-training --example train -- \
    --shards shards/train --eval-shards shards/held --out run-out \
    --preset tiny --steps 2000 --batch 8 --seq 256
```

Write text with the trained model (`weights.safetensors` or `state.safetensors` from the run directory, and the run's `tokenizer.txt`; the model shape is worked out from the file):

```bash
cargo run --release -p midman-inference --example generate -- \
    --weights run-out/weights.safetensors --tokenizer tokenizer.txt \
    --prompt 'fn main() {' --max-new 200 --temperature 0.8 --top-k 40
```

The `Generate` workflow does the same from a phone: give it the id of a Train run and a prompt, and the text is in the job summary.

The commands of the ingestion script are listed at the top of `scripts/ingest.py`.

## The training corpus

The corpus is built from public repositories listed in [`data/manifest.txt`](data/README.md): each source is pinned to a commit, so the corpus can be rebuilt exactly. The rules:

- A source is used if its license is on the allow list: permissive licenses (MIT, Apache-2.0, BSD and the like) and weak copyleft (MPL and LGPL). The lists are in `crates/midman-data/src/license.rs`.
- A source with **no license** is used too, unless its own top-level files say otherwise (all rights reserved, no commercial use, no AI training and similar). Sources that the scan flags are left out; ones that were read and kept go in `data/notices-reviewed.txt`. This is a choice the project made. It is not a statement that code without a license is free to use.
- A source whose license exists but could not be identified is refused.
- Secrets are replaced before anything is tokenized, and documents that are identical are kept once.

Documentation (Markdown and reStructuredText) is a separate kind from code and is sampled on its own. The manifest has 565 sources, of which 501 pass the policy (394 Rust and 107 shell), among them 20 documentation, exercise and own-repository sources added by hand on 2026-11-06 and 2026-11-07.

This repository is proprietary: all rights reserved by MidManStudio, as the `License` file says.

## Training so far

One model, the Tiny preset, has been trained: 2,000 steps of 8 x 256 tokens (4.1 million tokens) on a sample of the corpus, on one CPU thread with the AVX kernels on a GitHub runner, at about 2,000 to 2,300 tokens a second. The loss on repositories that were held out of training went from 8.318 (a model that knows nothing) to 5.296 at step 250 and 3.914 at step 2,000, and it was still falling. A run that is stopped and resumed from its saved state gives the same held-out loss at every evaluation as one that is not stopped, to the three decimals shown (Train runs 1 and 4, the second continuing run 2 from step 438). None of the settings is tuned.

## Continuous integration

Fourteen GitHub Actions workflows, all started by hand (`workflow_dispatch`):

| Workflow | What it does |
|---|---|
| `ci.yml` | Format, clippy, build and test, for the whole workspace or one package |
| `docs.yml` | Check that the docs and the source agree, then build rustdoc |
| `security.yml` | Dependency advisories (`cargo audit`), a secret scan over the full history (gitleaks) and repository hygiene |
| `benchmarks.yml` | Criterion benchmarks and the plain C baselines |
| `train-smoke.yml` | A tiny model must learn a fixed batch, on several platforms |
| `data-smoke.yml` | The data pipeline must give byte-identical shards and batches on every platform |
| `ingest.yml` | Check the manifest against the license policy, fetch the sources and measure them, or propose a new manifest |
| `train.yml` | Build a corpus sample, train the vocabulary and the model within a time budget, write the losses to the summary, and continue a stopped run |
| `generate.yml` | Write text with the model of a Train run (its id or number, or `latest`) and show it in the job summary |
| `sandbox.yml` | Install bubblewrap, find out whether the sandbox of `midman-sandbox` works on a runner, and run its tests there with bubblewrap required |
| `crawl.yml` | Fetch the pages of the documentation sites in `data/web-sites.txt` as text with `scripts/crawl.py` (license gate, robots.txt, one request a second), and upload them with a manifest |
| `scaffold.yml` | Check out mdix-scaffold, install bubblewrap and its Python package, and run the tests of `midman-tools` with the real scripts, bubblewrap and `git` required |
| `midman-api-ffi.yml` | Test the C ABI from C and C++ |
| `deploy-site.yml` | Build the website and deploy it to Cloudflare Pages |

Details and the history of every fix are in `docs/ci-and-workflows.md`.

## Layout

```
crates/       the library crates (midman-*)
apps/         command line, server and trainer (stubs)
benches/      midman-bench: criterion benchmarks and C baselines
web/          the website: landing page, lab, test and benchmark pages, docs book
configs/      one TOML file per model-size preset
data/         the source manifest and its notes (no datasets are committed)
docs/         one document per crate, plus architecture, workspace and CI notes
scripts/      the helper scripts that CI uses, with self-tests and real captured fixtures
examples/     workspace-level examples (none yet)
tests/        workspace-level tests (none yet)
```

## Working rules

- Versions stay `0.0.1` during development; the first official release is `1.0.0`.
- `unsafe_code` is denied in the workspace. The crates that need it (`midman-api` for the C ABI, `midman-bench` for the C baselines, `midman-tensor` for the AVX kernels) say so at their crate roots, and the `undocumented_unsafe_blocks` lint is on, so every `unsafe` block needs a safety comment.
- Every source file starts with a NOTICE header that points to its section in `docs/`, and `scripts/check_docs.py` checks it.
- Profile before optimizing. A speed-up is kept only with a release-build measurement, and results stay bit-identical unless a change says otherwise.
- Apart from the benchmark package, the crates use only the standard library and each other.
- No weights, datasets or credentials are committed. `scripts/repo_hygiene.py` enforces it, and the secret scan covers the whole history.

## Related projects

- [Ubel Stratum](https://github.com/MidManStudio/ubel_stratum): the programming language the model is meant to learn.
- [Mid Engine](https://github.com/Mid-D-Man/mid-engine): the modular Rust game engine whose documentation and benchmarking conventions this repository follows.
- [DixScript-Rust](https://github.com/Mid-D-Man/DixScript-Rust): the `.mdix` configuration language.
- [mdix-scaffold](https://github.com/Mid-D-Man/mdix-scaffold): the replacement tooling used to deliver changes to this repository.
