// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-bench.md, section "inference.rs"
// ============================================================================
//! Benchmarks for generation: one decode step with the key/value cache against running the
//! training model over the whole text again, and feeding a prompt.
//!
//! The elements throughput is tokens, so the raw log reports tokens per second. A variant
//! named `baseline-*` is the reference (badged by `scripts/bench_summary.py`): for decoding it
//! is what generation costs without a cache, the training model's forward pass over the whole
//! text to get one token. The setup checks that the engine and the training model agree on the
//! logits before anything is timed.

// `criterion_group!` expands to an undocumented `pub fn`, which `missing_docs` flags.
#![allow(missing_docs)]

use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_inference::{Engine, Weights};
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use std::collections::BTreeMap;
use std::time::Duration;

/// A model with its engine, built from the same random weights through a checkpoint.
fn setup(preset: Preset) -> (MidManModel, Engine) {
    let config = preset.default_config();
    let model = MidManModel::with_init_std(&config, 0.3, &mut Rng::seed_from_u64(1)).unwrap();
    let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
    let engine = Engine::new(Weights::from_file(&file, &config).unwrap()).unwrap();
    (model, engine)
}

fn tokens(vocab: usize, count: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..count).map(|_| rng.below(vocab) as u32).collect()
}

/// Panics unless the engine's logits for the last position are the training model's.
fn check_agreement(model: &MidManModel, engine: &Engine, ids: &[u32]) {
    let as_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let theirs = model.forward(&as_usize, 1, ids.len()).unwrap().to_vec();
    let vocab = model.config().vocab_size;
    let theirs = &theirs[(ids.len() - 1) * vocab..];
    let ours = engine.forward(&mut engine.new_cache(), ids).unwrap();
    let scale = theirs.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let diff = ours.iter().zip(theirs).fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff <= 1e-4 * (1.0 + scale), "the engine and the model disagree: {diff}");
}

/// One new token at position `position`, with and without the cache.
fn decode_group(c: &mut Criterion, name: &str, preset: Preset, position: usize, slow: bool) {
    let (model, engine) = setup(preset);
    let vocab = model.config().vocab_size;
    let text = tokens(vocab, position + 1, 2);
    check_agreement(&model, &engine, &text);
    let text_usize: Vec<usize> = text.iter().map(|&i| i as usize).collect();

    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(1));
    if slow {
        group.sample_size(10).measurement_time(Duration::from_secs(10));
    }
    group.bench_function("baseline-recompute", |bench| {
        bench.iter(|| model.forward(&text_usize, 1, text_usize.len()).unwrap())
    });
    let mut cache = engine.new_cache();
    engine.forward(&mut cache, &text[..position]).unwrap();
    let last = [text[position]];
    group.bench_function("decode-step", |bench| {
        bench.iter(|| {
            let logits = engine.forward(&mut cache, &last).unwrap();
            cache.truncate(position); // back to the same state for the next iteration
            logits
        })
    });
    group.finish();
}

fn decode_smoke(c: &mut Criterion) {
    decode_group(c, "decode_smoke_pos64", Preset::Smoke, 64, false);
}

fn decode_tiny(c: &mut Criterion) {
    decode_group(c, "decode_tiny_pos128", Preset::Tiny, 128, true);
}

/// Feeding a prompt of 128 tokens to an empty cache, against the training forward pass.
fn prefill_tiny(c: &mut Criterion) {
    let (model, engine) = setup(Preset::Tiny);
    let ids = tokens(model.config().vocab_size, 128, 3);
    check_agreement(&model, &engine, &ids);
    let ids_usize: Vec<usize> = ids.iter().map(|&i| i as usize).collect();

    let mut group = c.benchmark_group("prefill_tiny_t128");
    group.throughput(Throughput::Elements(128));
    group.sample_size(10).measurement_time(Duration::from_secs(10));
    group.bench_function("baseline-train-forward", |bench| {
        bench.iter(|| model.forward(&ids_usize, 1, 128).unwrap())
    });
    let mut cache = engine.new_cache();
    group.bench_function("prefill", |bench| {
        bench.iter(|| {
            cache.clear();
            engine.forward(&mut cache, &ids).unwrap()
        })
    });
    group.finish();
}

criterion_group!(benches, decode_smoke, decode_tiny, prefill_tiny);
criterion_main!(benches);
