// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "tests/parity.rs"
// ============================================================================
//! The engine against the training model, and the cache against itself.

mod common;

use common::{bits, config, engine_of, model, tokens};
use midman_inference::Engine;
use midman_model::MidManModel;
use midman_model_config::{ModelConfig, Preset};

/// The largest difference between two logit lists, and the largest logit magnitude.
fn spread(ours: &[f32], theirs: &[f32]) -> (f32, f32) {
    assert_eq!(ours.len(), theirs.len());
    let diff = ours.iter().zip(theirs).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
    let scale = theirs.iter().map(|v| v.abs()).fold(0.0, f32::max);
    (diff, scale)
}

/// The training model's logits for one sequence, `[len, vocab]`.
fn reference(model: &MidManModel, ids: &[u32]) -> Vec<f32> {
    let ids: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    model.forward(&ids, 1, ids.len()).unwrap().to_vec()
}

fn assert_close_to_training(model: &MidManModel, engine: &Engine, ids: &[u32], label: &str) {
    let theirs = reference(model, ids);
    let ours = engine.forward_all(&mut engine.new_cache(), ids).unwrap();
    let (diff, scale) = spread(&ours, &theirs);
    assert!(scale > 0.5, "{label}: the logits are too flat to test anything ({scale})");
    assert!(diff <= 1e-5 * (1.0 + scale), "{label}: largest difference {diff} at scale {scale}");
}

#[test]
fn the_logits_match_the_training_model_for_every_head_layout() {
    for (n_heads, n_kv_heads, tied) in
        [(4, 4, true), (4, 2, false), (4, 1, true), (2, 2, false), (2, 1, true)]
    {
        let cfg = config(n_heads, n_kv_heads, tied);
        let m = model(&cfg, 0.3, 11);
        let engine = engine_of(&m);
        let ids = tokens(12, cfg.vocab_size, 1);
        assert_close_to_training(
            &m,
            &engine,
            &ids,
            &format!("{n_heads} heads, {n_kv_heads} kv, tied {tied}"),
        );
    }
}

#[test]
fn the_logits_match_at_the_longest_and_the_shortest_sequence() {
    let cfg = config(4, 2, true);
    let m = model(&cfg, 0.3, 12);
    let engine = engine_of(&m);
    assert_close_to_training(
        &m,
        &engine,
        &tokens(cfg.max_seq_len, cfg.vocab_size, 2),
        "full length",
    );
    assert_close_to_training(&m, &engine, &tokens(1, cfg.vocab_size, 3), "one token");
}

#[test]
fn the_logits_match_for_the_preset_shapes() {
    for (preset, len) in [(Preset::Smoke, 24), (Preset::Tiny, 6)] {
        let cfg = preset.default_config();
        let m = model(&cfg, 0.3, 13);
        let engine = engine_of(&m);
        assert_close_to_training(&m, &engine, &tokens(len, cfg.vocab_size, 4), preset.name());
    }
}

#[test]
fn feeding_token_by_token_gives_the_same_bits_as_all_at_once() {
    let cfg = config(4, 2, false);
    let m = model(&cfg, 0.3, 14);
    let engine = engine_of(&m);
    let ids = tokens(13, cfg.vocab_size, 5);
    let all = engine.forward_all(&mut engine.new_cache(), &ids).unwrap();
    let mut cache = engine.new_cache();
    for (i, &id) in ids.iter().enumerate() {
        let one = engine.forward(&mut cache, &[id]).unwrap();
        assert_eq!(
            bits(&one),
            bits(&all[i * cfg.vocab_size..(i + 1) * cfg.vocab_size]),
            "position {i}"
        );
    }
    assert_eq!(cache.len(), ids.len());
}

#[test]
fn any_split_of_a_prompt_gives_the_same_bits() {
    let cfg = config(4, 1, true);
    let m = model(&cfg, 0.3, 15);
    let engine = engine_of(&m);
    let ids = tokens(12, cfg.vocab_size, 6);
    let whole = engine.forward(&mut engine.new_cache(), &ids).unwrap();
    for split in [vec![3, 5, 4], vec![1, 11], vec![11, 1], vec![6, 6], vec![12]] {
        let mut cache = engine.new_cache();
        let mut at = 0;
        let mut last = Vec::new();
        for part in &split {
            last = engine.forward(&mut cache, &ids[at..at + part]).unwrap();
            at += part;
        }
        assert_eq!(bits(&last), bits(&whole), "split {split:?}");
    }
}

#[test]
fn forward_is_the_last_row_of_forward_all() {
    let cfg = config(2, 1, false);
    let engine = engine_of(&model(&cfg, 0.3, 16));
    let ids = tokens(9, cfg.vocab_size, 7);
    let all = engine.forward_all(&mut engine.new_cache(), &ids).unwrap();
    let last = engine.forward(&mut engine.new_cache(), &ids).unwrap();
    assert_eq!(last.len(), cfg.vocab_size);
    assert_eq!(bits(&last), bits(&all[8 * cfg.vocab_size..]));
}

#[test]
fn a_position_never_sees_the_future() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 17));
    let a = tokens(10, cfg.vocab_size, 8);
    let mut b = a.clone();
    for id in &mut b[6..] {
        *id = (*id + 7) % cfg.vocab_size as u32;
    }
    assert_ne!(a, b);
    let la = engine.forward_all(&mut engine.new_cache(), &a).unwrap();
    let lb = engine.forward_all(&mut engine.new_cache(), &b).unwrap();
    let v = cfg.vocab_size;
    assert_eq!(bits(&la[..6 * v]), bits(&lb[..6 * v]));
    assert_ne!(bits(&la[6 * v..]), bits(&lb[6 * v..]));
}

#[test]
fn truncating_and_feeding_again_repeats_the_run() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 18));
    let ids = tokens(10, cfg.vocab_size, 9);
    let mut cache = engine.new_cache();
    let first = engine.forward(&mut cache, &ids).unwrap();
    cache.truncate(4);
    assert_eq!(cache.len(), 4);
    let again = engine.forward(&mut cache, &ids[4..]).unwrap();
    assert_eq!(bits(&first), bits(&again));
    // A different continuation after the cut differs, and the cache followed it.
    cache.truncate(4);
    let other = engine.forward(&mut cache, &[1, 2, 3, 4, 5, 6]).unwrap();
    assert_ne!(bits(&first), bits(&other));
    assert_eq!(cache.len(), 10);
    // Clearing starts over.
    cache.clear();
    assert_eq!(bits(&engine.forward(&mut cache, &ids).unwrap()), bits(&first));
}

#[test]
fn two_caches_on_one_engine_do_not_touch_each_other() {
    let cfg = config(4, 2, false);
    let engine = engine_of(&model(&cfg, 0.3, 19));
    let a = tokens(8, cfg.vocab_size, 10);
    let b = tokens(8, cfg.vocab_size, 11);
    let alone_a = engine.forward(&mut engine.new_cache(), &a).unwrap();
    let alone_b = engine.forward(&mut engine.new_cache(), &b).unwrap();
    let (mut ca, mut cb) = (engine.new_cache(), engine.new_cache());
    let (mut la, mut lb) = (Vec::new(), Vec::new());
    for i in 0..8 {
        la = engine.forward(&mut ca, &a[i..=i]).unwrap();
        lb = engine.forward(&mut cb, &b[i..=i]).unwrap();
    }
    assert_eq!(bits(&la), bits(&alone_a));
    assert_eq!(bits(&lb), bits(&alone_b));
}

#[test]
fn the_longest_prompt_fits_exactly_and_one_more_does_not() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 20));
    let mut cache = engine.new_cache();
    engine.forward(&mut cache, &tokens(cfg.max_seq_len, cfg.vocab_size, 12)).unwrap();
    assert_eq!(cache.remaining(), 0);
    let err = engine.forward(&mut cache, &[1]).unwrap_err().to_string();
    assert!(err.contains("do not fit"), "{err}");
    assert_eq!(cache.len(), cfg.max_seq_len);
}

#[test]
fn a_refused_call_leaves_the_cache_as_it_was() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 21));
    let ids = tokens(6, cfg.vocab_size, 13);
    let clean = engine.forward(&mut engine.new_cache(), &ids).unwrap();

    let mut cache = engine.new_cache();
    engine.forward(&mut cache, &ids[..3]).unwrap();
    assert!(engine.forward(&mut cache, &[]).is_err());
    let bad_id = engine.forward(&mut cache, &[1, cfg.vocab_size as u32]).unwrap_err().to_string();
    assert!(bad_id.contains("token id"), "{bad_id}");
    assert!(engine.forward(&mut cache, &vec![1; cfg.max_seq_len]).is_err());
    assert_eq!(cache.len(), 3);
    let rest = engine.forward(&mut cache, &ids[3..]).unwrap();
    assert_eq!(bits(&rest), bits(&clean));
}

#[test]
fn a_cache_from_another_shape_is_refused() {
    let engine = engine_of(&model(&config(4, 2, true), 0.3, 22));
    let other = engine_of(&model(&ModelConfig { n_layers: 3, ..config(4, 2, true) }, 0.3, 22));
    let mut cache = other.new_cache();
    let err = engine.forward(&mut cache, &[1]).unwrap_err().to_string();
    assert!(err.contains("another shape"), "{err}");
    assert!(cache.is_empty());
}

#[test]
fn the_cache_grows_by_the_documented_amount() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 23));
    let mut cache = engine.new_cache();
    engine.forward(&mut cache, &tokens(5, cfg.vocab_size, 14)).unwrap();
    // kv_dim = 2 kv heads * head dim 4 = 8; 2 (keys, values) * 2 layers * 5 positions * 8 * 4 bytes.
    assert_eq!(cache.bytes(), 2 * 2 * 5 * 8 * 4);
}
