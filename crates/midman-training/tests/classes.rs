// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "tests/classes.rs"
// ============================================================================
//! The loss by kind of token must agree with the evaluation the trainer already prints, and
//! must see a model that has learned something.

use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::ModelConfig;
use midman_training::{
    evaluate_classes, evaluate_model, ClassTable, TrainConfig, Trainer, STANDARD_CLASSES,
};

fn model_config(d_model: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: 12,
        d_model,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 2 * d_model,
        max_seq_len: 8,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: true,
    }
}

/// A repeating pattern of five tokens; `tokens` of them make `(tokens - 1) / 8` sequences.
fn data(tokens: usize) -> Sequences {
    let ids: Vec<u32> = (0..tokens).map(|i| ((i * 7 + i / 5) % 5) as u32).collect();
    Sequences::new(vec![TokenShard::new(12, 11, ids).unwrap()], 8).unwrap()
}

/// Token 0..=3 are one kind, 4..=11 another.
fn table() -> ClassTable {
    let of = (0..12).map(|i| usize::from(i >= 4)).collect();
    ClassTable::new(vec!["low".to_string(), "high".to_string()], of).unwrap()
}

#[test]
fn the_all_row_is_the_loss_the_trainer_prints_and_the_kinds_add_up_to_it() {
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let data = data(401);
    for (batch, batches) in [(4, 3), (8, 2), (50, 5), (3, 1000)] {
        let want = evaluate_model(&model, &data, batch, batches).unwrap();
        let got = evaluate_classes(&model, &data, batch, batches, &table()).unwrap();
        assert_eq!(got.all.tokens, want.tokens, "{batch}x{batches}");
        assert!((got.all.loss - want.loss).abs() < 1e-4, "{} vs {}", got.all.loss, want.loss);
        // The kinds do not overlap: their tokens add up, and so do their losses.
        let tokens: u64 = got.classes.iter().map(|c| c.tokens).sum();
        assert_eq!(tokens, got.all.tokens);
        let mean: f64 = got
            .classes
            .iter()
            .filter(|c| c.tokens > 0)
            .map(|c| f64::from(c.loss) * c.tokens as f64)
            .sum::<f64>()
            / got.all.tokens as f64;
        assert!((mean - f64::from(got.all.loss)).abs() < 1e-4, "{mean} vs {}", got.all.loss);
        let hits: f64 = got
            .classes
            .iter()
            .filter(|c| c.tokens > 0)
            .map(|c| f64::from(c.top1) * c.tokens as f64)
            .sum::<f64>()
            / got.all.tokens as f64;
        assert!((hits - f64::from(got.all.top1)).abs() < 1e-4);
    }
}

#[test]
fn the_tokens_of_each_kind_are_the_targets_of_that_kind() {
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let data = data(401);
    let got = evaluate_classes(&model, &data, 4, 3, &table()).unwrap();
    // The pattern only has tokens 0 to 4: token 4 is the only one of the `high` kind.
    let rows = 12;
    let expected_high = (0..rows)
        .map(|r| {
            let at = r * data.len() / rows;
            let window = data.window(at).unwrap();
            window[1..].iter().filter(|&&t| t >= 4).count() as u64
        })
        .sum::<u64>();
    assert_eq!(got.classes[1].tokens, expected_high);
    assert_eq!(got.classes[0].tokens + got.classes[1].tokens, 12 * 8);
}

#[test]
fn a_model_that_has_learned_the_pattern_is_better_than_one_that_has_not() {
    let untrained = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let before = evaluate_classes(&untrained, &data(401), 4, 3, &table()).unwrap();
    let mut config = TrainConfig::new(2, 8, 200);
    config.max_lr = 1e-2;
    config.seed = 11;
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let mut trainer = Trainer::new(model, config, data(401)).unwrap();
    for _ in 0..200 {
        trainer.step().unwrap();
    }
    let after = evaluate_classes(trainer.model(), &data(401), 4, 3, &table()).unwrap();
    assert!(after.all.loss < before.all.loss * 0.5, "{} vs {}", after.all.loss, before.all.loss);
    // The first token of every window has nothing before it, so even a perfect model cannot
    // get all of them: a few in eight are out of its reach.
    assert!(after.all.top1 > 0.75, "a repeating pattern is learnable: {}", after.all.top1);
    assert!(after.all.top1 > before.all.top1 + 0.3, "{} vs {}", after.all.top1, before.all.top1);
}

#[test]
fn a_table_or_data_that_does_not_fit_the_model_is_an_error() {
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let short = ClassTable::new(vec!["x".to_string()], vec![0; 5]).unwrap();
    let message = evaluate_classes(&model, &data(401), 4, 3, &short).unwrap_err().to_string();
    assert!(message.contains("class table has 5 tokens"), "{message}");
    let other = Sequences::new(vec![TokenShard::new(7, 6, vec![0; 100]).unwrap()], 8).unwrap();
    assert!(evaluate_classes(&model, &other, 4, 3, &table()).is_err());
    assert!(evaluate_classes(&model, &data(401), 0, 3, &table()).is_err());
    assert!(evaluate_classes(&model, &data(401), 4, 0, &table()).is_err());
}

#[test]
fn the_standard_kinds_are_the_six_named_ones() {
    assert_eq!(STANDARD_CLASSES.len(), 6);
    let bytes: Vec<Vec<u8>> = (0..12u8).map(|b| vec![b'a' + b]).collect();
    let standard = ClassTable::standard(&bytes);
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let got = evaluate_classes(&model, &data(401), 4, 3, &standard).unwrap();
    assert_eq!(got.classes.len(), 6);
    let names: Vec<&str> = got.classes.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, STANDARD_CLASSES);
    // Every token is a letter, so every token is a word.
    assert_eq!(got.classes[4].tokens, got.all.tokens);
}

#[test]
fn a_batch_larger_than_the_data_is_all_the_data_not_nothing() {
    // 50 sequences and a batch of 500: one batch of 50, for the evaluator and for the kinds.
    let model = MidManModel::new(&model_config(16), &mut Rng::seed_from_u64(3)).unwrap();
    let data = data(401);
    let one = evaluate_model(&model, &data, 500, 5).unwrap();
    assert_eq!((one.batches, one.tokens), (1, 50 * 8));
    assert!(one.loss.is_finite(), "{}", one.loss);
    let kinds = evaluate_classes(&model, &data, 500, 5, &table()).unwrap();
    assert_eq!(kinds.all.tokens, 50 * 8);
    assert!((kinds.all.loss - one.loss).abs() < 1e-4);
}
