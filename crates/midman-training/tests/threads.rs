// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "tests/threads.rs"
// ============================================================================
//! A training run takes the same steps whatever number of threads the tensor operations use:
//! the loss, the gradient norm and every weight are the same bits.
//!
//! The model is big enough that its products, its softmax and its loss are shared out over
//! the threads (a row count and widths above the crate's minimum of work), and small enough to
//! run in a few seconds.

use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::ModelConfig;
use midman_nn::Module;
use midman_tensor::with_threads;
use midman_training::{TrainConfig, Trainer};

const STEPS: u64 = 3;

fn model_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 97,
        d_model: 64,
        n_layers: 2,
        n_heads: 4,
        n_kv_heads: 2,
        d_ff: 128,
        max_seq_len: 32,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: true,
    }
}

fn data() -> Sequences {
    let ids: Vec<u32> = (0..2_000).map(|i| ((i * 31 + i / 7) % 96) as u32).collect();
    Sequences::new(vec![TokenShard::new(97, 96, ids).unwrap()], 32).unwrap()
}

/// The loss and gradient norm of each step, and all the weights, as bits.
fn run(threads: usize) -> (Vec<(u32, u32)>, Vec<u32>) {
    with_threads(threads, || {
        let model = MidManModel::new(&model_config(), &mut Rng::seed_from_u64(5)).unwrap();
        let mut config = TrainConfig::new(4, 32, STEPS);
        config.max_lr = 5e-3;
        config.seed = 3;
        let mut trainer = Trainer::new(model, config, data()).unwrap();
        let mut steps = Vec::new();
        while !trainer.done() {
            let report = trainer.step().unwrap();
            steps.push((report.loss.to_bits(), report.grad_norm.to_bits()));
        }
        let mut weights = Vec::new();
        for parameter in trainer.model().parameters() {
            weights.extend(parameter.tensor().data().iter().map(|v| v.to_bits()));
        }
        (steps, weights)
    })
}

#[test]
fn the_steps_and_the_weights_are_the_same_bits_for_every_thread_count() {
    let (want_steps, want_weights) = run(1);
    assert_eq!(want_steps.len(), STEPS as usize);
    for threads in [2, 3, 4, 7] {
        let (steps, weights) = run(threads);
        assert_eq!(want_steps, steps, "steps on {threads} threads");
        assert_eq!(want_weights, weights, "weights on {threads} threads");
    }
}
