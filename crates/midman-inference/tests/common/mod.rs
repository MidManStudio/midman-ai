// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "tests/common/mod.rs"
// ============================================================================
//! Shared helpers: a small random model, and its weights as a checkpoint.
#![allow(dead_code)]

use midman_checkpoint::{parameters_to_file, TensorFile};
use midman_foundation::Rng;
use midman_inference::{Engine, Weights};
use midman_model::MidManModel;
use midman_model_config::ModelConfig;
use midman_nn::Module;
use std::collections::BTreeMap;

/// A model small enough for debug builds: 2 layers, width 16, a vocabulary of 20 and room
/// for 16 positions.
pub fn config(n_heads: usize, n_kv_heads: usize, tie_embeddings: bool) -> ModelConfig {
    ModelConfig {
        vocab_size: 20,
        d_model: 16,
        n_layers: 2,
        n_heads,
        n_kv_heads,
        d_ff: 24,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings,
    }
}

/// A model whose weights are drawn at `std`. The default 0.02 makes every logit nearly equal,
/// which would hide a wrong layer; 0.3 spreads them.
///
/// A fresh model has every norm weight at 1, which would hide a layer that used the wrong
/// norm (the weights of two norms would be the same numbers), so the norm weights are drawn
/// from 0.5 to 1.5, as training makes them differ.
pub fn model(config: &ModelConfig, std: f32, seed: u64) -> MidManModel {
    let mut rng = Rng::seed_from_u64(seed);
    let mut model = MidManModel::with_init_std(config, std, &mut rng).unwrap();
    let mut noise = Rng::seed_from_u64(seed ^ 0x5eed);
    for param in model.parameters_mut() {
        if param.name().ends_with("_norm.weight") {
            let values: Vec<f32> = (0..param.numel()).map(|_| noise.uniform(0.5, 1.5)).collect();
            param.set_data(&values).unwrap();
        }
    }
    model
}

/// The model's weights as a checkpoint file.
pub fn weights_file(model: &MidManModel) -> TensorFile {
    parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap()
}

/// An engine over the model's weights, loaded through the checkpoint path.
pub fn engine_of(model: &MidManModel) -> Engine {
    let weights = Weights::from_file(&weights_file(model), model.config()).unwrap();
    Engine::new(weights).unwrap()
}

/// The raw bits of some floats, for exact comparison.
pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// Token ids that are the same for a given `seed`, below `vocab`.
pub fn tokens(len: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..len).map(|_| rng.below(vocab) as u32).collect()
}
