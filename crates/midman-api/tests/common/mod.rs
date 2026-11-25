// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-api.md, section "tests/common/mod.rs"
// ============================================================================
//! A small random model and its vocabulary, for the tests that need a trained one's files.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use std::collections::BTreeMap;

/// A vocabulary of the 256 bytes and the 8 special tokens.
pub fn tokenizer() -> Tokenizer {
    Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens()).unwrap()
}

/// Its text, as `tokenizer.txt` holds it.
pub fn tokenizer_text() -> String {
    tokenizer().to_text()
}

/// The bytes of a `weights.safetensors` of a random Smoke model with this seed.
pub fn model_bytes(seed: u64) -> Vec<u8> {
    let config = Preset::Smoke.config(tokenizer().vocab_size());
    let model = MidManModel::new(&config, &mut Rng::seed_from_u64(seed)).unwrap();
    parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap().to_bytes().unwrap()
}
