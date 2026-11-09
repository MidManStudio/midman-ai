// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "lib.rs"
// ============================================================================
//! midman-inference: text generation from a trained MidMan checkpoint.
//!
//! - [`Weights`] reads a `weights.safetensors` or `state.safetensors` of a training run into
//!   plain vectors, strictly.
//! - [`Engine`] runs the model with a [`KvCache`]: a prompt is fed once and every later token
//!   costs one step instead of a pass over the whole text.
//! - [`Sampler`] chooses the next token (greedy, temperature, top-k, top-p, a repetition
//!   penalty, banned tokens).
//! - [`Session`] ties them together and streams the tokens it produces; [`Utf8Stream`] turns
//!   their bytes into text.
//!
//! The crate does not know the tokenizer: a session takes and returns token ids. The
//! `generate` example puts a tokenizer in front of it.
//!
//! ```
//! use midman_checkpoint::parameters_to_file;
//! use midman_foundation::Rng;
//! use midman_inference::{Engine, GenerateOptions, SamplerConfig, Session, Weights};
//! use midman_model::MidManModel;
//! use midman_model_config::ModelConfig;
//! use midman_nn::Module;
//! use std::collections::BTreeMap;
//!
//! // A tiny random model stands in for a trained one.
//! let config = ModelConfig {
//!     vocab_size: 16, d_model: 8, n_layers: 1, n_heads: 2, n_kv_heads: 1, d_ff: 16,
//!     max_seq_len: 32, rope_theta: 10_000.0, norm_eps: 1e-5, tie_embeddings: true,
//! };
//! let model = MidManModel::new(&config, &mut Rng::seed_from_u64(1)).unwrap();
//! let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
//!
//! let engine = Engine::new(Weights::from_file(&file, &config).unwrap()).unwrap();
//! let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
//! let options = GenerateOptions { max_new_tokens: 5, stop_tokens: vec![] };
//! let out = session.generate(&[3, 1, 4], &options, |_token| true).unwrap();
//! assert_eq!(out.tokens.len(), 5);
//! ```

mod cache;
mod engine;
mod generate;
mod kernels;
mod rope;
mod sampler;
mod utf8;
mod weights;

pub use cache::KvCache;
pub use engine::Engine;
pub use generate::{FinishReason, GenerateOptions, Generation, Session};
pub use rope::Rope;
pub use sampler::{Sampler, SamplerConfig};
pub use utf8::Utf8Stream;
pub use weights::Weights;
