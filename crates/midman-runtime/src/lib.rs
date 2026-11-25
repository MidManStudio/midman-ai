// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-runtime.md, section "lib.rs"
// ============================================================================
//! midman-runtime: load a trained MidMan model from bytes and write text with it.
//!
//! One path for every front end: the command line, the server and (later) the browser all
//! load a model with [`LoadedModel::from_bytes`] and write with [`LoadedModel::generate`].
//! The crate reads no file and keeps no clock, so it builds for `wasm32` as it is: the caller
//! brings the bytes of `weights.safetensors` and the text of `tokenizer.txt`, and measures
//! time if it wants to.
//!
//! ```
//! use midman_checkpoint::parameters_to_file;
//! use midman_foundation::Rng;
//! use midman_model::MidManModel;
//! use midman_model_config::Preset;
//! use midman_nn::Module;
//! use midman_runtime::{LoadedModel, Request};
//! use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
//! use std::collections::BTreeMap;
//!
//! // A random model and a bytes-only vocabulary stand in for a trained run.
//! let tokenizer =
//!     Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens()).unwrap();
//! let config = Preset::Smoke.config(tokenizer.vocab_size());
//! let model = MidManModel::new(&config, &mut Rng::seed_from_u64(1)).unwrap();
//! let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
//!
//! let loaded =
//!     LoadedModel::from_bytes(&file.to_bytes().unwrap(), &tokenizer.to_text(), None).unwrap();
//! let request = Request { prompt: "fn main".to_string(), max_new: 4, ..Request::default() };
//! let out = loaded.generate(&request, |_piece| true).unwrap();
//! assert!(out.new_tokens <= 4);
//! ```

mod model;
mod request;
mod writer;

pub use model::{Info, LoadedModel};
pub use request::{Finish, Output, Request};
pub use writer::{Step, Writer};
