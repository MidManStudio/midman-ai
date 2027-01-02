// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "lib.rs"
// ============================================================================
//! The command line of the trainer: tools for the training side of MidMan.
//!
//! Commands: `compile-rate` (how much of the Rust a trained model writes parses, compiles and
//! passes its tests), `synth` (makes the in-house training corpus and checks it by compiling
//! it), `help`, `version`. Every command takes `--json` for one stable JSON
//! document on one line. Exit codes: 0 done, 1 the thing asked failed, 2 a usage error, 3 the
//! environment is wrong (a file is missing or unreadable, or there is no `rustc` or sandbox).
//!
//! [`run`] takes the streams as arguments so the whole command line can be tested in-process.

mod args;
pub mod chat;
mod commands;
mod error;
pub mod eval;
pub mod families;
pub mod judge;
pub mod requests;
pub mod scan;
pub mod synth;
pub mod tasks;
pub mod verify;

pub use commands::run;
pub use error::Kind;
