// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "lib.rs"
// ============================================================================
//! The TPU probe: what the model's matrix products run at on a PJRT device.

pub mod commands;
pub mod pjrt;
pub mod probe;
pub mod programs;

pub use commands::run;
