// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "lib.rs"
// ============================================================================
//! midman-cli: the command line of MidMan.
//!
//! Commands: `info` (what a trained model is), `generate` (write text, or fill a gap),
//! `repl` (one prompt a line from standard input), `help`. Every command takes `--json` for
//! one stable JSON document on one line. Exit codes: 0 done, 1 the thing asked failed, 2 a
//! usage error, 3 the environment is wrong (a file is missing or unreadable).
//!
//! [`run`] takes the streams as arguments so the whole command line can be tested in-process.

mod args;
mod commands;
mod error;

pub use commands::run;
pub use error::Kind;
