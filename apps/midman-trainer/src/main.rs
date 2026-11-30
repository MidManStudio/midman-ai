// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "main.rs"
// ============================================================================
//! The `midman-trainer` program: reads the command line and exits with the code the run gives.

use std::io::{stderr, stdout};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = midman_trainer::run(&args, &mut stdout().lock(), &mut stderr().lock());
    ExitCode::from(code)
}
