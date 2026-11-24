// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "main.rs"
// ============================================================================
//! The `midman` binary: passes the arguments and the standard streams to [`midman_cli::run`].

use std::io::{stderr, stdin, stdout};
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code =
        midman_cli::run(&args, &mut stdin().lock(), &mut stdout().lock(), &mut stderr().lock());
    ExitCode::from(code)
}
