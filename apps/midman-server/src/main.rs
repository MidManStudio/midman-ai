// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-server.md, section "main.rs"
// ============================================================================
//! The `midman-server` binary: reads the flags, loads the model, listens, serves.
//!
//! Exit codes (as `midman`): 1 the model could not be loaded, 2 a usage error, 3 the
//! environment is wrong (a file is missing, the address cannot be used).

use midman_runtime::LoadedModel;
use midman_server::{parse_args, serve, Parsed, USAGE};
use std::io::Write;
use std::net::TcpListener;
use std::process::ExitCode;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let settings = match parse_args(&args) {
        Ok(Parsed::Help) => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Ok(Parsed::Version) => {
            println!("midman-server {}", env!("CARGO_PKG_VERSION"));
            return ExitCode::SUCCESS;
        }
        Ok(Parsed::Run(settings)) => *settings,
        Err(message) => {
            eprintln!("midman-server: {message}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let read = |path: &std::path::Path| {
        std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
    };
    let (weights, tokenizer) = match (read(&settings.weights), read(&settings.tokenizer)) {
        (Ok(w), Ok(t)) => (w, t),
        (Err(e), _) | (_, Err(e)) => {
            eprintln!("midman-server: {e}");
            return ExitCode::from(3);
        }
    };
    let Ok(tokenizer) = String::from_utf8(tokenizer) else {
        eprintln!("midman-server: {}: not UTF-8 text", settings.tokenizer.display());
        return ExitCode::from(3);
    };
    let model = match LoadedModel::from_bytes(&weights, &tokenizer, settings.preset) {
        Ok(model) => Arc::new(model),
        Err(e) => {
            eprintln!("midman-server: {e}");
            return ExitCode::FAILURE;
        }
    };
    let listener = match TcpListener::bind((settings.host.as_str(), settings.port)) {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("midman-server: cannot listen on {}:{}: {e}", settings.host, settings.port);
            return ExitCode::from(3);
        }
    };
    let info = model.info();
    eprintln!(
        "midman-server: preset {}, {} parameters, vocabulary {}, room for {} tokens",
        info.preset, info.parameters, info.vocab_size, info.window
    );
    match listener.local_addr() {
        Ok(addr) => {
            println!("listening on http://{addr}/");
            let _ = std::io::stdout().flush();
        }
        Err(e) => {
            eprintln!("midman-server: {e}");
            return ExitCode::from(3);
        }
    }
    serve(&listener, &model, &settings.config, &AtomicBool::new(false));
    ExitCode::SUCCESS
}
