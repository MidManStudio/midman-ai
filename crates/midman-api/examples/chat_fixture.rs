// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-api.md, section "examples/chat_fixture.rs"
// ============================================================================
//! Writes the files the chat page's tests need: a small random model (`weights.safetensors`),
//! its vocabulary (`tokenizer.txt`) and `expected.json`, the text the native build writes for a
//! few requests, so a test can check that the WebAssembly build writes the same.
//!
//! Usage: `cargo run -p midman-api --example chat_fixture -- <directory>`

#[path = "../tests/common/mod.rs"]
mod common;

use midman_runtime::{LoadedModel, Request};
use std::fmt::Write as _;

/// A JSON string literal: quotes, backslashes and control characters escaped.
fn json_string(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if u32::from(c) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let Some(dir) = std::env::args().nth(1) else {
        eprintln!("usage: chat_fixture <directory>");
        std::process::exit(2);
    };
    let dir = std::path::PathBuf::from(dir);
    std::fs::create_dir_all(&dir).expect("cannot create the directory");
    let weights = common::model_bytes(1);
    let tokenizer = common::tokenizer_text();
    std::fs::write(dir.join("weights.safetensors"), &weights).expect("cannot write the weights");
    std::fs::write(dir.join("tokenizer.txt"), &tokenizer).expect("cannot write the tokenizer");
    let model = LoadedModel::from_bytes(&weights, &tokenizer, None).expect("cannot load");

    let base = Request::default();
    let requests = [
        Request { prompt: "fn main() {".into(), max_new: 40, ..base.clone() },
        Request { prompt: "let x = ".into(), max_new: 30, temperature: 0.0, ..base.clone() },
        Request {
            prompt: "fn f() {".into(),
            suffix: Some("}".into()),
            max_new: 20,
            seed: 7,
            ..base.clone()
        },
        Request {
            prompt: "y".repeat(300),
            max_new: 100,
            temperature: 1.5,
            top_k: 0,
            top_p: 1.0,
            seed: 3,
            ..base.clone()
        },
        Request { prompt: "<|command|>ls".into(), special: true, max_new: 10, ..base },
    ];
    let mut json = String::from("{\"info\":{");
    let info = model.info();
    let _ = write!(
        json,
        "\"preset\":{},\"parameters\":{},\"vocab_size\":{},\"window\":{},\"fim\":{}}},\"requests\":[",
        json_string(info.preset.name()),
        info.parameters,
        info.vocab_size,
        info.window,
        info.fim
    );
    for (i, request) in requests.iter().enumerate() {
        let out = model.generate(request, |_| true).expect("cannot write");
        if i > 0 {
            json.push(',');
        }
        let _ = write!(
            json,
            "{{\"prompt\":{},\"suffix\":{},\"max_new\":{},\"temperature\":{},\"top_k\":{},\"top_p\":{},\"repetition_penalty\":{},\"repetition_window\":{},\"seed\":{},\"special\":{},\"keep_special\":{},\"text\":{},\"finish\":{},\"prompt_tokens\":{},\"dropped_tokens\":{},\"new_tokens\":{}}}",
            json_string(&request.prompt),
            request.suffix.as_deref().map_or("null".to_string(), json_string),
            request.max_new,
            request.temperature,
            request.top_k,
            request.top_p,
            request.repetition_penalty,
            request.repetition_window,
            request.seed,
            request.special,
            request.keep_special,
            json_string(&out.text),
            json_string(out.finish.as_str()),
            out.prompt_tokens,
            out.dropped_tokens,
            out.new_tokens
        );
    }
    json.push_str("]}");
    std::fs::write(dir.join("expected.json"), json).expect("cannot write expected.json");
    println!("wrote {} ({} bytes of weights)", dir.display(), weights.len());
}
