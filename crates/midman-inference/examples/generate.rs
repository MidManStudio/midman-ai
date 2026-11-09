// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "examples/generate.rs"
// ============================================================================
//! Writes text with a trained model: reads a prompt, continues it, prints what the model
//! wrote.
//!
//! ```text
//! cargo run --release -p midman-inference --example generate -- \
//!     --weights weights.safetensors --tokenizer tokenizer.txt --prompt "fn main() {" \
//!     [--preset NAME] [--prompt-file FILE] [--max-new N] [--temperature X] [--top-k N] \
//!     [--top-p X] [--repetition-penalty X] [--repetition-window N] [--seed N] [--samples N] \
//!     [--special] [--keep-special]
//! ```
//!
//! `--weights` is the `weights.safetensors` of a training run, or its `state.safetensors`
//! (a run that stopped on its time budget has no weights file yet). `--tokenizer` is the
//! `tokenizer.txt` of the same run. `--preset` names the model shape; without it the shape is
//! worked out from the file, which succeeds for any preset model. With no prompt the model
//! starts from `<|endoftext|>`, which gives text of its own choosing.
//!
//! The text goes to standard output (the prompt first, then the continuation); the numbers
//! go to standard error.

use midman_checkpoint::TensorFile;
use midman_inference::{
    Engine, FinishReason, GenerateOptions, SamplerConfig, Session, Utf8Stream, Weights,
};
use midman_model_config::Preset;
use midman_tokenizer::{SpecialMode, Tokenizer, END_OF_TEXT};
use std::io::Write;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

const USAGE: &str = "usage: generate --weights FILE --tokenizer FILE [--prompt TEXT | --prompt-file FILE] [--preset NAME] [--max-new N] [--temperature X] [--top-k N] [--top-p X] [--repetition-penalty X] [--repetition-window N] [--seed N] [--samples N] [--special] [--keep-special]";

struct Args {
    weights: PathBuf,
    tokenizer: PathBuf,
    prompt: Option<String>,
    prompt_file: Option<PathBuf>,
    preset: Option<Preset>,
    max_new: usize,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    repetition_penalty: f32,
    repetition_window: usize,
    seed: u64,
    samples: usize,
    special: bool,
    keep_special: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut found = Args {
        weights: PathBuf::new(),
        tokenizer: PathBuf::new(),
        prompt: None,
        prompt_file: None,
        preset: None,
        max_new: 200,
        temperature: 0.8,
        top_k: 40,
        top_p: 0.95,
        repetition_penalty: 1.0,
        repetition_window: 64,
        seed: 1,
        samples: 1,
        special: false,
        keep_special: false,
    };
    let (mut weights, mut tokenizer) = (None, None);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--special" => {
                found.special = true;
                continue;
            }
            "--keep-special" => {
                found.keep_special = true;
                continue;
            }
            _ => {}
        }
        let value = args.next().ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
        let bad = |what: &str| format!("`{value}` is not {what} for {arg}");
        match arg.as_str() {
            "--weights" => weights = Some(PathBuf::from(&value)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(&value)),
            "--prompt" => found.prompt = Some(value.clone()),
            "--prompt-file" => found.prompt_file = Some(PathBuf::from(&value)),
            "--preset" => found.preset = Some(value.parse::<Preset>().map_err(|e| e.to_string())?),
            "--max-new" => found.max_new = value.parse().map_err(|_| bad("a number"))?,
            "--temperature" => found.temperature = value.parse().map_err(|_| bad("a number"))?,
            "--top-k" => found.top_k = value.parse().map_err(|_| bad("a number"))?,
            "--top-p" => found.top_p = value.parse().map_err(|_| bad("a number"))?,
            "--repetition-penalty" => {
                found.repetition_penalty = value.parse().map_err(|_| bad("a number"))?;
            }
            "--repetition-window" => {
                found.repetition_window = value.parse().map_err(|_| bad("a number"))?;
            }
            "--seed" => found.seed = value.parse().map_err(|_| bad("a number"))?,
            "--samples" => found.samples = value.parse().map_err(|_| bad("a number"))?,
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    let need = |name: &str| format!("{name} is required\n{USAGE}");
    found.weights = weights.ok_or_else(|| need("--weights"))?;
    found.tokenizer = tokenizer.ok_or_else(|| need("--tokenizer"))?;
    if found.prompt.is_some() && found.prompt_file.is_some() {
        return Err(format!("give --prompt or --prompt-file, not both\n{USAGE}"));
    }
    if found.samples == 0 {
        return Err(format!("--samples must be at least 1\n{USAGE}"));
    }
    Ok(found)
}

fn run(args: &Args) -> Result<(), String> {
    let file = TensorFile::load(&args.weights).map_err(|e| e.to_string())?;
    let vocab = Weights::vocab_size_of(&file).map_err(|e| e.to_string())?;
    let preset = match args.preset {
        Some(preset) => preset,
        None => match Weights::presets_matching(&file).map_err(|e| e.to_string())?.as_slice() {
            [one] => *one,
            [] => return Err("the weights match no preset; name the shape with --preset (a custom shape cannot be run from here)".to_string()),
            many => return Err(format!("the weights match several presets {many:?}; name one with --preset")),
        },
    };
    let config = preset.config(vocab);
    let weights = Weights::from_file(&file, &config).map_err(|e| {
        let looks_like = Weights::presets_matching(&file).unwrap_or_default();
        match looks_like.as_slice() {
            [] => format!("{e}"),
            found => format!("{e}\n(the file looks like preset {found:?}; is --preset right?)"),
        }
    })?;
    let tokenizer = Tokenizer::load(&args.tokenizer).map_err(|e| e.to_string())?;
    if tokenizer.vocab_size() != vocab {
        return Err(format!(
            "the tokenizer has {} tokens but the model's vocabulary is {vocab}: they are not from the same run",
            tokenizer.vocab_size()
        ));
    }
    eprintln!(
        "generate: preset {preset}, {} parameters, vocabulary {vocab}, room for {} tokens",
        weights.num_parameters(),
        config.max_seq_len
    );
    let engine = Engine::new(weights).map_err(|e| e.to_string())?;

    let end = tokenizer.special_id(END_OF_TEXT);
    let mode = if args.special { SpecialMode::Recognize } else { SpecialMode::AsText };
    let prompt_text = match (&args.prompt, &args.prompt_file) {
        (Some(text), _) => text.clone(),
        (None, Some(path)) => {
            std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?
        }
        (None, None) => String::new(),
    };
    let mut prompt = tokenizer.encode(&prompt_text, mode);
    if prompt.is_empty() {
        prompt.push(end.ok_or("the tokenizer has no <|endoftext|> to start from; give a prompt")?);
    }
    eprintln!("generate: prompt of {} tokens", prompt.len());

    // The other special tokens are never the text wanted; <|endoftext|> ends the text.
    let banned: Vec<u32> = if args.keep_special {
        Vec::new()
    } else {
        tokenizer
            .special_tokens()
            .iter()
            .filter(|text| text.as_str() != END_OF_TEXT)
            .filter_map(|text| tokenizer.special_id(text))
            .collect()
    };
    let options =
        GenerateOptions { max_new_tokens: args.max_new, stop_tokens: end.into_iter().collect() };

    let stdout = std::io::stdout();
    for sample in 0..args.samples {
        let seed = args.seed.wrapping_add(sample as u64);
        let sampler = SamplerConfig {
            temperature: args.temperature,
            top_k: args.top_k,
            top_p: args.top_p,
            repetition_penalty: args.repetition_penalty,
            repetition_window: args.repetition_window,
            banned: banned.clone(),
            seed,
        };
        let mut session = Session::new(&engine, sampler).map_err(|e| e.to_string())?;
        let mut out = stdout.lock();
        if args.samples > 1 {
            writeln!(out, "--- sample {} (seed {seed}) ---", sample + 1)
                .map_err(|e| e.to_string())?;
        }
        write!(out, "{prompt_text}").map_err(|e| e.to_string())?;
        let mut text = Utf8Stream::new();
        let started = Instant::now();
        let mut first = None;
        let mut write_error = None;
        let done = session
            .generate(&prompt, &options, |token| {
                first.get_or_insert_with(Instant::now);
                let bytes = tokenizer.token_bytes(token).unwrap_or_default();
                let piece = text.push(bytes);
                if let Err(e) = write!(out, "{piece}").and_then(|()| out.flush()) {
                    write_error = Some(e.to_string());
                    return false;
                }
                true
            })
            .map_err(|e| e.to_string())?;
        if let Some(e) = write_error {
            return Err(e);
        }
        writeln!(out, "{}", text.finish()).map_err(|e| e.to_string())?;
        let ended = Instant::now();
        let reason = match done.finish {
            FinishReason::MaxTokens => "the limit of new tokens",
            FinishReason::StopToken(_) => "the model ended the text",
            FinishReason::ContextFull => "the model's window is full",
            FinishReason::Stopped => "stopped",
        };
        let n = done.tokens.len();
        let first_token = first.map_or(0.0, |t| t.duration_since(started).as_secs_f64());
        let after_first = first.map_or(0.0, |t| ended.duration_since(t).as_secs_f64());
        let rate = if n > 1 && after_first > 0.0 { (n - 1) as f64 / after_first } else { 0.0 };
        eprintln!(
            "generate: sample {}: {n} new tokens ({reason}); first token after {first_token:.2} s, then {rate:.0} tokens/s; cache {} KiB",
            sample + 1,
            session.cache().bytes() / 1024
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let args = match parse_args() {
        Ok(args) => args,
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("generate: {message}");
            ExitCode::FAILURE
        }
    }
}
