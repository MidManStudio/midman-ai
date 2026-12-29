// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "examples/class_eval.rs"
// ============================================================================
//! How well a trained model predicts each kind of token: the held-out loss and the top-1
//! accuracy for closing braces, closing parentheses, opening braces, whitespace, words and the
//! rest, and for each set the loss in bits per byte of text.
//!
//! ```text
//! cargo run --release -p midman-training --example class_eval -- \
//!     --weights weights.safetensors --tokenizer tokenizer.txt \
//!     --seq 256 --batch 8 --eval-batches 64 \
//!     --eval-set rust-code=shards/held-rust-code [--eval-set NAME=DIR]... \
//!     [--preset auto|NAME] [--out DIR]
//! ```
//!
//! The preset is read from the shapes of the weights unless `--preset` names it. Each
//! `--eval-set` is evaluated over the same sequences and batches as the trainer's own
//! evaluation (`midman_training::evaluate_model`), so the `all` row is the loss the training
//! run printed for the same weights. In `--out` (default `class-eval`) it writes `class-eval.tsv`
//! and `class-eval.md`, and prints the tables.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use midman_checkpoint::{load_parameters, TensorFile};
use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_tokenizer::Tokenizer;
use midman_training::{
    detect_preset, evaluate_classes, render_class_markdown, render_class_tsv, ClassReport,
    ClassTable,
};

const USAGE: &str = "usage: class_eval --weights FILE --tokenizer FILE --seq N --batch N --eval-batches N --eval-set NAME=DIR [--eval-set NAME=DIR]... [--preset auto|NAME] [--out DIR]";

struct Args {
    weights: PathBuf,
    tokenizer: PathBuf,
    seq: usize,
    batch: usize,
    eval_batches: usize,
    sets: Vec<(String, PathBuf)>,
    preset: Option<Preset>,
    out: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut weights, mut tokenizer, mut seq, mut batch, mut eval_batches) =
        (None, None, None, None, None);
    let mut sets = Vec::new();
    let mut preset = None;
    let mut out = PathBuf::from("class-eval");
    while let Some(flag) = args.next() {
        let value = args.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let number = |what: &str| {
            value
                .parse::<usize>()
                .map_err(|_| format!("{what} must be a whole number, not `{value}`"))
        };
        match flag.as_str() {
            "--weights" => weights = Some(PathBuf::from(&value)),
            "--tokenizer" => tokenizer = Some(PathBuf::from(&value)),
            "--seq" => seq = Some(number("--seq")?),
            "--batch" => batch = Some(number("--batch")?),
            "--eval-batches" => eval_batches = Some(number("--eval-batches")?),
            "--eval-set" => {
                let (name, dir) = value.split_once('=').ok_or("--eval-set must be NAME=DIR")?;
                if name.is_empty() || name.contains(['\t', ' ', '/']) {
                    return Err(format!("`{name}` is not a name for a set"));
                }
                sets.push((name.to_string(), PathBuf::from(dir)));
            }
            "--preset" => {
                preset = if value == "auto" {
                    None
                } else {
                    Some(value.parse::<Preset>().map_err(|e| e.to_string())?)
                }
            }
            "--out" => out = PathBuf::from(&value),
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        }
    }
    let need = |flag: &str| format!("{flag} is required\n{USAGE}");
    let found = Args {
        weights: weights.ok_or_else(|| need("--weights"))?,
        tokenizer: tokenizer.ok_or_else(|| need("--tokenizer"))?,
        seq: seq.ok_or_else(|| need("--seq"))?,
        batch: batch.ok_or_else(|| need("--batch"))?,
        eval_batches: eval_batches.ok_or_else(|| need("--eval-batches"))?,
        sets,
        preset,
        out,
    };
    if found.sets.is_empty() {
        return Err(need("--eval-set"));
    }
    if found.seq == 0 || found.batch == 0 || found.eval_batches == 0 {
        return Err("--seq, --batch and --eval-batches must be above zero".to_string());
    }
    Ok(found)
}

/// Every `*.mmtokens` file of a directory, in name order, as windows of `seq` tokens.
fn load_sequences(dir: &Path, seq: usize) -> Result<Sequences, String> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "mmtokens"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(format!("{}: no .mmtokens files", dir.display()));
    }
    let mut shards = Vec::new();
    for path in &paths {
        shards.push(TokenShard::load(path).map_err(|e| format!("{}: {e}", path.display()))?);
    }
    Sequences::new(shards, seq).map_err(|e| format!("{}: {e}", dir.display()))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let file =
        TensorFile::load(&args.weights).map_err(|e| format!("{}: {e}", args.weights.display()))?;
    let (preset, vocab) = match args.preset {
        Some(preset) => {
            let embed =
                file.get("embed_tokens.weight").ok_or("the file has no `embed_tokens.weight`")?;
            (preset, embed.shape()[0])
        }
        None => detect_preset(&file).map_err(|e| e.to_string())?,
    };
    let tokenizer_text = fs::read_to_string(&args.tokenizer)
        .map_err(|e| format!("{}: {e}", args.tokenizer.display()))?;
    let tokenizer = Tokenizer::from_text(&tokenizer_text)
        .map_err(|e| format!("{}: {e}", args.tokenizer.display()))?;
    if tokenizer.vocab_size() != vocab {
        return Err(format!(
            "the tokenizer has {} tokens and the model's vocabulary is {vocab}: they are not from the same run",
            tokenizer.vocab_size()
        ));
    }
    // The special tokens are the last ids. They are not text of a file, so they are given no
    // bytes: their loss counts in bits per byte and their names do not.
    let first_special = vocab - tokenizer.special_tokens().len();
    let token_bytes: Vec<Vec<u8>> = (0..vocab)
        .map(|id| match tokenizer.token_bytes(id as u32) {
            Some(bytes) if id < first_special => bytes.to_vec(),
            _ => Vec::new(),
        })
        .collect();
    let table = ClassTable::standard(&token_bytes);
    let config = preset.config(vocab);
    eprintln!(
        "preset {preset:?}, vocabulary {vocab}, {} blocks of width {}",
        config.n_layers, config.d_model
    );
    let mut model =
        MidManModel::new(&config, &mut Rng::seed_from_u64(0)).map_err(|e| e.to_string())?;
    {
        let mut params = model.parameters_mut();
        load_parameters(&file, &mut params).map_err(|e| e.to_string())?;
    }
    let mut reports: Vec<(String, ClassReport)> = Vec::new();
    let mut markdown = String::new();
    for (name, dir) in &args.sets {
        let data = load_sequences(dir, args.seq)?;
        eprintln!("set {name}: {} sequences of {} tokens", data.len(), args.seq);
        let report = evaluate_classes(&model, &data, args.batch, args.eval_batches, &table)
            .map_err(|e| format!("{name}: {e}"))?;
        markdown.push_str(&render_class_markdown(name, &report));
        markdown.push('\n');
        reports.push((name.clone(), report));
    }
    fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    fs::write(args.out.join("class-eval.tsv"), render_class_tsv(&reports))
        .map_err(|e| e.to_string())?;
    fs::write(args.out.join("class-eval.md"), &markdown).map_err(|e| e.to_string())?;
    print!("{markdown}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("class_eval: {message}");
            ExitCode::FAILURE
        }
    }
}
