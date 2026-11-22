// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "examples/quant_eval.rs"
// ============================================================================
//! What quantization costs a trained model: the held-out loss of a checkpoint, as it is and
//! with its weights quantized in several ways and made f32 again.
//!
//! ```text
//! cargo run --release -p midman-training --example quant_eval -- \
//!     --weights weights.safetensors --seq 256 --batch 8 --eval-batches 32 \
//!     --eval-set rust-code=shards/held-rust-code [--eval-set NAME=DIR]... \
//!     [--bits 8,4,3,2] [--head-bits 8|f32] [--group 64] [--rounds 2] [--seed 1] \
//!     [--preset auto|NAME] [--no-ablations] [--out DIR]
//! ```
//!
//! The preset is read from the shapes of the weights unless `--preset` names it. For each
//! configuration of `midman_quant::standard_grid` the weights are quantized and decoded
//! (`midman_quant::roundtrip`), loaded into a fresh model, and the model is evaluated on every
//! `--eval-set` with the same sequences and batches that the trainer uses
//! (`midman_training::evaluate_model`), so that the first row, `f32`, is the number the training
//! run printed for the same weights. In `--out` (default `quant-eval`) it writes
//! `quant-eval.tsv` and `quant-eval.md`, and prints the table.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use midman_checkpoint::{load_parameters, TensorFile};
use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_quant::{roundtrip, standard_grid};
use midman_training::{
    detect_preset, evaluate_model, parse_bits, render_markdown, render_tsv, Row,
};

const USAGE: &str = "usage: quant_eval --weights FILE --seq N --batch N --eval-batches N --eval-set NAME=DIR [--eval-set NAME=DIR]... [--bits 8,4,3,2] [--head-bits 8|f32] [--group 64] [--rounds 2] [--seed 1] [--preset auto|NAME] [--no-ablations] [--out DIR]";

struct Args {
    weights: PathBuf,
    seq: usize,
    batch: usize,
    eval_batches: usize,
    sets: Vec<(String, PathBuf)>,
    bits: Vec<u32>,
    head_bits: Option<u32>,
    group: usize,
    rounds: usize,
    seed: u64,
    preset: Option<Preset>,
    ablations: bool,
    out: PathBuf,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let (mut weights, mut seq, mut batch, mut eval_batches) = (None, None, None, None);
    let mut found = Args {
        weights: PathBuf::new(),
        seq: 0,
        batch: 0,
        eval_batches: 0,
        sets: Vec::new(),
        bits: vec![8, 4, 3, 2],
        head_bits: Some(8),
        group: 64,
        rounds: 2,
        seed: 1,
        preset: None,
        ablations: true,
        out: PathBuf::from("quant-eval"),
    };
    while let Some(flag) = args.next() {
        if flag == "--no-ablations" {
            found.ablations = false;
            continue;
        }
        let value = args.next().ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        let number = |what: &str| {
            value
                .parse::<usize>()
                .map_err(|_| format!("{what} must be a whole number, not `{value}`"))
        };
        match flag.as_str() {
            "--weights" => weights = Some(PathBuf::from(&value)),
            "--seq" => seq = Some(number("--seq")?),
            "--batch" => batch = Some(number("--batch")?),
            "--eval-batches" => eval_batches = Some(number("--eval-batches")?),
            "--eval-set" => {
                let (name, dir) = value.split_once('=').ok_or("--eval-set must be NAME=DIR")?;
                if name.is_empty() || name.contains(['\t', ' ', '/']) {
                    return Err(format!("`{name}` is not a name for a set"));
                }
                found.sets.push((name.to_string(), PathBuf::from(dir)));
            }
            "--bits" => found.bits = parse_bits(&value).map_err(|e| e.to_string())?,
            "--head-bits" => {
                found.head_bits = if value == "f32" {
                    None
                } else {
                    Some(
                        *parse_bits(&value)
                            .map_err(|e| e.to_string())?
                            .first()
                            .ok_or("--head-bits needs a number")?,
                    )
                }
            }
            "--group" => found.group = number("--group")?,
            "--rounds" => found.rounds = number("--rounds")?,
            "--seed" => {
                found.seed = value
                    .parse()
                    .map_err(|_| format!("--seed must be a whole number, not `{value}`"))?
            }
            "--preset" => {
                found.preset = if value == "auto" {
                    None
                } else {
                    Some(value.parse::<Preset>().map_err(|e| e.to_string())?)
                }
            }
            "--out" => found.out = PathBuf::from(&value),
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        }
    }
    let need = |flag: &str| format!("{flag} is required\n{USAGE}");
    found.weights = weights.ok_or_else(|| need("--weights"))?;
    found.seq = seq.ok_or_else(|| need("--seq"))?;
    found.batch = batch.ok_or_else(|| need("--batch"))?;
    found.eval_batches = eval_batches.ok_or_else(|| need("--eval-batches"))?;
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
    let model_config = preset.config(vocab);
    eprintln!(
        "preset {preset:?}, vocabulary {vocab}, {} blocks of width {}",
        model_config.n_layers, model_config.d_model
    );
    let mut sets = Vec::new();
    for (name, dir) in &args.sets {
        let data = load_sequences(dir, args.seq)?;
        eprintln!("set {name}: {} sequences of {} tokens", data.len(), args.seq);
        sets.push((name.clone(), data));
    }
    let grid = standard_grid(
        &args.bits,
        args.head_bits,
        args.ablations,
        args.group,
        args.rounds,
        args.seed,
    );
    let mut rows = Vec::new();
    for (name, policy) in &grid {
        let started = Instant::now();
        let (decoded, report) = roundtrip(&file, policy).map_err(|e| format!("{name}: {e}"))?;
        let mut rng = Rng::seed_from_u64(0);
        let mut model = MidManModel::new(&model_config, &mut rng).map_err(|e| e.to_string())?;
        {
            let mut params = model.parameters_mut();
            load_parameters(&decoded, &mut params).map_err(|e| format!("{name}: {e}"))?;
        }
        let mut losses = Vec::new();
        for (set, data) in &sets {
            let eval = evaluate_model(&model, data, args.batch, args.eval_batches)
                .map_err(|e| format!("{name} on {set}: {e}"))?;
            losses.push(eval.loss);
        }
        eprintln!(
            "{name}: {:.2} bits a weight, loss {:?}, {:.1}s",
            report.bits_per_weight(),
            losses,
            started.elapsed().as_secs_f64()
        );
        rows.push(Row {
            config: name.clone(),
            bits_per_weight: report.bits_per_weight(),
            weight_error: report.error(),
            losses,
        });
    }
    let names: Vec<String> = sets.iter().map(|(n, _)| n.clone()).collect();
    fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let tsv = render_tsv(&names, &rows);
    let md = render_markdown(&names, &rows);
    fs::write(args.out.join("quant-eval.tsv"), tsv).map_err(|e| e.to_string())?;
    fs::write(args.out.join("quant-eval.md"), &md).map_err(|e| e.to_string())?;
    print!("{md}");
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
