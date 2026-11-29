// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "examples/train.rs"
// ============================================================================
//! Trains a model on token shards, for a number of steps or a number of minutes, saving
//! its state so that the run can be stopped and continued.
//!
//! ```text
//! cargo run --release -p midman-training --example train -- \
//!     --shards DIR --out DIR --preset tiny --steps 20000 --batch 8 --seq 256 \
//!     [--eval-shards DIR] [--minutes M] [--resume [--anneal-steps N]] [--seed N] [--max-lr X] [--min-lr X] \
//!     [--warmup N] [--weight-decay X] [--clip X] [--save-every N] [--eval-every N] \
//!     [--eval-batches N] [--log-every N] [--threads N] [--fast-math] [--eval-set NAME=DIR]...
//! ```
//!
//! `--shards` holds the `*.mmtokens` files of the training data (see `build_shards` in
//! `midman-data`); `--eval-shards` the same for held-out data. The model is the preset's,
//! with the vocabulary of the shards. In `--out` the run keeps
//!
//! - `state.safetensors`: the state of the run (weights, optimizer, place in the data),
//!   replaced every `--save-every` steps and at the end;
//! - `weights.safetensors`: the weights alone, written at the end;
//! - `train.tsv`: one line per `--log-every` steps (step, mean loss since the last line,
//!   last gradient norm, learning rate, tokens seen, seconds);
//! - `eval.tsv`: one line per evaluation (step, held-out loss, tokens);
//! - `eval-NAME.tsv`: the same for each `--eval-set NAME=DIR`, a further set of held-out shards
//!   (for example one kind of file) evaluated at the same steps.
//!
//! `--fast-math` uses fused multiply-add kernels for the matrix products where the CPU has them
//! (see `docs/midman-tensor.md`): faster, with results that are not the same bits as without it.
//! Continue a run with the same setting it started with, or the continuation is a different run.
//!
//! `--threads N` lets the matrix products, the softmax and the loss use N threads (0 means all
//! the machine offers; the default is 1). The numbers that come out are the same for every N, so
//! a run can be continued with another N; only the speed changes.
//!
//! `--minutes` stops the run when that much time has passed, after saving; the schedule is
//! still the one for `--steps`, so a run that stopped early continues with `--resume` and
//! the same settings. `--resume` fails if there is no state to continue.
//!
//! `--anneal-steps N` (only with `--resume`) finishes a run that stopped before its schedule
//! reached the end: from the step the saved state is at, the learning rate falls along a
//! straight line from what the schedule gives there to `--min-lr` over N steps, and the run
//! ends N steps on. Give the settings the run started with, and the same N each time the
//! decay itself is continued (the state remembers where it began).

use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_training::{TrainConfig, Trainer};

const USAGE: &str = "usage: train --shards DIR --out DIR --preset NAME --steps N --batch N --seq N [--eval-shards DIR] [--minutes M] [--resume [--anneal-steps N]] [--seed N] [--max-lr X] [--min-lr X] [--warmup N] [--weight-decay X] [--clip X] [--save-every N] [--eval-every N] [--eval-batches N] [--log-every N] [--threads N] [--fast-math] [--eval-set NAME=DIR]...";

struct Args {
    shards: PathBuf,
    eval_shards: Option<PathBuf>,
    out: PathBuf,
    preset: Preset,
    steps: u64,
    batch: usize,
    seq: usize,
    minutes: Option<f64>,
    resume: bool,
    anneal_steps: Option<u64>,
    seed: u64,
    max_lr: Option<f32>,
    min_lr: Option<f32>,
    warmup: Option<u64>,
    weight_decay: Option<f32>,
    clip: Option<f32>,
    save_every: u64,
    eval_every: u64,
    eval_batches: usize,
    log_every: u64,
    threads: usize,
    fast_math: bool,
    eval_sets: Vec<(String, PathBuf)>,
}

fn parse_args() -> Result<Args, String> {
    let mut args = std::env::args().skip(1);
    let mut shards = None;
    let mut eval_shards = None;
    let mut out = None;
    let mut preset = None;
    let (mut steps, mut batch, mut seq) = (None, None, None);
    let mut found = Args {
        shards: PathBuf::new(),
        eval_shards: None,
        out: PathBuf::new(),
        preset: Preset::Smoke,
        steps: 0,
        batch: 0,
        seq: 0,
        minutes: None,
        resume: false,
        anneal_steps: None,
        seed: 0,
        max_lr: None,
        min_lr: None,
        warmup: None,
        weight_decay: None,
        clip: None,
        save_every: 500,
        eval_every: 500,
        eval_batches: 16,
        log_every: 10,
        threads: 1,
        fast_math: false,
        eval_sets: Vec::new(),
    };
    while let Some(arg) = args.next() {
        if arg == "--resume" {
            found.resume = true;
            continue;
        }
        if arg == "--fast-math" {
            found.fast_math = true;
            continue;
        }
        let value = args.next().ok_or_else(|| format!("{arg} needs a value\n{USAGE}"))?;
        let bad = |what: &str| format!("`{value}` is not {what} for {arg}");
        match arg.as_str() {
            "--shards" => shards = Some(PathBuf::from(&value)),
            "--eval-shards" => eval_shards = Some(PathBuf::from(&value)),
            "--out" => out = Some(PathBuf::from(&value)),
            "--preset" => preset = Some(value.parse::<Preset>().map_err(|e| e.to_string())?),
            "--steps" => steps = Some(value.parse().map_err(|_| bad("a number"))?),
            "--batch" => batch = Some(value.parse().map_err(|_| bad("a number"))?),
            "--seq" => seq = Some(value.parse().map_err(|_| bad("a number"))?),
            "--minutes" => found.minutes = Some(value.parse().map_err(|_| bad("a number"))?),
            "--anneal-steps" => {
                let steps: u64 = value.parse().map_err(|_| bad("a number"))?;
                if steps == 0 {
                    return Err(
                        "--anneal-steps must be above zero (leave it out for no decay)".to_string()
                    );
                }
                found.anneal_steps = Some(steps);
            }
            "--seed" => found.seed = value.parse().map_err(|_| bad("a number"))?,
            "--max-lr" => found.max_lr = Some(value.parse().map_err(|_| bad("a number"))?),
            "--min-lr" => found.min_lr = Some(value.parse().map_err(|_| bad("a number"))?),
            "--warmup" => found.warmup = Some(value.parse().map_err(|_| bad("a number"))?),
            "--weight-decay" => {
                found.weight_decay = Some(value.parse().map_err(|_| bad("a number"))?);
            }
            "--clip" => found.clip = Some(value.parse().map_err(|_| bad("a number"))?),
            "--save-every" => found.save_every = value.parse().map_err(|_| bad("a number"))?,
            "--eval-every" => found.eval_every = value.parse().map_err(|_| bad("a number"))?,
            "--eval-batches" => found.eval_batches = value.parse().map_err(|_| bad("a number"))?,
            "--log-every" => found.log_every = value.parse().map_err(|_| bad("a number"))?,
            "--threads" => found.threads = value.parse().map_err(|_| bad("a number"))?,
            "--eval-set" => {
                let (name, dir) = value.split_once('=').ok_or_else(|| bad("NAME=DIR"))?;
                let valid = !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
                if !valid {
                    return Err(format!(
                        "`{name}` is not a name for {arg}: use lower-case letters, digits and `-`"
                    ));
                }
                if found.eval_sets.iter().any(|(n, _)| n == name) {
                    return Err(format!("{arg} `{name}` is given twice"));
                }
                found.eval_sets.push((name.to_string(), PathBuf::from(dir)));
            }
            other => return Err(format!("unknown argument `{other}`\n{USAGE}")),
        }
    }
    let need = |name: &str| format!("{name} is required\n{USAGE}");
    found.shards = shards.ok_or_else(|| need("--shards"))?;
    found.eval_shards = eval_shards;
    found.out = out.ok_or_else(|| need("--out"))?;
    found.preset = preset.ok_or_else(|| need("--preset"))?;
    found.steps = steps.ok_or_else(|| need("--steps"))?;
    found.batch = batch.ok_or_else(|| need("--batch"))?;
    found.seq = seq.ok_or_else(|| need("--seq"))?;
    if found.anneal_steps.is_some() && !found.resume {
        return Err(
            "--anneal-steps needs --resume: it finishes a run that has been started".to_string()
        );
    }
    if found.save_every == 0 || found.log_every == 0 || found.eval_every == 0 {
        return Err("--save-every, --eval-every and --log-every must be above zero".to_string());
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

fn append(path: &Path, line: &str) -> Result<(), String> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    writeln!(file, "{line}").map_err(|e| format!("{}: {e}", path.display()))
}

/// A set of held-out sequences and the log its losses go to.
struct EvalSet {
    /// `None` for the set of `--eval-shards`, whose log is `eval.tsv`.
    name: Option<String>,
    log: PathBuf,
    data: Sequences,
}

/// Evaluates every set at `step`, prints a line for each and adds a line to its log.
fn evaluate_sets(
    trainer: &Trainer,
    sets: &[EvalSet],
    batches: usize,
    step: u64,
    last: bool,
) -> Result<(), String> {
    for set in sets {
        let label = set.name.as_deref().unwrap_or("all");
        let result = trainer
            .evaluate(&set.data, batches)
            .map_err(|e| format!("held-out set {label}: {e}"))?;
        let which = set.name.as_ref().map_or(String::new(), |n| format!(" [{n}]"));
        if last {
            eprintln!(
                "train: final held-out loss{which} {:.4} over {} tokens",
                result.loss, result.tokens
            );
        } else {
            eprintln!(
                "step {step}: held-out loss{which} {:.4} over {} tokens",
                result.loss, result.tokens
            );
        }
        append(&set.log, &format!("{step}\t{:.6}\t{}", result.loss, result.tokens))?;
    }
    Ok(())
}

fn run(args: &Args) -> Result<(), String> {
    fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;
    let available = midman_tensor::available_threads();
    let threads = if args.threads == 0 { available } else { args.threads };
    midman_tensor::set_threads(threads);
    eprintln!("train: threads {} (the machine offers {available})", midman_tensor::threads());
    midman_tensor::kernels::set_fast_math(args.fast_math);
    eprintln!(
        "train: fast math {} (fused kernels in use: {})",
        if args.fast_math { "on" } else { "off" },
        if midman_tensor::kernels::fast_math_active() { "yes" } else { "no" }
    );
    let train = load_sequences(&args.shards, args.seq)?;
    let vocab = train.vocab_size().ok_or("the training data has no tokens")? as usize;
    let mut sets = Vec::new();
    if let Some(dir) = &args.eval_shards {
        let data = load_sequences(dir, args.seq)?;
        sets.push(EvalSet { name: None, log: args.out.join("eval.tsv"), data });
    }
    for (name, dir) in &args.eval_sets {
        let data = load_sequences(dir, args.seq)?;
        if data.is_empty() {
            eprintln!(
                "train: held-out set {name} has no whole window of {} tokens: left out",
                args.seq
            );
            continue;
        }
        sets.push(EvalSet {
            name: Some(name.clone()),
            log: args.out.join(format!("eval-{name}.tsv")),
            data,
        });
    }
    eprintln!(
        "train: {} sequences of {} tokens, vocabulary {vocab}{}",
        train.len(),
        args.seq,
        sets.first()
            .filter(|set| set.name.is_none())
            .map_or(String::new(), |set| format!(", {} held-out sequences", set.data.len()))
    );

    let mut config = TrainConfig::new(args.batch, args.seq, args.steps);
    config.seed = args.seed;
    if let Some(v) = args.max_lr {
        config.max_lr = v;
        config.min_lr = config.min_lr.min(v);
    }
    if let Some(v) = args.min_lr {
        config.min_lr = v;
    }
    if let Some(v) = args.warmup {
        config.warmup_steps = v;
    }
    if let Some(v) = args.weight_decay {
        config.weight_decay = v;
    }
    if let Some(v) = args.clip {
        config.clip_norm = v;
    }

    let model_config = args.preset.config(vocab);
    let mut rng = Rng::seed_from_u64(args.seed);
    let model = MidManModel::new(&model_config, &mut rng).map_err(|e| e.to_string())?;
    eprintln!("train: preset {}, {} parameters", args.preset.name(), model.num_parameters());
    let mut trainer = Trainer::new(model, config, train).map_err(|e| e.to_string())?;

    let state_path = args.out.join("state.safetensors");
    let weights_path = args.out.join("weights.safetensors");
    let train_log = args.out.join("train.tsv");
    if args.resume {
        trainer.resume(&state_path).map_err(|e| format!("cannot resume: {e}"))?;
        eprintln!("train: resumed at step {}", trainer.step_count());
        if let Some(steps) = args.anneal_steps {
            trainer.anneal(steps).map_err(|e| format!("cannot anneal: {e}"))?;
        }
        if let Some(anneal) = trainer.annealing() {
            eprintln!(
                "train: finishing with a decay from step {} over {} steps, learning rate {:.3e} to {:.3e}",
                anneal.start(),
                anneal.steps(),
                anneal.from_lr(),
                anneal.to_lr()
            );
        }
    } else if !train_log.exists() {
        append(&train_log, "step\tloss\tgrad_norm\tlr\ttokens\tseconds")?;
    }
    for set in &sets {
        if !set.log.exists() {
            append(&set.log, "step\teval_loss\ttokens")?;
        }
    }

    let budget = args.minutes.map(|m| Duration::from_secs_f64(m * 60.0));
    let started = Instant::now();
    let steps_at_start = trainer.step_count();
    let mut window_loss = 0.0f64;
    let mut window_steps = 0u64;
    let mut stopped_early = false;
    let mut last_eval_step = None;

    while !trainer.done() {
        let report =
            trainer.step().map_err(|e| format!("step {}: {e}", trainer.step_count() + 1))?;
        window_loss += f64::from(report.loss);
        window_steps += 1;
        let step = report.step;
        let seconds = started.elapsed().as_secs_f64();
        if step % args.log_every == 0 {
            let mean = window_loss / window_steps as f64;
            let rate =
                (step - steps_at_start) as f64 * (args.batch * args.seq) as f64 / seconds.max(1e-9);
            eprintln!(
                "step {step}/{} loss {mean:.4} grad {:.3} lr {:.2e} {rate:.0} tok/s {seconds:.0}s",
                trainer.end_step(),
                report.grad_norm,
                report.lr
            );
            append(
                &train_log,
                &format!(
                    "{step}\t{mean:.6}\t{:.6}\t{:.6e}\t{}\t{seconds:.1}",
                    report.grad_norm,
                    report.lr,
                    trainer.tokens_seen()
                ),
            )?;
            window_loss = 0.0;
            window_steps = 0;
        }
        if !sets.is_empty() && step % args.eval_every == 0 {
            evaluate_sets(&trainer, &sets, args.eval_batches, step, false)?;
            last_eval_step = Some(step);
        }
        if step % args.save_every == 0 {
            trainer.save_state(&state_path).map_err(|e| e.to_string())?;
        }
        if budget.is_some_and(|b| started.elapsed() >= b) && !trainer.done() {
            stopped_early = true;
            break;
        }
    }

    trainer.save_state(&state_path).map_err(|e| e.to_string())?;
    trainer.export_weights(weights_path).map_err(|e| e.to_string())?;
    if !sets.is_empty() && last_eval_step != Some(trainer.step_count()) {
        evaluate_sets(&trainer, &sets, args.eval_batches, trainer.step_count(), true)?;
    }
    eprintln!(
        "train: {} at step {} of {}, {} tokens, {:.0}s; state in {}",
        if stopped_early { "stopped on the time budget" } else { "finished" },
        trainer.step_count(),
        trainer.end_step(),
        trainer.tokens_seen(),
        started.elapsed().as_secs_f64(),
        args.out.display()
    );
    // A last line a script can read.
    let mut summary =
        File::create(args.out.join("summary.txt")).map_err(|e| format!("summary.txt: {e}"))?;
    writeln!(
        summary,
        "steps {}\ntotal_steps {}\ntokens {}\nfinished {}",
        trainer.step_count(),
        trainer.end_step(),
        trainer.tokens_seen(),
        !stopped_early
    )
    .map_err(|e| format!("summary.txt: {e}"))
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
            eprintln!("train: {message}");
            ExitCode::FAILURE
        }
    }
}
