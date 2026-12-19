// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "train.rs"
// ============================================================================
//! The `train` command: a training run on a device, over the same shards, schedule, state file
//! and held-out batches as the CPU trainer (`midman-training`'s `train` example).
//!
//! The run is the CPU run's bookkeeping around the device's step: the same model initialisation
//! from the seed, the same [`Batcher`] order, the same warmup-and-cosine schedule and optional
//! final decay, the same held-out batches (`midman_training::eval_plan` and `eval_batch`), and a
//! state file in the CPU trainer's format, so a run can be started on a card and finished on the
//! CPU, or the other way round. `weights.safetensors` is the CPU's checkpoint format, so
//! `cli.yml`, `quant-eval` and the chat page read it unchanged.
//!
//! The device's numbers are not the CPU's bit for bit (the kernels add in another order), so a
//! run that is stopped and resumed matches one that was not to rounding, not exactly.

use crate::commands::GpuError;
use crate::device::Device;
use crate::parallel::{divides, Replicas, MAX_DEVICES};
use crate::step::{Hyper, SavedMoments, SavedRun, Weights};
use midman_checkpoint::{TensorFile, CHECKPOINT_VERSION, FORMAT_KEY, FORMAT_NAME, VERSION_KEY};
use midman_data::{Batcher, Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::{ModelConfig, Preset};
use midman_nn::Module;
use midman_optim::{LinearAnneal, WarmupCosine};
use midman_tools::json::Value;
use midman_training::{eval_batch, eval_plan, Progress, TrainConfig, STATE_FORMAT, STATE_VERSION};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// The state file's keys and prefixes, as `midman-training` writes them. They are private there;
/// `tests/train_host.rs` moves a run between the two trainers, which fails if either side changes.
const STATE_VERSION_KEY: &str = "state_version";
const STEP_KEY: &str = "step";
const EPOCH_KEY: &str = "epoch";
const POSITION_KEY: &str = "position";
const SEQUENCES_KEY: &str = "data.sequences";
const VOCAB_KEY: &str = "data.vocab_size";
const ANNEAL_START_KEY: &str = "anneal.start";
const ANNEAL_STEPS_KEY: &str = "anneal.steps";
const ANNEAL_FROM_KEY: &str = "anneal.from_lr";
const PARAM_PREFIX: &str = "param/";
const M_PREFIX: &str = "adamw.m/";
const V_PREFIX: &str = "adamw.v/";

/// How many names an error message lists before it says "and N more".
const NAMES_SHOWN: usize = 5;

/// The usage line of the command.
pub const USAGE: &str = "usage: midman-gpu train --shards DIR --out DIR --preset NAME --steps N --batch N --seq N [--eval-shards DIR] [--eval-set NAME=DIR]... [--minutes M] [--resume [--anneal-steps N]] [--devices N] [--seed N] [--max-lr X] [--min-lr X] [--warmup N] [--weight-decay X] [--clip X] [--save-every N] [--eval-every N] [--eval-batches N] [--log-every N] [--json]";

/// What a training run was asked to do. The flags of the CPU trainer's `train` example, less its
/// two CPU settings (`--threads`, `--fast-math`), plus `--json`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainArgs {
    /// The directory of `*.mmtokens` files to train on.
    pub shards: PathBuf,
    /// The directory of held-out shards (log `eval.tsv`).
    pub eval_shards: Option<PathBuf>,
    /// Where the run keeps its state, weights and logs.
    pub out: PathBuf,
    /// The model's size; its vocabulary is the shards'.
    pub preset: Preset,
    /// The steps of the schedule.
    pub steps: u64,
    /// Sequences in a batch.
    pub batch: usize,
    /// Tokens in a sequence.
    pub seq: usize,
    /// Stop (after saving) when this many minutes have passed.
    pub minutes: Option<f64>,
    /// Continue the run saved in `out`.
    pub resume: bool,
    /// With `resume`: finish the run with a decay over this many steps.
    pub anneal_steps: Option<u64>,
    /// The devices the run is spread over: each has a copy of the model and takes `batch /
    /// devices` of every batch, and their gradients are averaged on the host.
    pub devices: usize,
    /// Seed of the weights and of the order of the data.
    pub seed: u64,
    /// Learning rate at the end of warmup.
    pub max_lr: Option<f32>,
    /// Learning rate at the end of the decay.
    pub min_lr: Option<f32>,
    /// Steps of warmup.
    pub warmup: Option<u64>,
    /// AdamW's weight decay.
    pub weight_decay: Option<f32>,
    /// The largest norm of the gradient.
    pub clip: Option<f32>,
    /// Save the state every this many steps.
    pub save_every: u64,
    /// Evaluate the held-out sets every this many steps.
    pub eval_every: u64,
    /// Batches of a held-out set an evaluation takes.
    pub eval_batches: usize,
    /// Log a line every this many steps.
    pub log_every: u64,
    /// Further held-out sets, `NAME=DIR` (log `eval-NAME.tsv`).
    pub eval_sets: Vec<(String, PathBuf)>,
    /// Report the result as one JSON document.
    pub json: bool,
}

impl TrainArgs {
    /// The required settings, with the CPU trainer's defaults for the rest.
    pub fn new(
        shards: impl Into<PathBuf>,
        out: impl Into<PathBuf>,
        preset: Preset,
        steps: u64,
        batch: usize,
        seq: usize,
    ) -> TrainArgs {
        TrainArgs {
            shards: shards.into(),
            eval_shards: None,
            out: out.into(),
            preset,
            steps,
            batch,
            seq,
            minutes: None,
            resume: false,
            anneal_steps: None,
            devices: 1,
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
            eval_sets: Vec::new(),
            json: false,
        }
    }

    /// The training settings these flags give: the defaults of [`TrainConfig::new`], changed by
    /// the flags that were given.
    pub fn config(&self) -> TrainConfig {
        let mut config = TrainConfig::new(self.batch, self.seq, self.steps);
        config.seed = self.seed;
        if let Some(v) = self.max_lr {
            config.max_lr = v;
            config.min_lr = config.min_lr.min(v);
        }
        if let Some(v) = self.min_lr {
            config.min_lr = v;
        }
        if let Some(v) = self.warmup {
            config.warmup_steps = v;
        }
        if let Some(v) = self.weight_decay {
            config.weight_decay = v;
        }
        if let Some(v) = self.clip {
            config.clip_norm = v;
        }
        config
    }
}

fn usage(message: impl Into<String>) -> GpuError {
    GpuError::usage(format!("{}\n{USAGE}", message.into()))
}

/// Reads the flags of `midman-gpu train` (without the word `train`).
///
/// # Errors
///
/// Returns a usage error naming what is missing, unknown or not a number.
pub fn parse_args(args: &[String]) -> Result<TrainArgs, GpuError> {
    let mut found = TrainArgs::new("", "", Preset::Smoke, 0, 0, 0);
    let (mut shards, mut out, mut preset) = (None, None, None);
    let (mut steps, mut batch, mut seq) = (None, None, None);
    let mut rest = args.iter();
    while let Some(arg) = rest.next() {
        match arg.as_str() {
            "--resume" => {
                found.resume = true;
                continue;
            }
            "--json" => {
                found.json = true;
                continue;
            }
            _ => {}
        }
        let value = rest.next().ok_or_else(|| usage(format!("{arg} needs a value")))?;
        let bad = |what: &str| usage(format!("`{value}` is not {what} for {arg}"));
        match arg.as_str() {
            "--shards" => shards = Some(PathBuf::from(value)),
            "--eval-shards" => found.eval_shards = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--preset" => {
                preset =
                    Some(value.parse::<Preset>().map_err(|e| usage(format!("--preset: {e}")))?);
            }
            "--steps" => steps = Some(value.parse().map_err(|_| bad("a number"))?),
            "--batch" => batch = Some(value.parse().map_err(|_| bad("a number"))?),
            "--seq" => seq = Some(value.parse().map_err(|_| bad("a number"))?),
            "--minutes" => found.minutes = Some(value.parse().map_err(|_| bad("a number"))?),
            "--anneal-steps" => {
                let n: u64 = value.parse().map_err(|_| bad("a number"))?;
                if n == 0 {
                    return Err(usage(
                        "--anneal-steps must be above zero (leave it out for no decay)",
                    ));
                }
                found.anneal_steps = Some(n);
            }
            "--devices" => {
                let n: usize = value.parse().map_err(|_| bad("a number"))?;
                if n == 0 || n > MAX_DEVICES {
                    return Err(usage(format!("--devices must be from 1 to {MAX_DEVICES}")));
                }
                found.devices = n;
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
            "--eval-set" => {
                let (name, dir) = value.split_once('=').ok_or_else(|| bad("NAME=DIR"))?;
                let valid = !name.is_empty()
                    && name
                        .bytes()
                        .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
                if !valid {
                    return Err(usage(format!(
                        "`{name}` is not a name for {arg}: use lower-case letters, digits and `-`"
                    )));
                }
                if found.eval_sets.iter().any(|(n, _)| n == name) {
                    return Err(usage(format!("{arg} `{name}` is given twice")));
                }
                found.eval_sets.push((name.to_string(), PathBuf::from(dir)));
            }
            other => return Err(usage(format!("unknown argument `{other}`"))),
        }
    }
    let need = |name: &str| usage(format!("{name} is required"));
    found.shards = shards.ok_or_else(|| need("--shards"))?;
    found.out = out.ok_or_else(|| need("--out"))?;
    found.preset = preset.ok_or_else(|| need("--preset"))?;
    found.steps = steps.ok_or_else(|| need("--steps"))?;
    found.batch = batch.ok_or_else(|| need("--batch"))?;
    found.seq = seq.ok_or_else(|| need("--seq"))?;
    if found.anneal_steps.is_some() && !found.resume {
        return Err(usage(
            "--anneal-steps needs --resume: it finishes a run that has been started",
        ));
    }
    if !divides(found.batch, found.devices) {
        return Err(usage(format!(
            "--batch {} does not divide among --devices {}: each device takes a whole number of sequences",
            found.batch, found.devices
        )));
    }
    if found.save_every == 0 || found.log_every == 0 || found.eval_every == 0 {
        return Err(usage("--save-every, --eval-every and --log-every must be above zero"));
    }
    Ok(found)
}

fn failed(message: impl ToString) -> GpuError {
    GpuError::failed(message.to_string())
}

/// Every `*.mmtokens` file of a directory, in name order, as windows of `seq` tokens.
fn load_sequences(dir: &Path, seq: usize) -> Result<Sequences, GpuError> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| failed(format!("{}: {e}", dir.display())))?
        .filter_map(|entry| entry.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|ext| ext == "mmtokens"))
        .collect();
    paths.sort();
    if paths.is_empty() {
        return Err(failed(format!("{}: no .mmtokens files", dir.display())));
    }
    let mut shards = Vec::new();
    for path in &paths {
        shards
            .push(TokenShard::load(path).map_err(|e| failed(format!("{}: {e}", path.display())))?);
    }
    Sequences::new(shards, seq).map_err(|e| failed(format!("{}: {e}", dir.display())))
}

fn append(path: &Path, line: &str) -> Result<(), GpuError> {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| failed(format!("{}: {e}", path.display())))?;
    writeln!(file, "{line}").map_err(|e| failed(format!("{}: {e}", path.display())))
}

/// A set of held-out sequences and the log its losses go to.
struct EvalSet {
    /// `None` for the set of `--eval-shards`, whose log is `eval.tsv`.
    name: Option<String>,
    log: PathBuf,
    data: Sequences,
}

/// A number from a saved run's metadata.
fn number(file: &TensorFile, key: &str) -> Result<u64, GpuError> {
    let text = file
        .metadata()
        .get(key)
        .ok_or_else(|| failed(format!("the saved run has no `{key}` entry")))?;
    text.parse().map_err(|_| failed(format!("the saved run's `{key}` is `{text}`, not a number")))
}

/// Checks the header of a state file and reads where the run was.
fn progress_of(file: &TensorFile) -> Result<Progress, GpuError> {
    match file.metadata().get(FORMAT_KEY) {
        Some(name) if name == STATE_FORMAT => {}
        Some(other) => {
            return Err(failed(format!("`format` is `{other}`, not `{STATE_FORMAT}`")));
        }
        None => {
            return Err(failed(format!(
                "the file has no `format` entry, so it is not a {STATE_FORMAT} file"
            )));
        }
    }
    let version = number(file, STATE_VERSION_KEY)?;
    if version != u64::from(STATE_VERSION) {
        return Err(failed(format!(
            "the saved run is state version {version}, this build reads {STATE_VERSION}"
        )));
    }
    let position = number(file, POSITION_KEY)?;
    Ok(Progress {
        step: number(file, STEP_KEY)?,
        epoch: number(file, EPOCH_KEY)?,
        position: usize::try_from(position)
            .map_err(|_| failed(format!("`{POSITION_KEY}` is too large: {position}")))?,
    })
}

/// The decay saved in a state file, if there is one: all three entries or none.
fn anneal_of(file: &TensorFile, min_lr: f32, step: u64) -> Result<Option<LinearAnneal>, GpuError> {
    let keys = [ANNEAL_START_KEY, ANNEAL_STEPS_KEY, ANNEAL_FROM_KEY];
    if keys.iter().all(|key| !file.metadata().contains_key(*key)) {
        return Ok(None);
    }
    let start = number(file, ANNEAL_START_KEY)?;
    let steps = number(file, ANNEAL_STEPS_KEY)?;
    let text = file.metadata().get(ANNEAL_FROM_KEY).ok_or_else(|| {
        failed(format!("the saved run has a decay but no `{ANNEAL_FROM_KEY}` entry"))
    })?;
    let from_lr: f32 = text.parse().map_err(|_| {
        failed(format!("the saved run's `{ANNEAL_FROM_KEY}` is `{text}`, not a number"))
    })?;
    if step < start {
        return Err(failed(format!(
            "the saved run is at step {step}, before its decay begins at step {start}"
        )));
    }
    LinearAnneal::new(start, steps, from_lr, min_lr).map(Some).map_err(failed)
}

/// A list of names for an error message.
fn list_names(names: &[String]) -> String {
    let shown: Vec<&str> = names.iter().take(NAMES_SHOWN).map(String::as_str).collect();
    let mut text = shown.join(", ");
    if names.len() > NAMES_SHOWN {
        text.push_str(&format!(" and {} more", names.len() - NAMES_SHOWN));
    }
    text
}

/// What one step did.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Outcome {
    step: u64,
    loss: f32,
    grad_norm: f32,
    lr: f32,
}

/// A model on a device with the CPU run's bookkeeping around it.
struct Run<D: Device> {
    trainer: Replicas<D>,
    schedule: WarmupCosine,
    anneal: Option<LinearAnneal>,
    batcher: Batcher,
    config: TrainConfig,
    sequences: usize,
    vocab: u32,
    /// The parameters' names and shapes, in the model's order.
    shapes: Vec<(String, Vec<usize>)>,
}

impl<D: Device + Send> Run<D>
where
    D::Buffer: Send,
{
    /// Starts a run at step 0: the weights the seed gives, as on the CPU.
    fn new(
        devices: Vec<D>,
        model_config: &ModelConfig,
        config: TrainConfig,
        data: Sequences,
    ) -> Result<Run<D>, GpuError> {
        config.validate().map_err(failed)?;
        let vocab = match data.vocab_size() {
            Some(v) if v as usize == model_config.vocab_size => v,
            Some(v) => {
                return Err(failed(format!(
                    "the data has a vocabulary of {v} and the model {}",
                    model_config.vocab_size
                )));
            }
            None => return Err(failed("the data has no tokens")),
        };
        let schedule = config.schedule().map_err(failed)?;
        let sequences = data.len();
        let model =
            MidManModel::new(model_config, &mut Rng::seed_from_u64(config.seed)).map_err(failed)?;
        let params = model.parameters();
        let weights: Vec<Weights<'_>> = params
            .iter()
            .map(|p| Weights { name: p.name(), shape: p.shape(), data: p.data() })
            .collect();
        let shapes = params.iter().map(|p| (p.name().to_string(), p.shape().to_vec())).collect();
        let hyper = Hyper {
            beta1: config.beta1,
            beta2: config.beta2,
            eps: config.eps,
            weight_decay: config.weight_decay,
            clip_norm: config.clip_norm,
        };
        let trainer = Replicas::new(
            devices,
            model_config,
            hyper,
            config.batch_size,
            config.seq_len,
            &weights,
        )
        .map_err(failed)?;
        let batcher = Batcher::new(data, config.batch_size, config.seed).map_err(failed)?;
        Ok(Run { trainer, schedule, anneal: None, batcher, config, sequences, vocab, shapes })
    }

    fn step_count(&self) -> u64 {
        self.trainer.step_count()
    }

    /// The step the run ends at: the schedule's last, or the end of the decay.
    fn end_step(&self) -> u64 {
        match &self.anneal {
            Some(anneal) => anneal.end_step(),
            None => self.config.total_steps,
        }
    }

    fn done(&self) -> bool {
        self.step_count() >= self.end_step()
    }

    fn tokens_seen(&self) -> u64 {
        self.step_count() * (self.config.batch_size * self.config.seq_len) as u64
    }

    /// The learning rate of the step with zero-based index `step`.
    fn lr_at(&self, step: u64) -> f32 {
        match &self.anneal {
            Some(anneal) if step >= anneal.start() => anneal.lr(step),
            _ => self.schedule.lr(step),
        }
    }

    /// Finishes the run with a decay over `steps` steps from here.
    fn anneal(&mut self, steps: u64) -> Result<(), GpuError> {
        if let Some(existing) = self.anneal {
            if existing.steps() != steps {
                return Err(failed(format!(
                    "the run is already finishing with a decay over {} steps, not {steps}",
                    existing.steps()
                )));
            }
            return Ok(());
        }
        let step = self.step_count();
        let from_lr = self.schedule.lr(step);
        self.anneal =
            Some(LinearAnneal::new(step, steps, from_lr, self.config.min_lr).map_err(failed)?);
        Ok(())
    }

    /// One step on the next batch. A step that fails changes no weight (see `Trainer::step`), and
    /// the run ends there: what is on disk is the last save, with the place in the data it had.
    fn step_once(&mut self) -> Result<Outcome, GpuError> {
        let batch = self.batcher.next_batch();
        let lr = self.lr_at(self.step_count());
        let report = self.trainer.step(&batch.inputs, &batch.targets, lr).map_err(failed)?;
        Ok(Outcome { step: self.step_count(), loss: report.loss, grad_norm: report.grad_norm, lr })
    }

    fn progress(&self) -> Progress {
        Progress {
            step: self.step_count(),
            epoch: self.batcher.epoch(),
            position: self.batcher.position(),
        }
    }

    /// Continues a saved run: the weights, the moments and the place in the data. Nothing
    /// changes unless all of it can be loaded. It is called once, before any decay is given.
    fn resume(&mut self, path: &Path) -> Result<(), GpuError> {
        let file = TensorFile::load(path).map_err(failed)?;
        let progress = progress_of(&file)?;
        for (key, now) in
            [(SEQUENCES_KEY, self.sequences.to_string()), (VOCAB_KEY, self.vocab.to_string())]
        {
            match file.metadata().get(key) {
                Some(then) if *then == now => {}
                Some(then) => {
                    return Err(failed(format!(
                        "the saved run had `{key}` {then} and this run has {now}: it is not the same data"
                    )));
                }
                None => return Err(failed(format!("the saved run has no `{key}` entry"))),
            }
        }
        if progress.position > self.batcher.batches_per_epoch() {
            return Err(failed(format!(
                "the saved run is {} batches into a pass of {}",
                progress.position,
                self.batcher.batches_per_epoch()
            )));
        }
        let anneal = anneal_of(&file, self.config.min_lr, progress.step)?;
        self.config.check_matches(file.metadata()).map_err(failed)?;

        // Every tensor has to be one of the three kinds, for a parameter this model has.
        let known = |name: &str| self.shapes.iter().any(|(n, _)| n == name);
        let unexpected: Vec<String> = file
            .tensors()
            .iter()
            .map(|t| t.name())
            .filter(|name| {
                ![PARAM_PREFIX, M_PREFIX, V_PREFIX]
                    .iter()
                    .find_map(|prefix| name.strip_prefix(prefix))
                    .is_some_and(known)
            })
            .map(str::to_string)
            .collect();
        if !unexpected.is_empty() {
            return Err(failed(format!(
                "the saved run holds {} tensor(s) this model does not have: {}",
                unexpected.len(),
                list_names(&unexpected)
            )));
        }
        let with_moments = progress.step > 0;
        if !with_moments && file.tensors().iter().any(|t| !t.name().starts_with(PARAM_PREFIX)) {
            return Err(failed("the saved run has taken no step and yet holds optimizer moments"));
        }
        let mut weights = Vec::new();
        let mut moments = Vec::new();
        let mut missing = Vec::new();
        for (name, shape) in &self.shapes {
            let mut get = |prefix: &str| {
                let key = format!("{prefix}{name}");
                match file.get(&key) {
                    None => {
                        missing.push(key);
                        None
                    }
                    Some(t) if t.shape() != shape.as_slice() => Some(Err(failed(format!(
                        "`{key}` has shape {:?} in the saved run but the parameter has {shape:?}",
                        t.shape()
                    )))),
                    Some(t) => Some(Ok(t.data())),
                }
            };
            let w = get(PARAM_PREFIX).transpose()?;
            if let Some(data) = w {
                weights.push(Weights { name: name.as_str(), shape: shape.as_slice(), data });
            }
            if with_moments {
                let m = get(M_PREFIX).transpose()?;
                let v = get(V_PREFIX).transpose()?;
                if let (Some(m), Some(v)) = (m, v) {
                    moments.push(SavedMoments { name: name.as_str(), m, v });
                }
            }
        }
        if !missing.is_empty() {
            return Err(failed(format!(
                "the saved run is missing {} tensor(s): {}",
                missing.len(),
                list_names(&missing)
            )));
        }
        self.trainer
            .restore(&SavedRun { step: progress.step, weights: &weights, moments: &moments })
            .map_err(failed)?;
        self.anneal = anneal;
        self.batcher.seek(progress.epoch, progress.position).map_err(failed)
    }

    /// The state of the run as a file in the CPU trainer's format.
    fn state_file(&mut self) -> Result<TensorFile, GpuError> {
        let progress = self.progress();
        let params = self.trainer.parameters().map_err(failed)?;
        let mut file = TensorFile::new();
        for (key, value) in self.config.to_metadata() {
            file.set_metadata(key, value);
        }
        file.set_metadata(SEQUENCES_KEY, self.sequences.to_string());
        file.set_metadata(VOCAB_KEY, self.vocab.to_string());
        if let Some(anneal) = &self.anneal {
            file.set_metadata(ANNEAL_START_KEY, anneal.start().to_string());
            file.set_metadata(ANNEAL_STEPS_KEY, anneal.steps().to_string());
            file.set_metadata(ANNEAL_FROM_KEY, anneal.from_lr().to_string());
        }
        file.set_metadata(FORMAT_KEY, STATE_FORMAT);
        file.set_metadata(STATE_VERSION_KEY, STATE_VERSION.to_string());
        file.set_metadata(STEP_KEY, progress.step.to_string());
        file.set_metadata(EPOCH_KEY, progress.epoch.to_string());
        file.set_metadata(POSITION_KEY, progress.position.to_string());
        for (name, shape, data) in &params {
            file.push(format!("{PARAM_PREFIX}{name}"), shape, data).map_err(failed)?;
        }
        if progress.step > 0 {
            let moments = self.trainer.moments().map_err(failed)?;
            for ((name, m, v), (_, shape, _)) in moments.iter().zip(&params) {
                file.push(format!("{M_PREFIX}{name}"), shape, m).map_err(failed)?;
                file.push(format!("{V_PREFIX}{name}"), shape, v).map_err(failed)?;
            }
        }
        Ok(file)
    }

    /// The weights alone, as the checkpoint the CPU's `export_weights` writes.
    fn weights_file(&mut self) -> Result<TensorFile, GpuError> {
        let params = self.trainer.parameters().map_err(failed)?;
        let mut metadata = BTreeMap::new();
        metadata.insert("step".to_string(), self.step_count().to_string());
        metadata.insert("tokens_seen".to_string(), self.tokens_seen().to_string());
        let mut file = TensorFile::new();
        for (key, value) in metadata {
            file.set_metadata(key, value);
        }
        file.set_metadata(FORMAT_KEY, FORMAT_NAME);
        file.set_metadata(VERSION_KEY, CHECKPOINT_VERSION.to_string());
        for (name, shape, data) in &params {
            file.push(name.as_str(), shape, data).map_err(failed)?;
        }
        Ok(file)
    }

    /// The mean loss of the model on `data` over the CPU trainer's evaluation batches, and the
    /// tokens it predicted.
    fn evaluate(&mut self, data: &Sequences, max_batches: usize) -> Result<(f32, u64), GpuError> {
        let batch = self.config.batch_size;
        let plan = eval_plan(self.vocab as usize, data, batch, max_batches).map_err(failed)?;
        let mut total = 0.0f64;
        for b in 0..plan.batches {
            let (inputs, targets) = eval_batch(data, &plan, b).map_err(failed)?;
            total += f64::from(self.trainer.loss(&inputs, &targets).map_err(failed)?);
        }
        Ok(((total / plan.batches as f64) as f32, (plan.rows * plan.seq) as u64))
    }
}

/// What a finished run reports.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// The device's name.
    pub device: String,
    /// The number of devices the run was spread over.
    pub devices: usize,
    /// Numbers in the model's weights.
    pub parameters: usize,
    /// Steps taken in all, earlier runs included.
    pub steps: u64,
    /// The step the run ends at.
    pub total_steps: u64,
    /// Tokens trained on in all.
    pub tokens: u64,
    /// Whether the run reached its end (not stopped on the time budget).
    pub finished: bool,
    /// Steps taken by this process.
    pub steps_taken: u64,
    /// Seconds this process trained for.
    pub seconds: f64,
    /// The mean loss of the last logged window, if there was one.
    pub last_loss: Option<f32>,
    /// The last held-out loss of each set: its name (`all` for `--eval-shards`), loss, tokens.
    pub held_out: Vec<(String, f32, u64)>,
}

impl Summary {
    /// Tokens per second over this process's steps.
    pub fn tokens_per_second(&self, tokens_per_step: usize) -> f64 {
        self.steps_taken as f64 * tokens_per_step as f64 / self.seconds.max(1e-9)
    }

    /// The report's fields for the JSON document.
    pub fn json(&self, tokens_per_step: usize) -> Vec<(String, Value)> {
        let text = |s: &str| Value::String(s.to_string());
        let sets = self
            .held_out
            .iter()
            .map(|(name, loss, tokens)| {
                Value::Object(vec![
                    ("name".to_string(), text(name)),
                    ("loss".to_string(), Value::Float(f64::from(*loss))),
                    ("tokens".to_string(), Value::Int(*tokens as i64)),
                ])
            })
            .collect();
        let mut fields = vec![
            ("device".to_string(), text(&self.device)),
            ("devices".to_string(), Value::Int(self.devices as i64)),
            ("parameters".to_string(), Value::Int(self.parameters as i64)),
            ("steps".to_string(), Value::Int(self.steps as i64)),
            ("total_steps".to_string(), Value::Int(self.total_steps as i64)),
            ("tokens".to_string(), Value::Int(self.tokens as i64)),
            ("finished".to_string(), Value::Bool(self.finished)),
            ("steps_taken".to_string(), Value::Int(self.steps_taken as i64)),
            ("seconds".to_string(), Value::Float(self.seconds)),
            (
                "tokens_per_second".to_string(),
                Value::Float(self.tokens_per_second(tokens_per_step)),
            ),
        ];
        if let Some(loss) = self.last_loss {
            fields.push(("last_loss".to_string(), Value::Float(f64::from(loss))));
        }
        fields.push(("held_out".to_string(), Value::Array(sets)));
        fields
    }

    /// The report as text.
    pub fn text(&self, tokens_per_step: usize) -> String {
        let mut page = format!(
            "midman-gpu train: {} at step {} of {} on {}\n  {} parameters, {} tokens, {} steps in {:.0}s ({:.0} tokens/s)\n",
            if self.finished { "finished" } else { "stopped on the time budget" },
            self.steps,
            self.total_steps,
            self.device,
            self.parameters,
            self.tokens,
            self.steps_taken,
            self.seconds,
            self.tokens_per_second(tokens_per_step)
        );
        if let Some(loss) = self.last_loss {
            page.push_str(&format!("  last training loss {loss:.4}\n"));
        }
        for (name, loss, tokens) in &self.held_out {
            page.push_str(&format!("  held-out loss [{name}] {loss:.4} over {tokens} tokens\n"));
        }
        page
    }
}

/// Evaluates every set at `step`, writes a line for each to `log` and to its file, and returns
/// the losses.
fn evaluate_sets<D: Device + Send>(
    run: &mut Run<D>,
    sets: &[EvalSet],
    batches: usize,
    last: bool,
    log: &mut dyn Write,
) -> Result<Vec<(String, f32, u64)>, GpuError>
where
    D::Buffer: Send,
{
    let step = run.step_count();
    let mut found = Vec::new();
    for set in sets {
        let label = set.name.as_deref().unwrap_or("all");
        let (loss, tokens) = run
            .evaluate(&set.data, batches)
            .map_err(|e| failed(format!("held-out set {label}: {}", e.message)))?;
        let which = set.name.as_ref().map_or(String::new(), |n| format!(" [{n}]"));
        if last {
            let _ =
                writeln!(log, "train: final held-out loss{which} {loss:.4} over {tokens} tokens");
        } else {
            let _ =
                writeln!(log, "step {step}: held-out loss{which} {loss:.4} over {tokens} tokens");
        }
        append(&set.log, &format!("{step}\t{loss:.6}\t{tokens}"))?;
        found.push((label.to_string(), loss, tokens));
    }
    Ok(found)
}

/// Runs the command on `device` with the model `model_for` makes for the shards' vocabulary.
/// This is [`run_model_on`] for a run on one device.
///
/// # Errors
///
/// See [`run_model_on`].
pub fn run_model<D: Device + Send>(
    device: D,
    device_name: &str,
    args: &TrainArgs,
    model_for: &dyn Fn(usize) -> ModelConfig,
    log: &mut dyn Write,
) -> Result<Summary, GpuError>
where
    D::Buffer: Send,
{
    run_model_on(vec![device], device_name, args, model_for, log)
}

/// Runs the command on `devices` (as many as `args.devices`) with the model `model_for` makes
/// for the shards' vocabulary. Each device has a copy of the model and takes `batch / devices`
/// of every batch (see `parallel.rs`); `device_name` is what the report calls them.
///
/// Progress goes to `log`; the files the run keeps are those of the CPU trainer (see the module
/// documentation), and the same whatever the number of devices, so a run can be continued on
/// another number.
///
/// # Errors
///
/// Returns an error if the number of devices is not `args.devices`, the data cannot be read or
/// does not fit the model, the saved state cannot be resumed, a step or an evaluation fails, or
/// a file cannot be written.
pub fn run_model_on<D: Device + Send>(
    devices: Vec<D>,
    device_name: &str,
    args: &TrainArgs,
    model_for: &dyn Fn(usize) -> ModelConfig,
    log: &mut dyn Write,
) -> Result<Summary, GpuError>
where
    D::Buffer: Send,
{
    if devices.len() != args.devices {
        return Err(failed(format!(
            "the run is for {} devices and {} were given",
            args.devices,
            devices.len()
        )));
    }
    fs::create_dir_all(&args.out).map_err(|e| failed(format!("{}: {e}", args.out.display())))?;
    let train = load_sequences(&args.shards, args.seq)?;
    let vocab =
        train.vocab_size().ok_or_else(|| failed("the training data has no tokens"))? as usize;
    let mut sets = Vec::new();
    let mut add_set = |name: Option<String>, log_path: PathBuf, data: Sequences, label: &str| {
        if data.len() < args.batch {
            let _ = writeln!(
                log,
                "train: held-out set {label} has {} sequences, fewer than a batch of {}: left out",
                data.len(),
                args.batch
            );
            return;
        }
        sets.push(EvalSet { name, log: log_path, data });
    };
    if let Some(dir) = &args.eval_shards {
        let data = load_sequences(dir, args.seq)?;
        add_set(None, args.out.join("eval.tsv"), data, "all");
    }
    for (name, dir) in &args.eval_sets {
        let data = load_sequences(dir, args.seq)?;
        add_set(Some(name.clone()), args.out.join(format!("eval-{name}.tsv")), data, name);
    }
    let _ = writeln!(
        log,
        "train: {} sequences of {} tokens, vocabulary {vocab}, {} held-out sets, device {device_name}",
        train.len(),
        args.seq,
        sets.len()
    );

    let model_config = model_for(vocab);
    let mut run = Run::new(devices, &model_config, args.config(), train)?;
    let parameters: usize = run.shapes.iter().map(|(_, s)| s.iter().product::<usize>()).sum();
    let _ = writeln!(log, "train: preset {}, {parameters} parameters", args.preset.name());

    let state_path = args.out.join("state.safetensors");
    let weights_path = args.out.join("weights.safetensors");
    let train_log = args.out.join("train.tsv");
    if args.resume {
        run.resume(&state_path).map_err(|e| failed(format!("cannot resume: {}", e.message)))?;
        let _ = writeln!(log, "train: resumed at step {}", run.step_count());
        if let Some(steps) = args.anneal_steps {
            run.anneal(steps).map_err(|e| failed(format!("cannot anneal: {}", e.message)))?;
        }
        if let Some(anneal) = &run.anneal {
            let _ = writeln!(
                log,
                "train: finishing with a decay from step {} over {} steps, learning rate {:.3e} to {:.3e}",
                anneal.start(),
                anneal.steps(),
                anneal.from_lr(),
                anneal.to_lr()
            );
        }
    }
    // A run that came from the CPU trainer has no log yet: the header goes in either way.
    if !train_log.exists() {
        append(&train_log, "step\tloss\tgrad_norm\tlr\ttokens\tseconds")?;
    }
    for set in &sets {
        if !set.log.exists() {
            append(&set.log, "step\teval_loss\ttokens")?;
        }
    }

    let budget = args.minutes.map(|m| Duration::from_secs_f64(m * 60.0));
    let started = Instant::now();
    let steps_at_start = run.step_count();
    let tokens_per_step = args.batch * args.seq;
    let mut window_loss = 0.0f64;
    let mut window_steps = 0u64;
    let mut last_loss = None;
    let mut stopped_early = false;
    let mut last_eval_step = None;
    let mut held_out = Vec::new();

    while !run.done() {
        let next = run.step_count() + 1;
        let report = run.step_once().map_err(|e| failed(format!("step {next}: {}", e.message)))?;
        window_loss += f64::from(report.loss);
        window_steps += 1;
        let step = report.step;
        let seconds = started.elapsed().as_secs_f64();
        if step % args.log_every == 0 {
            let mean = window_loss / window_steps as f64;
            let rate = (step - steps_at_start) as f64 * tokens_per_step as f64 / seconds.max(1e-9);
            let _ = writeln!(
                log,
                "step {step}/{} loss {mean:.4} grad {:.3} lr {:.2e} {rate:.0} tok/s {seconds:.0}s",
                run.end_step(),
                report.grad_norm,
                report.lr
            );
            append(
                &train_log,
                &format!(
                    "{step}\t{mean:.6}\t{:.6}\t{:.6e}\t{}\t{seconds:.1}",
                    report.grad_norm,
                    report.lr,
                    run.tokens_seen()
                ),
            )?;
            last_loss = Some(mean as f32);
            window_loss = 0.0;
            window_steps = 0;
        }
        if !sets.is_empty() && step % args.eval_every == 0 {
            held_out = evaluate_sets(&mut run, &sets, args.eval_batches, false, log)?;
            last_eval_step = Some(step);
        }
        if step % args.save_every == 0 {
            run.state_file()?.save(&state_path).map_err(failed)?;
        }
        if budget.is_some_and(|b| started.elapsed() >= b) && !run.done() {
            stopped_early = true;
            break;
        }
    }

    run.state_file()?.save(&state_path).map_err(failed)?;
    run.weights_file()?.save(weights_path).map_err(failed)?;
    if !sets.is_empty() && last_eval_step != Some(run.step_count()) {
        held_out = evaluate_sets(&mut run, &sets, args.eval_batches, true, log)?;
    }
    let seconds = started.elapsed().as_secs_f64();
    let _ = writeln!(
        log,
        "train: {} at step {} of {}, {} tokens, {seconds:.0}s; state in {}",
        if stopped_early { "stopped on the time budget" } else { "finished" },
        run.step_count(),
        run.end_step(),
        run.tokens_seen(),
        args.out.display()
    );
    // A last line a script can read.
    let mut summary = File::create(args.out.join("summary.txt"))
        .map_err(|e| failed(format!("summary.txt: {e}")))?;
    writeln!(
        summary,
        "steps {}\ntotal_steps {}\ntokens {}\nfinished {}",
        run.step_count(),
        run.end_step(),
        run.tokens_seen(),
        !stopped_early
    )
    .map_err(|e| failed(format!("summary.txt: {e}")))?;
    Ok(Summary {
        device: device_name.to_string(),
        devices: args.devices,
        parameters,
        steps: run.step_count(),
        total_steps: run.end_step(),
        tokens: run.tokens_seen(),
        finished: !stopped_early,
        steps_taken: run.step_count() - steps_at_start,
        seconds,
        last_loss,
        held_out,
    })
}

/// Runs the command on `device` with the preset of `args`.
///
/// # Errors
///
/// See [`run_model_on`].
pub fn run<D: Device + Send>(
    device: D,
    device_name: &str,
    args: &TrainArgs,
    log: &mut dyn Write,
) -> Result<Summary, GpuError>
where
    D::Buffer: Send,
{
    run_model(device, device_name, args, &|vocab| args.preset.config(vocab), log)
}

/// Runs the command on `devices` with the preset of `args`.
///
/// # Errors
///
/// See [`run_model_on`].
pub fn run_on<D: Device + Send>(
    devices: Vec<D>,
    device_name: &str,
    args: &TrainArgs,
    log: &mut dyn Write,
) -> Result<Summary, GpuError>
where
    D::Buffer: Send,
{
    run_model_on(devices, device_name, args, &|vocab| args.preset.config(vocab), log)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(list: &[&str]) -> Vec<String> {
        list.iter().map(|a| (*a).to_string()).collect()
    }

    const REQUIRED: [&str; 12] = [
        "--shards", "d", "--out", "o", "--preset", "tiny", "--steps", "9", "--batch", "4", "--seq",
        "16",
    ];

    #[test]
    fn every_number_of_devices_up_to_the_most_is_allowed_when_the_batch_divides() {
        for n in 1..=MAX_DEVICES {
            let (batch, devices) = ((n * 3).to_string(), n.to_string());
            let mut flags = words(&REQUIRED);
            flags.extend(words(&["--batch", &batch, "--devices", &devices]));
            let a = parse_args(&flags).unwrap();
            assert_eq!((a.batch, a.devices), (n * 3, n));
        }
        // The last flag counts, here and in the check of the batch.
        let mut flags = words(&REQUIRED);
        flags.extend(words(&["--devices", "3", "--devices", "2"]));
        assert_eq!(parse_args(&flags).unwrap().devices, 2);
    }

    #[test]
    fn the_required_flags_give_the_cpu_trainers_defaults() {
        let a = parse_args(&words(&REQUIRED)).unwrap();
        assert_eq!(a, TrainArgs::new("d", "o", Preset::Tiny, 9, 4, 16));
        assert_eq!(
            (a.seed, a.save_every, a.eval_every, a.eval_batches, a.log_every),
            (0, 500, 500, 16, 10)
        );
        assert_eq!(a.devices, 1);
        assert!(!a.resume && !a.json && a.minutes.is_none() && a.eval_shards.is_none());
    }

    #[test]
    fn every_flag_is_read_into_its_own_field() {
        let mut list = REQUIRED.to_vec();
        list.extend([
            "--eval-shards",
            "e",
            "--minutes",
            "2.5",
            "--resume",
            "--anneal-steps",
            "7",
            "--devices",
            "2",
            "--seed",
            "3",
            "--max-lr",
            "0.5",
            "--min-lr",
            "0.25",
            "--warmup",
            "2",
            "--weight-decay",
            "0.125",
            "--clip",
            "2",
            "--save-every",
            "11",
            "--eval-every",
            "12",
            "--eval-batches",
            "13",
            "--log-every",
            "14",
            "--eval-set",
            "rust-code=r",
            "--eval-set",
            "sh2=s",
            "--json",
        ]);
        let a = parse_args(&words(&list)).unwrap();
        assert_eq!(a.eval_shards, Some(PathBuf::from("e")));
        assert_eq!((a.minutes, a.resume, a.anneal_steps, a.seed), (Some(2.5), true, Some(7), 3));
        assert_eq!(a.devices, 2);
        assert_eq!((a.max_lr, a.min_lr, a.warmup), (Some(0.5), Some(0.25), Some(2)));
        assert_eq!((a.weight_decay, a.clip), (Some(0.125), Some(2.0)));
        assert_eq!((a.save_every, a.eval_every, a.eval_batches, a.log_every), (11, 12, 13, 14));
        assert_eq!(
            a.eval_sets,
            vec![
                ("rust-code".to_string(), PathBuf::from("r")),
                ("sh2".to_string(), PathBuf::from("s"))
            ]
        );
        assert!(a.json);
        let config = a.config();
        assert_eq!(
            (config.batch_size, config.seq_len, config.total_steps, config.seed),
            (4, 16, 9, 3)
        );
        assert_eq!((config.max_lr, config.min_lr, config.warmup_steps), (0.5, 0.25, 2));
        assert_eq!((config.weight_decay, config.clip_norm), (0.125, 2.0));
    }

    #[test]
    fn a_small_max_lr_pulls_the_default_min_lr_down_with_it_but_an_explicit_min_lr_stays() {
        let base = TrainArgs::new("d", "o", Preset::Tiny, 100, 4, 16);
        let defaults = TrainConfig::new(4, 16, 100);
        assert_eq!(base.config(), defaults);
        let mut a = base.clone();
        a.max_lr = Some(defaults.min_lr / 4.0);
        assert_eq!(a.config().min_lr, defaults.min_lr / 4.0);
        a.min_lr = Some(1e-9);
        assert_eq!(a.config().min_lr, 1e-9);
        let mut a = base;
        a.max_lr = Some(defaults.min_lr * 4.0);
        assert_eq!(a.config().min_lr, defaults.min_lr);
    }

    #[test]
    fn a_mistake_in_the_flags_is_a_usage_error_that_names_it_and_shows_the_usage() {
        for (extra, message) in [
            (vec!["--seed"], "--seed needs a value"),
            (vec!["--seed", "-1"], "`-1` is not a number for --seed"),
            (vec!["--zzz", "1"], "unknown argument `--zzz`"),
            (vec!["--anneal-steps", "2"], "--anneal-steps needs --resume"),
            (vec!["--resume", "--anneal-steps", "0"], "--anneal-steps must be above zero"),
            (vec!["--eval-every", "0"], "must be above zero"),
            (vec!["--devices", "0"], "--devices must be from 1 to 8"),
            (vec!["--devices", "9"], "--devices must be from 1 to 8"),
            (vec!["--devices", "x"], "`x` is not a number for --devices"),
            (vec!["--devices", "3"], "--batch 4 does not divide among --devices 3"),
            (vec!["--eval-set", "a_b=x"], "`a_b` is not a name"),
            (vec!["--eval-set", "=x"], "`` is not a name"),
            (vec!["--eval-set", "ab9-=x", "--eval-set", "ab9-=y"], "given twice"),
        ] {
            let mut list = REQUIRED.to_vec();
            list.extend(extra.iter());
            let e = parse_args(&words(&list)).unwrap_err();
            assert_eq!(e.code, 2, "{extra:?}");
            assert!(e.message.contains(message), "{extra:?}: {}", e.message);
            assert!(e.message.ends_with(USAGE), "{extra:?}");
        }
        for missing in ["--shards", "--out", "--preset", "--steps", "--batch", "--seq"] {
            let at = REQUIRED.iter().position(|a| *a == missing).unwrap();
            let mut list = REQUIRED.to_vec();
            list.drain(at..at + 2);
            let e = parse_args(&words(&list)).unwrap_err();
            assert!(e.message.contains(&format!("{missing} is required")), "{}", e.message);
        }
        // The names the usage line gives are the flags that are read.
        for flag in [
            "--eval-shards",
            "--eval-set",
            "--minutes",
            "--resume",
            "--anneal-steps",
            "--devices",
            "--json",
        ] {
            assert!(USAGE.contains(flag), "{flag}");
        }
    }

    fn state(step: u64) -> TensorFile {
        let mut file = TensorFile::new();
        file.set_metadata(FORMAT_KEY, STATE_FORMAT);
        file.set_metadata(STATE_VERSION_KEY, STATE_VERSION.to_string());
        file.set_metadata(STEP_KEY, step.to_string());
        file.set_metadata(EPOCH_KEY, "2");
        file.set_metadata(POSITION_KEY, "5");
        file
    }

    #[test]
    fn the_header_of_a_state_file_is_read_and_each_fault_is_named() {
        let p = progress_of(&state(7)).unwrap();
        assert_eq!(p, Progress { step: 7, epoch: 2, position: 5 });
        let mut f = state(1);
        f.set_metadata(FORMAT_KEY, "midman-checkpoint");
        assert!(progress_of(&f).unwrap_err().message.contains("`format` is `midman-checkpoint`"));
        assert!(progress_of(&TensorFile::new()).unwrap_err().message.contains("no `format` entry"));
        let mut f = state(1);
        f.set_metadata(STATE_VERSION_KEY, "2");
        assert!(progress_of(&f)
            .unwrap_err()
            .message
            .contains("state version 2, this build reads 1"));
        for key in [STATE_VERSION_KEY, STEP_KEY, EPOCH_KEY, POSITION_KEY] {
            let mut f = state(1);
            f.set_metadata(key, "x");
            let m = progress_of(&f).unwrap_err().message;
            assert!(m.contains(&format!("`{key}` is `x`, not a number")), "{m}");
        }
        let mut f = TensorFile::new();
        f.set_metadata(FORMAT_KEY, STATE_FORMAT);
        let m = progress_of(&f).unwrap_err().message;
        assert!(m.contains(&format!("no `{STATE_VERSION_KEY}` entry")), "{m}");
    }

    #[test]
    fn a_decay_in_a_state_file_is_all_three_entries_or_none() {
        let mut f = state(5);
        assert_eq!(anneal_of(&f, 0.01, 5).unwrap(), None);
        f.set_metadata(ANNEAL_START_KEY, "3");
        assert!(anneal_of(&f, 0.01, 5).unwrap_err().message.contains("`anneal.steps`"));
        f.set_metadata(ANNEAL_STEPS_KEY, "10");
        assert!(anneal_of(&f, 0.01, 5).unwrap_err().message.contains("no `anneal.from_lr` entry"));
        f.set_metadata(ANNEAL_FROM_KEY, "fast");
        assert!(anneal_of(&f, 0.01, 5).unwrap_err().message.contains("`fast`, not a number"));
        f.set_metadata(ANNEAL_FROM_KEY, "0.5");
        let decay = anneal_of(&f, 0.01, 5).unwrap().unwrap();
        assert_eq!(
            (decay.start(), decay.steps(), decay.from_lr(), decay.to_lr()),
            (3, 10, 0.5, 0.01)
        );
        // A run at the step its decay began at is fine; one before it is not.
        assert!(anneal_of(&f, 0.01, 3).unwrap().is_some());
        // A run cannot be before the step its decay began at, or decay to above where it began.
        assert!(anneal_of(&f, 0.01, 2)
            .unwrap_err()
            .message
            .contains("before its decay begins at step 3"));
        assert!(anneal_of(&f, 0.9, 5).is_err());
    }

    #[test]
    fn names_are_listed_five_at_a_time() {
        let names: Vec<String> = (0..5).map(|i| format!("n{i}")).collect();
        assert_eq!(list_names(&names), "n0, n1, n2, n3, n4");
        let mut more = names;
        more.push("n5".to_string());
        more.push("n6".to_string());
        assert_eq!(list_names(&more), "n0, n1, n2, n3, n4 and 2 more");
        assert_eq!(list_names(&[]), "");
    }

    fn summary() -> Summary {
        Summary {
            device: "Card".to_string(),
            devices: 2,
            parameters: 1234,
            steps: 40,
            total_steps: 100,
            tokens: 40 * 2048,
            finished: false,
            steps_taken: 30,
            seconds: 15.0,
            last_loss: Some(2.5),
            held_out: vec![("all".to_string(), 3.25, 4096), ("rust-code".to_string(), 2.75, 2048)],
        }
    }

    #[test]
    fn the_summary_reads_as_text_with_the_speed_of_this_process_only() {
        let s = summary();
        // 30 steps of 2048 tokens in 15 seconds.
        assert_eq!(s.tokens_per_second(2048), 4096.0);
        assert_eq!(
            s.text(2048),
            "midman-gpu train: stopped on the time budget at step 40 of 100 on Card\n  1234 parameters, 81920 tokens, 30 steps in 15s (4096 tokens/s)\n  last training loss 2.5000\n  held-out loss [all] 3.2500 over 4096 tokens\n  held-out loss [rust-code] 2.7500 over 2048 tokens\n"
        );
        let mut done = summary();
        done.finished = true;
        done.last_loss = None;
        done.held_out.clear();
        assert_eq!(
            done.text(2048),
            "midman-gpu train: finished at step 40 of 100 on Card\n  1234 parameters, 81920 tokens, 30 steps in 15s (4096 tokens/s)\n"
        );
    }

    #[test]
    fn the_summary_reads_as_json_fields() {
        let fields = summary().json(2048);
        let get = |name: &str| fields.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        assert_eq!(get("device"), Some(Value::String("Card".to_string())));
        for (name, want) in [
            ("devices", 2),
            ("parameters", 1234),
            ("steps", 40),
            ("total_steps", 100),
            ("tokens", 81920),
            ("steps_taken", 30),
        ] {
            assert_eq!(get(name), Some(Value::Int(want)), "{name}");
        }
        assert_eq!(get("finished"), Some(Value::Bool(false)));
        assert_eq!(get("seconds"), Some(Value::Float(15.0)));
        assert_eq!(get("tokens_per_second"), Some(Value::Float(4096.0)));
        assert_eq!(get("last_loss"), Some(Value::Float(2.5)));
        let Some(Value::Array(sets)) = get("held_out") else { panic!("no held_out") };
        assert_eq!(sets.len(), 2);
        assert_eq!(sets[1].get("name").and_then(Value::as_str), Some("rust-code"));
        assert_eq!(sets[1].get("loss"), Some(&Value::Float(2.75)));
        assert_eq!(sets[1].get("tokens"), Some(&Value::Int(2048)));
        let mut none = summary();
        none.last_loss = None;
        assert!(none.json(2048).iter().all(|(k, _)| k != "last_loss"));
    }
}
