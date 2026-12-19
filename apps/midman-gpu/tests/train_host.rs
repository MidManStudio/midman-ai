// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/train_host.rs"
// ============================================================================
//! The `train` command of `train.rs` run on the host device, next to the CPU trainer.
//!
//! The same shards, seed and settings are given to both. The device's loss, gradient norm and
//! learning rate must follow the CPU trainer's step by step, the held-out losses must match the
//! CPU's evaluation, and the weights at the end must agree. A run stopped on its time budget and
//! resumed must give what a run that was not stopped gives, and a run must move between the two
//! trainers in both directions through the state file: the GPU's state resumes on the CPU and the
//! CPU's on the GPU. Every refusal of a resume is checked with its message.
//!
//! The tests need a C++ compiler (see `step_host.rs`) and skip, saying so, where there is none.

#[path = "support/host.rs"]
mod host;

use host::{HostBuffer, HostDevice};
use midman_checkpoint::TensorFile;
use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_gpu::device::{Arg, Device, Kernel};
use midman_gpu::ops::Launch;
use midman_gpu::train::{run_model, run_model_on, Summary, TrainArgs};
use midman_model::MidManModel;
use midman_model_config::{ModelConfig, Preset};
use midman_training::Trainer;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const VOCAB: usize = 40;
const SEQ: usize = 8;
const BATCH: usize = 2;

fn config() -> ModelConfig {
    ModelConfig {
        vocab_size: VOCAB,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 24,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: true,
    }
}

/// A fresh directory for one test.
fn dir(test: &str) -> PathBuf {
    let path = std::env::temp_dir().join(format!("midman-gpu-train-{}-{test}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    fs::create_dir_all(&path).unwrap();
    path
}

/// A shard of `n` pseudo-random tokens in `dir`.
fn shard(dir: &Path, name: &str, n: usize, seed: u64) {
    let mut rng = Rng::seed_from_u64(seed);
    let tokens: Vec<u32> = (0..n).map(|_| rng.below(VOCAB) as u32).collect();
    TokenShard::new(VOCAB as u32, (VOCAB - 1) as u32, tokens)
        .unwrap()
        .save(dir.join(format!("{name}.mmtokens")))
        .unwrap();
}

fn sequences(dir: &Path) -> Sequences {
    let shard = TokenShard::load(dir.join("train.mmtokens")).unwrap();
    Sequences::new(vec![shard], SEQ).unwrap()
}

/// The arguments of a run: training data in `root/data`, held-out data in `root/held`, results in
/// `root/out`, a schedule of `steps` steps with learning rates large enough to move the weights.
fn args(root: &Path, steps: u64) -> TrainArgs {
    let mut a =
        TrainArgs::new(root.join("data"), root.join("out"), Preset::Smoke, steps, BATCH, SEQ);
    a.seed = 5;
    a.max_lr = Some(0.02);
    a.min_lr = Some(0.002);
    a.warmup = Some(1);
    // A clip that bites (the first norms are well above it) and a decay to be seen in the weights.
    a.clip = Some(0.05);
    a.weight_decay = Some(0.05);
    a.log_every = 1;
    a.eval_every = 2;
    a.eval_batches = 3;
    a.eval_shards = Some(root.join("held"));
    a
}

/// Makes the data of a test.
fn data(root: &Path) {
    fs::create_dir_all(root.join("data")).unwrap();
    fs::create_dir_all(root.join("held")).unwrap();
    shard(&root.join("data"), "train", 300, 1);
    shard(&root.join("held"), "held", 120, 2);
}

fn run(device: HostDevice, a: &TrainArgs) -> Result<(Summary, String), String> {
    let mut log = Vec::new();
    let out = run_model(device, "the host", a, &|_| config(), &mut log);
    let log = String::from_utf8(log).unwrap();
    out.map(|s| (s, log)).map_err(|e| e.message)
}

/// A run over `n` host devices (or `None` where there is no C++ compiler).
fn run_over(n: usize, a: &TrainArgs) -> Option<Result<(Summary, String), String>> {
    let devices: Option<Vec<HostDevice>> = (0..n).map(|_| HostDevice::start()).collect();
    let mut log = Vec::new();
    let out = run_model_on(devices?, "the hosts", a, &|_| config(), &mut log);
    let log = String::from_utf8(log).unwrap();
    Some(out.map(|s| (s, log)).map_err(|e| e.message))
}

/// A stop on the time budget after the first step: the budget is shorter than a step.
fn stop_after_one_step(a: &mut TrainArgs) {
    a.minutes = Some(1e-9);
}

/// The lines of `train.tsv` after the header, as numbers.
fn train_log(out: &Path) -> Vec<Vec<f64>> {
    fs::read_to_string(out.join("train.tsv"))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.split('\t').map(|v| v.parse().unwrap()).collect())
        .collect()
}

fn eval_log(out: &Path, file: &str) -> Vec<Vec<f64>> {
    fs::read_to_string(out.join(file))
        .unwrap()
        .lines()
        .skip(1)
        .map(|l| l.split('\t').map(|v| v.parse().unwrap()).collect())
        .collect()
}

fn near(what: &str, got: f64, want: f64, tol: f64) {
    let err = (got - want).abs() / (1.0 + want.abs());
    assert!(err <= tol, "{what}: {got} against {want} (difference {err:e}, allowed {tol:e})");
}

/// Every tensor of two files has the same name and shape and nearly the same numbers.
fn same_tensors(what: &str, a: &TensorFile, b: &TensorFile, tol: f32) {
    assert_eq!(a.tensors().len(), b.tensors().len(), "{what}: the files hold different tensors");
    for t in a.tensors() {
        let u = b.get(t.name()).unwrap_or_else(|| panic!("{what}: {} is missing", t.name()));
        assert_eq!(t.shape(), u.shape(), "{what}: shape of {}", t.name());
        let mut worst = 0.0f32;
        for (x, y) in t.data().iter().zip(u.data()) {
            worst = worst.max((x - y).abs() / (1.0 + y.abs()));
        }
        assert!(worst <= tol, "{what}: {} differs by {worst:e} (allowed {tol:e})", t.name());
    }
}

fn cpu_trainer(a: &TrainArgs, root: &Path) -> Trainer {
    let model = MidManModel::new(&config(), &mut Rng::seed_from_u64(a.seed)).unwrap();
    Trainer::new(model, a.config(), sequences(&root.join("data"))).unwrap()
}

macro_rules! host {
    () => {
        match HostDevice::start() {
            Some(device) => device,
            None => return,
        }
    };
}

#[test]
fn the_run_follows_the_cpu_trainer_step_by_step_and_evaluates_as_it_does() {
    let device = host!();
    let root = dir("follows");
    data(&root);
    let mut a = args(&root, 4);
    a.eval_sets = vec![("second".to_string(), root.join("held"))];
    let (summary, log) = run(device, &a).unwrap();
    assert!(summary.finished && summary.steps == 4 && summary.steps_taken == 4);
    assert_eq!(summary.tokens, 4 * (BATCH * SEQ) as u64);
    assert!(log.contains("held-out sets"), "{log}");

    let held = sequences_of(&root.join("held"));
    let mut cpu = cpu_trainer(&a, &root);
    let lines = train_log(&a.out);
    assert_eq!(lines.len(), 4);
    for line in &lines {
        let report = cpu.step().unwrap();
        let at = format!("step {}", report.step);
        near(&format!("{at} step number"), line[0], report.step as f64, 0.0);
        near(&format!("{at} loss"), line[1], f64::from(report.loss), 2e-3);
        near(&format!("{at} gradient norm"), line[2], f64::from(report.grad_norm), 5e-3);
        near(&format!("{at} learning rate"), line[3], f64::from(report.lr), 1e-6);
        near(&format!("{at} tokens"), line[4], cpu.tokens_seen() as f64, 0.0);
        if is_even(report.step) {
            let want = cpu.evaluate(&held, 3).unwrap();
            for file in ["eval.tsv", "eval-second.tsv"] {
                let eval = eval_log(&a.out, file);
                let row = &eval[(report.step / 2 - 1) as usize];
                near(&format!("{at} {file} step"), row[0], report.step as f64, 0.0);
                near(&format!("{at} {file} held-out loss"), row[1], f64::from(want.loss), 2e-3);
                near(&format!("{at} {file} tokens"), row[2], want.tokens as f64, 0.0);
            }
        }
    }
    assert_eq!(summary.held_out.len(), 2);
    assert_eq!(summary.held_out[0].0, "all");
    assert_eq!(summary.held_out[1].0, "second");
    // The weights at the end are the CPU's, to what the order of the sums allows.
    let cpu_weights = a.out.join("cpu-weights.safetensors");
    cpu.export_weights(&cpu_weights).unwrap();
    let theirs = TensorFile::load(&cpu_weights).unwrap();
    let ours = TensorFile::load(a.out.join("weights.safetensors")).unwrap();
    same_tensors("final weights", &ours, &theirs, 5e-3);
    assert_eq!(ours.metadata().get("step").map(String::as_str), Some("4"));
    assert_eq!(ours.metadata().get("tokens_seen").map(String::as_str), Some("64"));
    assert_eq!(
        ours.metadata().get("format").map(String::as_str),
        theirs.metadata().get("format").map(String::as_str)
    );
    assert_eq!(
        ours.metadata().get("checkpoint_version"),
        theirs.metadata().get("checkpoint_version")
    );
    // The state file says the same as the CPU's about the run: every entry of its header.
    let state = TensorFile::load(a.out.join("state.safetensors")).unwrap();
    assert_eq!(state.metadata(), cpu.state_file().unwrap().metadata());
    let summary_txt = fs::read_to_string(a.out.join("summary.txt")).unwrap();
    assert_eq!(summary_txt, "steps 4\ntotal_steps 4\ntokens 64\nfinished true\n");
    let _ = fs::remove_dir_all(&root);
}

/// Whether `n` is even (`%` and `is_multiple_of` are each refused by one of the two compilers).
fn is_even(n: u64) -> bool {
    n / 2 * 2 == n
}

fn sequences_of(dir: &Path) -> Sequences {
    let shard = TokenShard::load(dir.join("held.mmtokens")).unwrap();
    Sequences::new(vec![shard], SEQ).unwrap()
}

#[test]
fn a_run_stopped_on_its_budget_and_resumed_gives_what_a_run_that_was_not_stopped_gives() {
    let root = dir("resumed");
    data(&root);
    // The run that is not stopped.
    let straight = {
        let device = host!();
        let mut a = args(&root, 4);
        a.out = root.join("straight");
        run(device, &a).unwrap().0
    };
    assert!(straight.finished);

    let mut a = args(&root, 4);
    stop_after_one_step(&mut a);
    let (first, log) = run(host!(), &a).unwrap();
    assert!(!first.finished && first.steps == 1 && first.steps_taken == 1, "{first:?}");
    assert!(log.contains("stopped on the time budget"), "{log}");
    assert_eq!(
        fs::read_to_string(a.out.join("summary.txt")).unwrap().lines().last(),
        Some("finished false")
    );
    let state = TensorFile::load(a.out.join("state.safetensors")).unwrap();
    assert!(state.get("adamw.m/embed_tokens.weight").is_some());
    assert!(state.get("adamw.v/embed_tokens.weight").is_some());
    assert_eq!(state.metadata().get("step").map(String::as_str), Some("1"));

    a.minutes = None;
    a.resume = true;
    let (second, log) = run(host!(), &a).unwrap();
    assert!(second.finished && second.steps == 4 && second.steps_taken == 3, "{second:?}");
    assert!(log.contains("resumed at step 1"), "{log}");
    // The log holds all four steps, in order, and the schedule went on where it was.
    let lines = train_log(&a.out);
    assert_eq!(lines.iter().map(|l| l[0] as u64).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    let straight_lines = train_log(&root.join("straight"));
    for (l, s) in lines.iter().zip(&straight_lines) {
        near("learning rate", l[3], s[3], 1e-9);
        near("loss", l[1], s[1], 2e-3);
    }
    same_tensors(
        "weights",
        &TensorFile::load(a.out.join("weights.safetensors")).unwrap(),
        &TensorFile::load(root.join("straight").join("weights.safetensors")).unwrap(),
        2e-3,
    );
    same_tensors(
        "state",
        &TensorFile::load(a.out.join("state.safetensors")).unwrap(),
        &TensorFile::load(root.join("straight").join("state.safetensors")).unwrap(),
        5e-3,
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_run_moves_from_the_gpu_to_the_cpu_and_from_the_cpu_to_the_gpu_through_its_state_file() {
    let root = dir("moves");
    data(&root);
    let a = args(&root, 4);
    // The CPU, start to end.
    let mut whole = cpu_trainer(&a, &root);
    while !whole.done() {
        whole.step().unwrap();
    }
    let whole_file = whole.state_file().unwrap();

    // GPU for one step, then the CPU for the other three.
    let mut gpu = a.clone();
    stop_after_one_step(&mut gpu);
    run(host!(), &gpu).unwrap();
    let mut cpu = cpu_trainer(&a, &root);
    cpu.resume(a.out.join("state.safetensors")).unwrap();
    assert_eq!(cpu.step_count(), 1);
    let first_lr = cpu.step().unwrap().lr;
    while !cpu.done() {
        cpu.step().unwrap();
    }
    assert!(first_lr > 0.0);
    same_tensors("GPU then CPU", &cpu.state_file().unwrap(), &whole_file, 5e-3);

    // The CPU for two steps, then the GPU for the other two.
    let mut cpu = cpu_trainer(&a, &root);
    cpu.step().unwrap();
    cpu.step().unwrap();
    let back = root.join("back");
    fs::create_dir_all(&back).unwrap();
    cpu.save_state(back.join("state.safetensors")).unwrap();
    let mut onward = a.clone();
    onward.out = back.clone();
    onward.resume = true;
    let (summary, log) = run(host!(), &onward).unwrap();
    assert!(summary.finished && summary.steps == 4 && summary.steps_taken == 2, "{summary:?}");
    assert!(log.contains("resumed at step 2"), "{log}");
    let log_header = fs::read_to_string(back.join("train.tsv")).unwrap();
    assert!(log_header.starts_with("step\tloss\tgrad_norm\tlr\ttokens\tseconds\n"), "{log_header}");
    same_tensors(
        "CPU then GPU",
        &TensorFile::load(back.join("state.safetensors")).unwrap(),
        &whole_file,
        5e-3,
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_decay_that_finishes_a_stopped_run_follows_the_cpu_decay() {
    let root = dir("decay");
    data(&root);
    let mut a = args(&root, 20);
    // A warmup of three steps, so that the rate at step 1 is not the rate at step 0.
    a.warmup = Some(3);
    stop_after_one_step(&mut a);
    run(host!(), &a).unwrap();
    a.minutes = None;
    a.resume = true;
    a.anneal_steps = Some(3);
    let (summary, log) = run(host!(), &a).unwrap();
    assert!(summary.finished && summary.steps == 4 && summary.total_steps == 4, "{summary:?}");
    assert!(log.contains("finishing with a decay from step 1 over 3 steps"), "{log}");
    let mut cpu = cpu_trainer(&a, &root);
    cpu.resume(a.out.join("state.safetensors")).unwrap();
    // The state saved at the end remembers the decay: the CPU picks it up and is done.
    assert_eq!((cpu.step_count(), cpu.done()), (4, true));
    let decay = cpu.annealing().expect("the decay is in the state file");
    assert_eq!((decay.start(), decay.steps()), (1, 3));
    // The learning rates of the log are the CPU's for the same decay.
    let mut other = cpu_trainer(&a, &root);
    other.step().unwrap();
    other.anneal(3).unwrap();
    let wanted = other.annealing().unwrap();
    assert_eq!((decay.start(), decay.steps()), (wanted.start(), wanted.steps()));
    near(
        "the rate the decay began at",
        f64::from(decay.from_lr()),
        f64::from(wanted.from_lr()),
        1e-6,
    );
    assert!(wanted.from_lr() > 0.0);
    let lines = train_log(&a.out);
    for line in &lines[1..] {
        let report = other.step().unwrap();
        near("decay learning rate", line[3], f64::from(report.lr), 1e-6);
    }
    assert!(other.done());
    // Continuing the same decay with another number of steps is refused.
    let mut again = a.clone();
    again.anneal_steps = Some(5);
    let message = run(host!(), &again).unwrap_err();
    assert!(
        message.contains("cannot anneal") && message.contains("over 3 steps, not 5"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_run_that_cannot_be_resumed_is_refused_with_the_reason_and_nothing_is_written() {
    let root = dir("refused");
    data(&root);
    let mut a = args(&root, 4);
    stop_after_one_step(&mut a);
    run(host!(), &a).unwrap();
    let saved = fs::read(a.out.join("state.safetensors")).unwrap();
    a.minutes = None;
    a.resume = true;

    let refuse = |a: &TrainArgs, wanted: &str| {
        let message = run(host!(), a).unwrap_err();
        assert!(message.starts_with("cannot resume: "), "{message}");
        assert!(message.contains(wanted), "wanted `{wanted}` in `{message}`");
        assert_eq!(
            fs::read(a.out.join("state.safetensors")).unwrap(),
            saved,
            "the state was touched"
        );
    };
    // Other settings: a different run.
    let mut other = a.clone();
    other.max_lr = Some(0.03);
    refuse(&other, "train.max_lr");
    let mut other = a.clone();
    other.seed = 6;
    refuse(&other, "train.seed");
    // Other data: a different number of sequences.
    shard(&root.join("data"), "more", 100, 9);
    refuse(&a, "data.sequences");
    fs::remove_file(root.join("data").join("more.mmtokens")).unwrap();

    // A file that is not a state file.
    let mut file = TensorFile::new();
    file.push("param/embed_tokens.weight", &[VOCAB, 16], &vec![0.0; VOCAB * 16]).unwrap();
    file.save(a.out.join("state.safetensors")).unwrap();
    let message = run(host!(), &a).unwrap_err();
    assert!(message.contains("no `format` entry"), "{message}");
    // No state at all.
    fs::remove_file(a.out.join("state.safetensors")).unwrap();
    let message = run(host!(), &a).unwrap_err();
    assert!(message.starts_with("cannot resume: "), "{message}");
    let _ = fs::remove_dir_all(&root);
}

/// Rewrites the state of a stopped run with `change` applied to its file.
fn tampered_state(root: &Path, change: impl Fn(&mut TensorFile, &TensorFile)) -> TrainArgs {
    let mut a = args(root, 4);
    stop_after_one_step(&mut a);
    run(HostDevice::start().unwrap(), &a).unwrap();
    let old = TensorFile::load(a.out.join("state.safetensors")).unwrap();
    let mut file = TensorFile::new();
    for (k, v) in old.metadata() {
        file.set_metadata(k.as_str(), v.as_str());
    }
    for t in old.tensors() {
        file.push(t.name(), t.shape(), t.data()).unwrap();
    }
    change(&mut file, &old);
    file.save(a.out.join("state.safetensors")).unwrap();
    a.minutes = None;
    a.resume = true;
    a
}

/// What is wrong with a state file, how to make it so, and what the refusal says.
type Case = (&'static str, Box<dyn Fn(&mut TensorFile, &TensorFile)>, &'static str);

#[test]
fn a_state_file_with_anything_wrong_in_it_is_refused_by_name() {
    if HostDevice::start().is_none() {
        return;
    }
    let root = dir("wrong");
    data(&root);
    let cases: Vec<Case> = vec![
        (
            "a tensor the model does not have",
            Box::new(|f, _| f.push("param/not_a_weight", &[1], &[0.0]).unwrap()),
            "1 tensor(s) this model does not have: param/not_a_weight",
        ),
        (
            "a moment of a parameter the model does not have",
            Box::new(|f, _| f.push("adamw.m/nothing", &[1], &[0.0]).unwrap()),
            "adamw.m/nothing",
        ),
        (
            "a state version from the future",
            Box::new(|f, _| f.set_metadata("state_version", "9")),
            "state version 9",
        ),
        (
            "a position past the end of a pass",
            Box::new(|f, _| f.set_metadata("position", "100000")),
            "batches into a pass of",
        ),
        (
            "another vocabulary",
            Box::new(|f, _| f.set_metadata("data.vocab_size", "41")),
            "`data.vocab_size` 41 and this run has 40: it is not the same data",
        ),
        (
            "a state with no count of the sequences",
            Box::new(|f, old| {
                let mut kept = TensorFile::new();
                for (k, v) in old.metadata().iter().filter(|(k, _)| *k != "data.sequences") {
                    kept.set_metadata(k.as_str(), v.as_str());
                }
                for t in old.tensors() {
                    kept.push(t.name(), t.shape(), t.data()).unwrap();
                }
                *f = kept;
            }),
            "the saved run has no `data.sequences` entry",
        ),
        (
            "a decay with only a start",
            Box::new(|f, _| f.set_metadata("anneal.start", "0")),
            "no `anneal.steps` entry",
        ),
        (
            "a decay that begins after the step the run is at",
            Box::new(|f, _| {
                f.set_metadata("anneal.start", "3");
                f.set_metadata("anneal.steps", "2");
                f.set_metadata("anneal.from_lr", "0.01");
            }),
            "at step 1, before its decay begins at step 3",
        ),
        (
            "a step that is not a number",
            Box::new(|f, _| f.set_metadata("step", "many")),
            "`step` is `many`, not a number",
        ),
    ];
    for (i, (what, change, wanted)) in cases.into_iter().enumerate() {
        let r = dir(&format!("wrong-{i}"));
        data(&r);
        let a = tampered_state(&r, change);
        let message = run(HostDevice::start().unwrap(), &a).unwrap_err();
        assert!(message.contains(wanted), "{what}: `{wanted}` not in `{message}`");
        let _ = fs::remove_dir_all(&r);
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_state_file_that_lacks_a_tensor_or_has_one_of_another_shape_is_refused() {
    if HostDevice::start().is_none() {
        return;
    }
    let drop_tensor = |name: &'static str| {
        move |f: &mut TensorFile, old: &TensorFile| {
            let mut kept = TensorFile::new();
            for (k, v) in old.metadata() {
                kept.set_metadata(k.as_str(), v.as_str());
            }
            for t in old.tensors().iter().filter(|t| t.name() != name) {
                kept.push(t.name(), t.shape(), t.data()).unwrap();
            }
            *f = kept;
        }
    };
    let r = dir("lacks");
    data(&r);
    let a = tampered_state(&r, drop_tensor("adamw.v/blocks.1.mlp.up_proj.weight"));
    let message = run(HostDevice::start().unwrap(), &a).unwrap_err();
    assert!(
        message.contains("missing 1 tensor(s): adamw.v/blocks.1.mlp.up_proj.weight"),
        "{message}"
    );
    let _ = fs::remove_dir_all(&r);

    let r = dir("shape");
    data(&r);
    let a = tampered_state(&r, |f, old| {
        let mut changed = TensorFile::new();
        for (k, v) in old.metadata() {
            changed.set_metadata(k.as_str(), v.as_str());
        }
        for t in old.tensors() {
            if t.name() == "param/final_norm.weight" {
                changed.push(t.name(), &[2, t.data().len() / 2], t.data()).unwrap();
            } else {
                changed.push(t.name(), t.shape(), t.data()).unwrap();
            }
        }
        *f = changed;
    });
    let message = run(HostDevice::start().unwrap(), &a).unwrap_err();
    assert!(message.contains("`param/final_norm.weight` has shape [2, 8]"), "{message}");
    let _ = fs::remove_dir_all(&r);

    // A run saved before any step holds no moments, and one that holds some is refused.
    let r = dir("early");
    data(&r);
    let a = tampered_state(&r, |f, _| {
        f.set_metadata("step", "0");
    });
    let message = run(HostDevice::start().unwrap(), &a).unwrap_err();
    assert!(message.contains("taken no step and yet holds optimizer moments"), "{message}");
    let _ = fs::remove_dir_all(&r);
}

#[test]
fn data_that_does_not_fit_the_run_is_refused_before_any_step() {
    let root = dir("data");
    data(&root);
    // No shards.
    let mut a = args(&root, 4);
    a.shards = root.join("held-nothing");
    fs::create_dir_all(&a.shards).unwrap();
    let message = run(host!(), &a).unwrap_err();
    assert!(message.contains("no .mmtokens files"), "{message}");
    // A directory that is not there.
    a.shards = root.join("missing");
    assert!(run(host!(), &a).unwrap_err().contains("missing"));
    // Shards of another vocabulary than the model's.
    fs::create_dir_all(root.join("wide")).unwrap();
    let tokens: Vec<u32> = (0..100).map(|i| i % 50).collect();
    TokenShard::new(50, 49, tokens).unwrap().save(root.join("wide").join("w.mmtokens")).unwrap();
    let mut a = args(&root, 4);
    a.shards = root.join("wide");
    let message = run(host!(), &a).unwrap_err();
    assert!(message.contains("vocabulary of 50 and the model 40"), "{message}");
    // Settings the schedule cannot have.
    let mut a = args(&root, 4);
    a.warmup = Some(9);
    assert!(run(host!(), &a).is_err());
    assert!(!root.join("out").join("train.tsv").exists(), "nothing was logged");
    // A held-out set smaller than a batch is left out, not an error.
    fs::create_dir_all(root.join("tiny")).unwrap();
    shard(&root.join("tiny"), "t", 12, 3);
    fs::create_dir_all(root.join("exact")).unwrap();
    shard(&root.join("exact"), "e", 17, 4);
    let mut a = args(&root, 2);
    a.eval_shards = Some(root.join("tiny"));
    a.eval_sets =
        vec![("again".to_string(), root.join("held")), ("exact".to_string(), root.join("exact"))];
    let (summary, log) = run(host!(), &a).unwrap();
    assert!(
        log.contains("held-out set all has 1 sequences, fewer than a batch of 2: left out"),
        "{log}"
    );
    assert!(!log.contains("held-out set exact"), "a set of exactly a batch is kept: {log}");
    let names: Vec<&str> = summary.held_out.iter().map(|(n, _, _)| n.as_str()).collect();
    assert_eq!(names, ["again", "exact"]);
    assert!(!a.out.join("eval.tsv").exists());
    assert!(a.out.join("eval-again.tsv").exists() && a.out.join("eval-exact.tsv").exists());
    let _ = fs::remove_dir_all(&root);
}

/// A device that stops working after some launches, and counts them.
struct Failing {
    inner: HostDevice,
    left: usize,
    launched: Arc<AtomicUsize>,
}

impl Device for Failing {
    type Buffer = HostBuffer;

    fn alloc_f32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_f32(n)
    }

    fn alloc_i32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_i32(n)
    }

    fn alloc_f64(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_f64(n)
    }

    fn upload_f32(&mut self, b: &mut HostBuffer, data: &[f32]) -> midman_foundation::Result<()> {
        self.inner.upload_f32(b, data)
    }

    fn upload_i32(&mut self, b: &mut HostBuffer, data: &[i32]) -> midman_foundation::Result<()> {
        self.inner.upload_i32(b, data)
    }

    fn upload_f64(&mut self, b: &mut HostBuffer, data: &[f64]) -> midman_foundation::Result<()> {
        self.inner.upload_f64(b, data)
    }

    fn download_f32(&mut self, b: &HostBuffer, out: &mut [f32]) -> midman_foundation::Result<()> {
        self.inner.download_f32(b, out)
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, HostBuffer>],
    ) -> midman_foundation::Result<()> {
        if self.left == 0 {
            return Err(midman_foundation::Error::invalid("the card has fallen off the bus"));
        }
        self.left -= 1;
        self.launched.fetch_add(1, Ordering::SeqCst);
        self.inner.launch(kernel, launch, args)
    }
}

#[test]
fn a_step_that_fails_ends_the_run_with_its_number_and_keeps_the_last_saved_state() {
    let root = dir("fails");
    data(&root);
    // How many launches does one step take? Count them on a run of two steps.
    let mut one = args(&root, 2);
    one.out = root.join("one");
    one.eval_shards = None;
    let launched = Arc::new(AtomicUsize::new(0));
    let counting = Failing { inner: host!(), left: usize::MAX, launched: Arc::clone(&launched) };
    run_model(counting, "the host", &one, &|_| config(), &mut Vec::new()).unwrap();
    let per_step = launched.load(Ordering::SeqCst) / 2;
    assert!(per_step > 20, "{per_step}");

    // A card that works for two steps and a little more: the third step fails.
    let mut a = args(&root, 4);
    a.eval_shards = None;
    a.save_every = 2;
    let device = Failing { inner: host!(), left: 2 * per_step + 5, launched: Arc::default() };
    let mut log = Vec::new();
    let err = run_model(device, "the host", &a, &|_| config(), &mut log).unwrap_err();
    assert!(err.message.starts_with("step 3: "), "{}", err.message);
    assert!(err.message.contains("fallen off the bus"), "{}", err.message);
    assert_eq!(err.code, 1);
    // The state of step 2 is on disk, and nothing says the run finished.
    let state = TensorFile::load(a.out.join("state.safetensors")).unwrap();
    assert_eq!(state.metadata().get("step").map(String::as_str), Some("2"));
    assert!(!a.out.join("weights.safetensors").exists());
    assert!(!a.out.join("summary.txt").exists());
    assert_eq!(train_log(&a.out).len(), 2);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn the_summary_says_what_the_run_did_as_text_and_as_json() {
    let root = dir("summary");
    data(&root);
    let a = args(&root, 2);
    let (summary, _) = run(host!(), &a).unwrap();
    assert_eq!(summary.device, "the host");
    assert!(summary.parameters > 0 && summary.seconds > 0.0);
    assert!(summary.last_loss.is_some());
    let text = summary.text(BATCH * SEQ);
    assert!(text.contains("finished at step 2 of 2 on the host"), "{text}");
    assert!(text.contains("held-out loss [all]"), "{text}");
    let json =
        midman_tools::json::to_json(&midman_tools::json::Value::Object(summary.json(BATCH * SEQ)));
    for key in
        ["\"steps\":2", "\"total_steps\":2", "\"finished\":true", "\"held_out\":[{\"name\":\"all\""]
    {
        assert!(json.contains(key), "{key} not in {json}");
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_last_step_that_is_not_an_evaluation_step_is_evaluated_after_the_run() {
    let root = dir("last");
    data(&root);
    let a = args(&root, 3);
    let (summary, log) = run(host!(), &a).unwrap();
    let steps: Vec<u64> = eval_log(&a.out, "eval.tsv").iter().map(|r| r[0] as u64).collect();
    assert_eq!(steps, [2, 3]);
    assert!(log.contains("train: final held-out loss "), "{log}");
    assert_eq!(log.matches("held-out loss").count(), 2, "{log}");
    assert_eq!(summary.held_out.len(), 1);
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_state_saved_by_the_cpu_before_its_first_step_starts_a_run_on_the_device() {
    let root = dir("early");
    data(&root);
    let a = args(&root, 3);
    let cpu = cpu_trainer(&a, &root);
    fs::create_dir_all(&a.out).unwrap();
    cpu.save_state(a.out.join("state.safetensors")).unwrap();
    let mut onward = a.clone();
    onward.resume = true;
    let (summary, log) = run(host!(), &onward).unwrap();
    assert!(log.contains("resumed at step 0"), "{log}");
    assert!(summary.finished && summary.steps == 3 && summary.steps_taken == 3, "{summary:?}");
    let mut whole = cpu_trainer(&a, &root);
    while !whole.done() {
        whole.step().unwrap();
    }
    same_tensors(
        "from step 0",
        &TensorFile::load(a.out.join("state.safetensors")).unwrap(),
        &whole.state_file().unwrap(),
        5e-3,
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_run_that_goes_on_into_a_second_pass_over_the_data_saves_where_it_is() {
    let root = dir("passes");
    data(&root);
    // Four sequences, two batches to a pass: three steps end one batch into the second pass.
    fs::remove_file(root.join("data").join("train.mmtokens")).unwrap();
    shard(&root.join("data"), "train", 40, 6);
    let mut a = args(&root, 3);
    a.eval_shards = None;
    run(host!(), &a).unwrap();
    let mut cpu = cpu_trainer(&a, &root);
    while !cpu.done() {
        cpu.step().unwrap();
    }
    let state = TensorFile::load(a.out.join("state.safetensors")).unwrap();
    assert_eq!(state.metadata().get("epoch").map(String::as_str), Some("1"));
    assert_eq!(state.metadata().get("position").map(String::as_str), Some("1"));
    assert_eq!(state.metadata(), cpu.state_file().unwrap().metadata());
    let _ = fs::remove_dir_all(&root);
}

/// The arguments of a run of a batch of four sequences over `devices` devices.
fn args_over(root: &Path, steps: u64, devices: usize) -> TrainArgs {
    let mut a = args(root, steps);
    a.batch = 4;
    a.devices = devices;
    a
}

#[test]
fn a_run_over_two_devices_follows_the_cpu_trainer_as_a_run_over_one_does() {
    let root = dir("two-follow");
    data(&root);
    let a = args_over(&root, 4, 2);
    let Some(done) = run_over(2, &a) else { return };
    let (summary, log) = done.unwrap();
    assert!(summary.finished && summary.steps == 4 && summary.devices == 2, "{summary:?}");
    assert_eq!(summary.tokens, 4 * (4 * SEQ) as u64);
    assert!(log.contains("device the hosts"), "{log}");
    let held = sequences_of(&root.join("held"));
    let mut cpu = cpu_trainer(&a, &root);
    for line in &train_log(&a.out) {
        let report = cpu.step().unwrap();
        let at = format!("step {}", report.step);
        near(&format!("{at} loss"), line[1], f64::from(report.loss), 2e-3);
        near(&format!("{at} gradient norm"), line[2], f64::from(report.grad_norm), 5e-3);
        near(&format!("{at} learning rate"), line[3], f64::from(report.lr), 1e-6);
        near(&format!("{at} tokens"), line[4], cpu.tokens_seen() as f64, 0.0);
        if is_even(report.step) {
            let want = cpu.evaluate(&held, 3).unwrap();
            let row = &eval_log(&a.out, "eval.tsv")[(report.step / 2 - 1) as usize];
            near(&format!("{at} held-out loss"), row[1], f64::from(want.loss), 2e-3);
            near(&format!("{at} held-out tokens"), row[2], want.tokens as f64, 0.0);
        }
    }
    let cpu_weights = a.out.join("cpu-weights.safetensors");
    cpu.export_weights(&cpu_weights).unwrap();
    same_tensors(
        "final weights",
        &TensorFile::load(a.out.join("weights.safetensors")).unwrap(),
        &TensorFile::load(&cpu_weights).unwrap(),
        5e-3,
    );
    let json =
        midman_tools::json::to_json(&midman_tools::json::Value::Object(summary.json(4 * SEQ)));
    assert!(json.contains("\"devices\":2"), "{json}");
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_run_moves_between_one_device_and_two_through_its_state_file() {
    let root = dir("two-moves");
    data(&root);
    let whole_args = args_over(&root, 4, 1);
    let mut whole = cpu_trainer(&whole_args, &root);
    while !whole.done() {
        whole.step().unwrap();
    }
    let whole_file = whole.state_file().unwrap();
    for (from, to) in [(2usize, 1usize), (1, 2)] {
        let out = root.join(format!("from-{from}-to-{to}"));
        let mut first = args_over(&root, 4, from);
        first.out = out.clone();
        stop_after_one_step(&mut first);
        let Some(done) = run_over(from, &first) else { return };
        let (stopped, _) = done.unwrap();
        assert!(!stopped.finished && stopped.steps == 1 && stopped.devices == from);
        let mut second = args_over(&root, 4, to);
        second.out = out.clone();
        second.resume = true;
        let (rest, log) = run_over(to, &second).unwrap().unwrap();
        assert!(
            rest.finished && rest.steps == 4 && rest.steps_taken == 3 && rest.devices == to,
            "{rest:?}"
        );
        assert!(log.contains("resumed at step 1"), "{log}");
        same_tensors(
            &format!("{from} devices then {to}"),
            &TensorFile::load(out.join("state.safetensors")).unwrap(),
            &whole_file,
            5e-3,
        );
    }
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_run_for_some_devices_given_another_number_is_refused_before_anything_is_written() {
    let root = dir("two-count");
    data(&root);
    let a = args_over(&root, 2, 2);
    // One device given for a run of two, and two for a run of one.
    let Some(one) = run_over(1, &a) else { return };
    assert_eq!(one.unwrap_err(), "the run is for 2 devices and 1 were given");
    let b = args_over(&root, 2, 1);
    let Some(two) = run_over(2, &b) else { return };
    assert_eq!(two.unwrap_err(), "the run is for 1 devices and 2 were given");
    assert!(!a.out.exists(), "a refused run wrote into its output directory");
    // A batch that does not divide among the devices, given to the library directly.
    let mut odd = args_over(&root, 2, 2);
    odd.batch = 3;
    let Some(three) = run_over(2, &odd) else { return };
    let e = three.unwrap_err();
    assert!(e.contains("a batch of 3 sequences does not divide among 2 devices"), "{e}");
    let _ = fs::remove_dir_all(&root);
}
