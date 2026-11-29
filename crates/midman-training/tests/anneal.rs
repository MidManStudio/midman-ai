// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "tests/anneal.rs"
// ============================================================================
//! Finishing a run with a decay: the rates follow the line, the run ends where the decay
//! does, and a decay that is stopped and continued is the decay that never stopped.

use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::ModelConfig;
use midman_optim::LinearAnneal;
use midman_training::{StepReport, TrainConfig, Trainer};
use std::path::PathBuf;

fn model_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 12,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 32,
        max_seq_len: 8,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: true,
    }
}

fn data() -> Sequences {
    let ids: Vec<u32> = (0..113).map(|i| ((i * 7 + i / 5) % 5) as u32).collect();
    Sequences::new(vec![TokenShard::new(12, 11, ids).unwrap()], 8).unwrap()
}

fn config(steps: u64) -> TrainConfig {
    let mut config = TrainConfig::new(2, 8, steps);
    config.max_lr = 1e-2;
    config.seed = 11;
    config
}

fn trainer_with(init_seed: u64, config: TrainConfig) -> Trainer {
    let model = MidManModel::new(&model_config(), &mut Rng::seed_from_u64(init_seed)).unwrap();
    Trainer::new(model, config, data()).unwrap()
}

/// The run of the other tests: 20 steps asked for, stopped early.
fn trainer(init_seed: u64) -> Trainer {
    trainer_with(init_seed, config(20))
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let dir = std::env::temp_dir()
            .join(format!("midman-training-anneal-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn same_report(a: &StepReport, b: &StepReport) -> bool {
    a.step == b.step
        && a.loss.to_bits() == b.loss.to_bits()
        && a.grad_norm.to_bits() == b.grad_norm.to_bits()
        && a.lr.to_bits() == b.lr.to_bits()
        && a.tokens == b.tokens
        && a.epoch == b.epoch
}

fn state_bytes(t: &Trainer) -> Vec<u8> {
    t.state_file().unwrap().to_bytes().unwrap()
}

#[test]
fn the_decay_follows_the_line_and_ends_the_run() {
    let mut t = trainer(3);
    let schedule = t.config().schedule().unwrap();
    for _ in 0..5 {
        t.step().unwrap();
    }
    assert!(t.annealing().is_none());
    assert_eq!(t.end_step(), 20);

    t.anneal(4).unwrap();
    assert_eq!(t.end_step(), 9);
    // The decay starts at what the schedule gives at this step, and ends at min_lr.
    let line = LinearAnneal::new(5, 4, schedule.lr(5), t.config().min_lr).unwrap();
    assert_eq!(t.annealing(), Some(line));
    assert_eq!(line.from_lr(), schedule.lr(5));
    assert_eq!(line.to_lr(), 1e-4);

    let mut rates = Vec::new();
    while !t.done() {
        rates.push(t.step().unwrap().lr);
    }
    assert_eq!(t.step_count(), 9);
    assert_eq!(rates.len(), 4);
    for (k, rate) in rates.iter().enumerate() {
        assert_eq!(rate.to_bits(), line.lr(5 + k as u64).to_bits(), "step {}", 6 + k);
    }
    assert_eq!(rates[0].to_bits(), schedule.lr(5).to_bits());
    assert!(rates.windows(2).all(|pair| pair[1] < pair[0]));
    // The settings are still the run's: the schedule's own end is where it was.
    assert_eq!(t.config().total_steps, 20);
}

#[test]
fn a_decay_that_was_stopped_and_continued_is_the_decay_that_never_stopped() {
    let scratch = Scratch::new("continue");
    let mut straight = trainer(3);
    for _ in 0..5 {
        straight.step().unwrap();
    }
    straight.anneal(6).unwrap();
    let mut reports = Vec::new();
    while !straight.done() {
        reports.push(straight.step().unwrap());
    }
    assert_eq!(reports.len(), 6);
    let final_bytes = state_bytes(&straight);

    // Stopped at the start of the decay, inside it (also across the end of a pass of the
    // data, 7 batches), and at the very end.
    for cut in [5u64, 6, 8, 10, 11] {
        let path = scratch.file(&format!("state-{cut}.safetensors"));
        let mut first = trainer(3);
        for _ in 0..5 {
            first.step().unwrap();
        }
        first.anneal(6).unwrap();
        while first.step_count() < cut {
            first.step().unwrap();
        }
        first.save_state(&path).unwrap();
        drop(first);

        // A new process starts from a model initialised some other way, and is not told
        // about the decay: the state has it.
        let mut second = trainer(99);
        second.resume(&path).unwrap();
        assert_eq!(second.annealing(), straight.annealing(), "cut {cut}");
        assert_eq!(second.end_step(), 11);
        for step in cut..11 {
            let report = second.step().unwrap();
            let want = &reports[(step - 5) as usize];
            assert!(
                same_report(&report, want),
                "cut {cut}: step {} gave {report:?}, not {want:?}",
                step + 1
            );
        }
        assert!(second.done());
        assert_eq!(state_bytes(&second), final_bytes, "cut {cut}: the final state differs");
    }
}

#[test]
fn a_state_in_a_decay_takes_the_same_decay_again_and_no_other() {
    let scratch = Scratch::new("again");
    let path = scratch.file("state.safetensors");
    let mut first = trainer(3);
    for _ in 0..5 {
        first.step().unwrap();
    }
    first.anneal(6).unwrap();
    first.step().unwrap();
    first.save_state(&path).unwrap();

    // A restart that gives the same number of steps again, as a workflow does, is fine and
    // keeps the decay where it began (step 5), not at the step it was saved at.
    let mut same = trainer(99);
    same.resume(&path).unwrap();
    same.anneal(6).unwrap();
    assert_eq!(same.annealing(), first.annealing());
    assert_eq!(same.annealing().unwrap().start(), 5);

    let mut other = trainer(99);
    other.resume(&path).unwrap();
    let err = other.anneal(7).unwrap_err().to_string();
    assert!(err.contains("already finishing with a decay over 6 steps, not 7"), "{err}");
    assert_eq!(other.annealing(), first.annealing());
}

#[test]
fn a_state_with_no_decay_leaves_the_run_without_one() {
    let scratch = Scratch::new("none");
    let path = scratch.file("state.safetensors");
    let mut first = trainer(3);
    for _ in 0..3 {
        first.step().unwrap();
    }
    first.save_state(&path).unwrap();
    let mut second = trainer(99);
    second.resume(&path).unwrap();
    assert!(second.annealing().is_none());
    assert_eq!(second.end_step(), 20);
    let file = midman_checkpoint::TensorFile::load(&path).unwrap();
    assert!(file.metadata().keys().all(|key| !key.starts_with("anneal.")));
}

#[test]
fn resume_has_to_come_before_the_decay_and_a_refused_resume_changes_nothing() {
    let scratch = Scratch::new("order");
    let path = scratch.file("state.safetensors");
    let mut first = trainer(3);
    for _ in 0..3 {
        first.step().unwrap();
    }
    first.save_state(&path).unwrap();

    let mut second = trainer(99);
    second.anneal(4).unwrap();
    let before = state_bytes(&second);
    let err = second.resume(&path).unwrap_err().to_string();
    assert!(err.contains("resume has to come before anneal"), "{err}");
    assert_eq!(state_bytes(&second), before);
    assert_eq!(second.step_count(), 0);
}

#[test]
fn a_decay_that_is_not_whole_in_the_state_is_refused_and_nothing_changes() {
    let scratch = Scratch::new("whole");
    let mut first = trainer(3);
    for _ in 0..5 {
        first.step().unwrap();
    }
    first.anneal(6).unwrap();
    first.step().unwrap();
    let good = first.state_file().unwrap();

    let cases: [(&str, Option<&str>, &str); 4] = [
        ("anneal.start", Some("x"), "`anneal.start` is `x`, not a number"),
        ("anneal.from_lr", Some("fast"), "not a number"),
        // The state is at step 6 and the decay would begin after it.
        ("anneal.start", Some("9"), "before its decay begins at step 9"),
        // A rate below min_lr is not a decay.
        ("anneal.from_lr", Some("0.00001"), "anneal: the rate must fall"),
    ];
    for (key, value, want) in cases {
        let mut file = good.clone();
        file.set_metadata(key, value.unwrap());
        let path = scratch.file("bad.safetensors");
        file.save(&path).unwrap();
        let mut run = trainer(99);
        let before = state_bytes(&run);
        let err = run.resume(&path).unwrap_err().to_string();
        assert!(err.contains(want), "{key}={value:?}: {err}");
        assert_eq!(state_bytes(&run), before, "{key}: the refused resume changed the run");
        assert!(run.annealing().is_none());
    }

    // Only one of the three entries: the other two are named as missing.
    let mut plain = trainer(3);
    for _ in 0..5 {
        plain.step().unwrap();
    }
    let mut file = plain.state_file().unwrap();
    file.set_metadata("anneal.start", "3");
    let path = scratch.file("partial.safetensors");
    file.save(&path).unwrap();
    let mut run = trainer(99);
    let err = run.resume(&path).unwrap_err().to_string();
    assert!(err.contains("has a decay but no `anneal.steps` entry"), "{err}");
}

#[test]
fn a_run_still_in_warmup_cannot_be_decayed_and_a_run_without_steps_cannot() {
    // Warmup over 200 of 300 steps: the rate at step 0 is below min_lr.
    let mut config = config(300);
    config.warmup_steps = 200;
    let mut run = trainer_with(3, config);
    assert!(run.anneal(10).is_err());
    assert!(run.annealing().is_none());
    // The decay of zero steps is refused by the schedule.
    let mut plain = trainer(3);
    plain.step().unwrap();
    assert!(plain.anneal(0).is_err());
    assert!(plain.annealing().is_none());
}

#[test]
fn a_run_that_had_finished_can_be_decayed_at_the_floor() {
    let mut t = trainer_with(3, config(4));
    while !t.done() {
        t.step().unwrap();
    }
    t.anneal(3).unwrap();
    assert!(!t.done());
    let rates: Vec<f32> =
        std::iter::from_fn(|| (!t.done()).then(|| t.step().unwrap().lr)).collect();
    assert_eq!(rates, vec![1e-4; 3]);
    assert_eq!(t.step_count(), 7);
}
