// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "tests/train_anneal.rs"
// ============================================================================
//! The `train` example run as a program the way the Train workflow runs it: a run that stops
//! on its time budget, then finished with `--resume --anneal-steps N`, once straight and once
//! stopped again in the middle of the decay. Both must end with the same weights.

use midman_data::TokenShard;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CODE: &str = "pub fn area(w: u32, h: u32) -> u32 {\n    if w == 0 {\n        return 0;\n    }\n    for i in 0..h {\n        println!(\"{}\", i);\n    }\n    w * h\n}\n\nimpl Shape {\n    fn new() -> Self {\n        Shape { sides: vec![1, 2, 3] }\n    }\n}\n";

struct Fixture {
    dir: PathBuf,
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir =
            std::env::temp_dir().join(format!("midman-train-anneal-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("shards")).unwrap();
        let tokenizer =
            Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens())
                .unwrap();
        let eos = tokenizer.special_id("<|endoftext|>").unwrap();
        let vocab = u32::try_from(tokenizer.vocab_size()).unwrap();
        let ids: Vec<u32> = CODE.repeat(12).bytes().map(u32::from).chain([eos]).collect();
        TokenShard::new(vocab, eos, ids)
            .unwrap()
            .save(dir.join("shards").join("a.mmtokens"))
            .unwrap();
        Fixture { dir }
    }

    fn out(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// The built example, built now if the test was started without building examples.
fn example() -> PathBuf {
    let exe = std::env::current_exe().unwrap();
    let profile_dir = exe.parent().unwrap().parent().unwrap();
    let path = profile_dir.join("examples").join(format!("train{}", std::env::consts::EXE_SUFFIX));
    if !path.exists() {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let status = Command::new(cargo)
            .args(["build", "--offline", "-p", "midman-training", "--example", "train"])
            .status()
            .unwrap();
        assert!(status.success(), "could not build the example train");
    }
    assert!(path.exists(), "{} does not exist", path.display());
    path
}

/// The settings every run of these tests shares: a 20-step run of the smoke model.
fn train(f: &Fixture, out: &str, extra: &[&str]) -> Output {
    Command::new(example())
        .args(["--shards", f.dir.join("shards").to_str().unwrap()])
        .args(["--out", f.out(out).to_str().unwrap()])
        .args(["--preset", "smoke", "--steps", "20", "--batch", "2", "--seq", "16"])
        .args(["--log-every", "1", "--save-every", "100", "--eval-every", "1000", "--seed", "3"])
        .args(extra)
        .output()
        .unwrap()
}

fn ok(output: &Output) -> String {
    assert!(
        output.status.success(),
        "the example failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn summary(dir: &Path) -> String {
    std::fs::read_to_string(dir.join("summary.txt")).unwrap()
}

/// The learning rates of a run's log, with their steps.
fn rates(dir: &Path) -> Vec<(u64, f64)> {
    let log = std::fs::read_to_string(dir.join("train.tsv")).unwrap();
    log.lines()
        .skip(1)
        .map(|line| {
            let fields: Vec<&str> = line.split('\t').collect();
            (fields[0].parse().unwrap(), fields[3].parse().unwrap())
        })
        .collect()
}

#[test]
fn a_stopped_run_is_finished_with_a_decay_and_the_summary_says_where_it_ends() {
    let f = Fixture::new("finish");
    ok(&train(&f, "run", &["--minutes", "0.00001"]));
    let first = summary(&f.out("run"));
    assert!(first.contains("steps 1\n"), "{first}");
    assert!(first.contains("total_steps 20\n"), "{first}");
    assert!(first.contains("finished false"), "{first}");

    let log = ok(&train(&f, "run", &["--resume", "--anneal-steps", "4"]));
    assert!(log.contains("finishing with a decay from step 1 over 4 steps"), "{log}");
    assert!(log.contains("step 5/5"), "{log}");
    let last = summary(&f.out("run"));
    assert!(last.contains("steps 5\n"), "{last}");
    assert!(last.contains("total_steps 5\n"), "{last}");
    assert!(last.contains("finished true"), "{last}");

    // The rates after the first step fall along the line to min_lr (1e-4 by default).
    let rates = rates(&f.out("run"));
    let after: Vec<f64> = rates.iter().filter(|(step, _)| *step > 1).map(|(_, lr)| *lr).collect();
    assert_eq!(after.len(), 4, "{rates:?}");
    assert!(after.windows(2).all(|pair| pair[1] < pair[0]), "{after:?}");
    assert!((after[0] - 1e-3).abs() < 1e-9, "the decay starts at the rate of step 1: {after:?}");
    assert!(after[3] > 1e-4 && after[3] < 4e-4, "{after:?}");
}

#[test]
fn a_decay_stopped_in_the_middle_ends_with_the_weights_of_the_decay_that_never_stopped() {
    let f = Fixture::new("middle");
    ok(&train(&f, "straight", &["--minutes", "0.00001"]));
    ok(&train(&f, "straight", &["--resume", "--anneal-steps", "4"]));

    ok(&train(&f, "cut", &["--minutes", "0.00001"]));
    // The decay is stopped by the time budget after one step of it ...
    ok(&train(&f, "cut", &["--resume", "--anneal-steps", "4", "--minutes", "0.00001"]));
    let middle = summary(&f.out("cut"));
    assert!(middle.contains("steps 2\n") && middle.contains("total_steps 5\n"), "{middle}");
    assert!(middle.contains("finished false"), "{middle}");
    // ... and continued with the same number of steps, as the workflow's next run does.
    let log = ok(&train(&f, "cut", &["--resume", "--anneal-steps", "4"]));
    assert!(log.contains("finishing with a decay from step 1 over 4 steps"), "{log}");
    assert!(summary(&f.out("cut")).contains("finished true"));

    let straight = std::fs::read(f.out("straight").join("weights.safetensors")).unwrap();
    let cut = std::fs::read(f.out("cut").join("weights.safetensors")).unwrap();
    assert_eq!(straight, cut, "the weights differ");
    assert_eq!(rates(&f.out("straight")), rates(&f.out("cut")).into_iter().collect::<Vec<_>>());
}

#[test]
fn the_decay_is_refused_when_it_cannot_be_what_was_asked() {
    let f = Fixture::new("refuse");
    let output = train(&f, "run", &["--anneal-steps", "3"]);
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("--anneal-steps needs --resume"), "{err}");

    let output = train(&f, "run", &["--resume", "--anneal-steps", "0"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("above zero"));

    // A decay over a number of steps, then another number for the same decay.
    ok(&train(&f, "run", &["--minutes", "0.00001"]));
    ok(&train(&f, "run", &["--resume", "--anneal-steps", "4", "--minutes", "0.00001"]));
    let output = train(&f, "run", &["--resume", "--anneal-steps", "6"]);
    assert!(!output.status.success());
    let err = String::from_utf8_lossy(&output.stderr);
    assert!(err.contains("already finishing with a decay over 4 steps, not 6"), "{err}");

    // Nothing to resume from.
    let output = train(&f, "none", &["--resume", "--anneal-steps", "3"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot resume"));
}
