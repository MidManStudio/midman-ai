// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "tests/class_eval.rs"
// ============================================================================
//! The `class_eval` example run as a program on files it would be given by a Train run: a
//! weights file, a tokenizer and held-out shards. Its `all` row must be the loss that
//! `evaluate_model` gives for the same weights and shards.

use midman_checkpoint::{parameters_to_file, TensorFile};
use midman_data::{Sequences, TokenShard};
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use midman_training::evaluate_model;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const CODE: &str = "pub fn area(w: u32, h: u32) -> u32 {\n    if w == 0 {\n        return 0;\n    }\n    for i in 0..h {\n        println!(\"{}\", i);\n    }\n    w * h\n}\n\nimpl Shape {\n    fn new() -> Self {\n        Shape { sides: vec![1, 2, 3] }\n    }\n}\n";

struct Fixture {
    dir: PathBuf,
    weights: PathBuf,
    tokenizer: PathBuf,
}

fn tokenizer() -> Tokenizer {
    Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens()).unwrap()
}

fn sequences(dir: &Path, seq: usize) -> Sequences {
    let mut paths: Vec<PathBuf> =
        std::fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    paths.sort();
    let shards = paths.iter().map(|p| TokenShard::load(p).unwrap()).collect();
    Sequences::new(shards, seq).unwrap()
}

impl Fixture {
    fn new(name: &str) -> Fixture {
        let dir =
            std::env::temp_dir().join(format!("midman-class-eval-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer = tokenizer();
        let config = Preset::Smoke.config(tokenizer.vocab_size());
        let model = MidManModel::new(&config, &mut Rng::seed_from_u64(5)).unwrap();
        let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
        let (weights, tokens) = (dir.join("weights.safetensors"), dir.join("tokenizer.txt"));
        file.save(&weights).unwrap();
        tokenizer.save(&tokens).unwrap();
        // Held-out shards: the bytes of some Rust code, as many times as it takes to make
        // a few sequences, in two files of one set and one of another.
        let eos = tokenizer.special_id("<|endoftext|>").unwrap();
        let vocab = u32::try_from(tokenizer.vocab_size()).unwrap();
        // The code twelve times, each followed by the highest byte and ended by the end-of-text
        // token: the last byte token and the first special one are next to each other.
        let ids: Vec<u32> =
            (0..12).flat_map(|_| CODE.bytes().map(u32::from).chain([255, eos])).collect();
        for (set, parts) in [("held-rust-code", 2), ("held-shell-code", 1)] {
            let set_dir = dir.join("shards").join(set);
            std::fs::create_dir_all(&set_dir).unwrap();
            for part in 0..parts {
                let shard = TokenShard::new(vocab, eos, ids.clone()).unwrap();
                shard.save(set_dir.join(format!("shard-{part}.mmtokens"))).unwrap();
            }
        }
        Fixture { dir, weights, tokenizer: tokens }
    }

    fn set(&self, name: &str) -> PathBuf {
        self.dir.join("shards").join(name)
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
    let path =
        profile_dir.join("examples").join(format!("class_eval{}", std::env::consts::EXE_SUFFIX));
    if !path.exists() {
        let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".to_string());
        let status = Command::new(cargo)
            .args(["build", "--offline", "-p", "midman-training", "--example", "class_eval"])
            .status()
            .unwrap();
        assert!(status.success(), "could not build the example class_eval");
    }
    assert!(path.exists(), "{} does not exist", path.display());
    path
}

fn run(f: &Fixture, extra: &[&str]) -> Output {
    Command::new(example())
        .args(["--weights", f.weights.to_str().unwrap()])
        .args(["--tokenizer", f.tokenizer.to_str().unwrap()])
        .args(["--seq", "16", "--batch", "4", "--eval-batches", "3"])
        .args(extra)
        .output()
        .unwrap()
}

/// `kind -> (tokens, loss, top1, bytes)` of one set in a TSV.
fn rows(tsv: &str, set: &str) -> BTreeMap<String, (u64, f32, f32, u64)> {
    tsv.lines()
        .skip(1)
        .filter_map(|line| {
            let cols: Vec<&str> = line.split('\t').collect();
            (cols[0] == set).then(|| {
                let num = |s: &str| if s == "-" { f32::NAN } else { s.parse().unwrap() };
                let count = |s: &str| s.parse().unwrap();
                let row = (count(cols[2]), num(cols[3]), num(cols[4]), count(cols[5]));
                (cols[1].to_string(), row)
            })
        })
        .collect()
}

#[test]
fn the_program_writes_a_table_for_each_set_and_its_all_row_is_the_trainers_loss() {
    let f = Fixture::new("all");
    let out = f.dir.join("out");
    let set_a = format!("rust-code={}", f.set("held-rust-code").display());
    let set_b = format!("shell-code={}", f.set("held-shell-code").display());
    let result =
        run(&f, &["--eval-set", &set_a, "--eval-set", &set_b, "--out", out.to_str().unwrap()]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(result.status.success(), "{stderr}");
    let stdout = String::from_utf8(result.stdout).unwrap();
    assert!(stdout.contains("### Loss by kind of token, rust-code"), "{stdout}");
    assert!(stdout.contains("### Loss by kind of token, shell-code"), "{stdout}");
    for kind in
        ["close brace", "close paren or bracket", "open brace", "whitespace", "word", "other"]
    {
        assert!(stdout.contains(&format!("| {kind} |")), "{kind}: {stdout}");
    }
    assert!(stderr.contains("preset Smoke, vocabulary 264"), "{stderr}");
    assert_eq!(std::fs::read_to_string(out.join("class-eval.md")).unwrap(), stdout);

    // The `all` row is what `evaluate_model` gives for the same weights and shards.
    let file = TensorFile::load(&f.weights).unwrap();
    let config = Preset::Smoke.config(264);
    let mut model = MidManModel::new(&config, &mut Rng::seed_from_u64(0)).unwrap();
    midman_checkpoint::load_parameters(&file, &mut model.parameters_mut()).unwrap();
    let tsv = std::fs::read_to_string(out.join("class-eval.tsv")).unwrap();
    for (set, dir) in [("rust-code", "held-rust-code"), ("shell-code", "held-shell-code")] {
        let want = evaluate_model(&model, &sequences(&f.set(dir), 16), 4, 3).unwrap();
        let table = rows(&tsv, set);
        let (tokens, loss, _, bytes) = table["all"];
        // Every token here is one byte or the end of a text, which is none.
        assert!(bytes > 0 && bytes < tokens, "{set}: {bytes} bytes, {tokens} tokens");
        assert_eq!(table.iter().filter(|(k, _)| *k != "all").map(|(_, v)| v.3).sum::<u64>(), bytes);
        let bits = f64::from(loss) * tokens as f64 / std::f64::consts::LN_2 / bytes as f64;
        let line = format!("Bits per byte (all): **{bits:.3}**, over {bytes} bytes of text");
        assert!(stdout.contains(&line), "{line}: {stdout}");
        assert_eq!(tokens, want.tokens, "{set}");
        assert!((loss - want.loss).abs() < 1e-4, "{set}: {loss} vs {}", want.loss);
        // The code has braces, parentheses and words: those kinds are present; the kinds add up.
        assert!(table["close brace"].0 > 0 && table["close paren or bracket"].0 > 0, "{table:?}");
        assert!(table["word"].0 > 0 && table["whitespace"].0 > 0);
        let sum: u64 = table.iter().filter(|(k, _)| *k != "all").map(|(_, v)| v.0).sum();
        assert_eq!(sum, tokens);
    }
    // Two shards of one set are one set: more sequences than one shard has.
    let big = rows(&tsv, "rust-code")["all"].0;
    let small = rows(&tsv, "shell-code")["all"].0;
    assert!(big >= small);
}

#[test]
fn a_bytes_only_vocabulary_puts_each_byte_in_the_kind_of_its_character() {
    // Every token is one byte, so the kinds are easy to count in the text itself.
    let f = Fixture::new("count");
    let set = format!("rust-code={}", f.set("held-shell-code").display());
    let result = run(
        &f,
        &[
            "--eval-set",
            &set,
            "--batch",
            "1",
            "--eval-batches",
            "1000",
            "--out",
            f.dir.join("o").to_str().unwrap(),
        ],
    );
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    let tsv = std::fs::read_to_string(f.dir.join("o").join("class-eval.tsv")).unwrap();
    let table = rows(&tsv, "rust-code");
    let data = sequences(&f.set("held-shell-code"), 16);
    // With a batch of one and more batches than windows, every window is read: the targets are
    // every token but the first of each.
    let (mut closers, mut text, mut ends) = (0u64, 0u64, 0u64);
    for i in 0..data.len() {
        let window = data.window(i).unwrap();
        closers += window[1..].iter().filter(|&&t| t == u32::from(b'}')).count() as u64;
        text += window[1..].iter().filter(|&&t| t < 256).count() as u64;
        ends += window[1..].iter().filter(|&&t| t >= 256).count() as u64;
    }
    assert_eq!(table["close brace"].0, closers, "every `}}` target, and no other token");
    // The end-of-text tokens are predicted and counted, and their names are not bytes of text.
    assert!(ends > 0);
    assert_eq!((table["all"].0, table["all"].3), (text + ends, text));
}

#[test]
fn mistakes_are_refused_with_a_reason() {
    let f = Fixture::new("errors");
    let set = format!("a={}", f.set("held-rust-code").display());
    let fail = |extra: &[&str]| {
        let result = run(&f, extra);
        assert!(!result.status.success());
        String::from_utf8_lossy(&result.stderr).to_string()
    };
    assert!(fail(&[]).contains("--eval-set is required"));
    assert!(fail(&["--eval-set", "no-equals"]).contains("must be NAME=DIR"));
    assert!(fail(&["--eval-set", "a b=x"]).contains("not a name for a set"));
    assert!(fail(&["--eval-set", &set, "--bogus", "1"]).contains("unknown flag --bogus"));
    for flag in ["--seq", "--batch", "--eval-batches"] {
        let message = fail(&["--eval-set", &set, flag, "0"]);
        assert!(message.contains("must be above zero"), "{flag}: {message}");
    }
    assert!(fail(&["--eval-set", &set, "--seq", "x"]).contains("must be a whole number"));
    assert!(fail(&["--eval-set", "a=/no/such/dir"]).contains("/no/such/dir"));
    assert!(fail(&["--eval-set", &set, "--preset", "huge"]).contains("huge"));
    // A tokenizer of another size is not the model's.
    let other = Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), Vec::new()).unwrap();
    other.save(f.dir.join("other.txt")).unwrap();
    let result = Command::new(example())
        .args(["--weights", f.weights.to_str().unwrap()])
        .args(["--tokenizer", f.dir.join("other.txt").to_str().unwrap()])
        .args(["--seq", "16", "--batch", "4", "--eval-batches", "3", "--eval-set", &set])
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("not from the same run"));
}
