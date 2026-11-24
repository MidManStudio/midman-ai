// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "tests/cli.rs"
// ============================================================================
//! The command line run in-process on a small random model (the Smoke shape) with a
//! bytes-only vocabulary, and once as the real binary.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use midman_tools::json::{parse, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The files of the model, made once for all the tests of this process.
fn fixture() -> &'static (PathBuf, PathBuf) {
    static FILES: OnceLock<(PathBuf, PathBuf)> = OnceLock::new();
    FILES.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("midman-cli-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let tokenizer =
            Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens())
                .unwrap();
        let config = Preset::Smoke.config(tokenizer.vocab_size());
        let model = MidManModel::new(&config, &mut Rng::seed_from_u64(1)).unwrap();
        let file = parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap();
        let (weights, tokens) = (dir.join("weights.safetensors"), dir.join("tokenizer.txt"));
        file.save(&weights).unwrap();
        tokenizer.save(&tokens).unwrap();
        (weights, tokens)
    })
}

fn model_flags() -> Vec<String> {
    let (weights, tokenizer) = fixture();
    vec![
        "--weights".to_string(),
        weights.display().to_string(),
        "--tokenizer".to_string(),
        tokenizer.display().to_string(),
    ]
}

/// Runs the command line: the exit code, standard output, standard error.
fn cli(args: &[&str], stdin: &str) -> (u8, String, String) {
    let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_cli::run(&args, &mut stdin.as_bytes(), &mut out, &mut err);
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

/// The same with the model flags first.
fn with_model(args: &[&str], stdin: &str) -> (u8, String, String) {
    let mut all = vec![args[0]];
    let flags = model_flags();
    all.extend(flags.iter().map(String::as_str));
    all.extend(&args[1..]);
    cli(&all, stdin)
}

fn json(text: &str) -> Value {
    parse(text.trim_end()).unwrap_or_else(|e| panic!("not JSON: {e:?}: {text}"))
}

#[test]
fn info_says_what_the_model_is_in_text_and_in_json() {
    let (code, out, _) = with_model(&["info"], "");
    assert_eq!(code, 0);
    assert!(out.contains("preset: smoke\n"), "{out}");
    assert!(out.contains("window: 128 tokens"), "{out}");
    assert!(out.contains("fill-in-the-middle tokens: yes"), "{out}");
    let (code, out, _) = with_model(&["info", "--json"], "");
    assert_eq!(code, 0);
    assert_eq!(out.matches('\n').count(), 1, "one line: {out}");
    let doc = json(&out);
    assert_eq!(doc.get("schema").and_then(Value::as_i64), Some(1));
    assert_eq!(doc.get("command").and_then(Value::as_str), Some("info"));
    assert_eq!(doc.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(doc.get("preset").and_then(Value::as_str), Some("smoke"));
    assert_eq!(doc.get("vocab_size").and_then(Value::as_i64), Some(264));
    assert_eq!(doc.get("window").and_then(Value::as_i64), Some(128));
    assert_eq!(doc.get("fim").and_then(Value::as_bool), Some(true));
}

#[test]
fn generate_writes_the_prompt_then_the_text_and_is_repeatable() {
    let (code, out, err) = with_model(&["generate", "--prompt", "fn main", "--max-new", "12"], "");
    assert_eq!(code, 0, "{err}");
    assert!(out.starts_with("fn main"), "{out:?}");
    assert!(out.ends_with('\n'));
    assert!(err.contains("generate: preset smoke"), "{err}");
    assert!(err.contains("generate: sample 1:"), "{err}");
    assert!(!err.contains("cut to fit"), "{err}");
    let (_, again, _) = with_model(&["generate", "--prompt", "fn main", "--max-new", "12"], "");
    assert_eq!(out, again);
    // `--name=value` is the same as `--name value`.
    let (_, equals, _) = with_model(&["generate", "--prompt=fn main", "--max-new=12"], "");
    assert_eq!(out, equals);
}

#[test]
fn generate_json_has_the_text_and_the_numbers() {
    let (code, out, _) = with_model(
        &["generate", "--json", "--prompt", "abc", "--max-new", "10", "--seed", "7"],
        "",
    );
    assert_eq!(code, 0);
    assert_eq!(out.matches('\n').count(), 1);
    let doc = json(&out);
    assert_eq!(doc.get("command").and_then(Value::as_str), Some("generate"));
    let samples = doc.get("samples").and_then(Value::as_array).unwrap();
    assert_eq!(samples.len(), 1);
    let sample = &samples[0];
    assert_eq!(sample.get("seed").and_then(Value::as_i64), Some(7));
    assert_eq!(sample.get("prompt_tokens").and_then(Value::as_i64), Some(3));
    assert_eq!(sample.get("dropped_tokens").and_then(Value::as_i64), Some(0));
    let new_tokens = sample.get("new_tokens").and_then(Value::as_i64).unwrap();
    assert!((1..=10).contains(&new_tokens));
    assert!(sample.get("text").and_then(Value::as_str).is_some());
    assert!(matches!(
        sample.get("finish").and_then(Value::as_str),
        Some("max_tokens" | "end_of_text" | "context_full")
    ));
    assert!(sample.get("seconds").and_then(Value::as_f64).unwrap() >= 0.0);
}

#[test]
fn samples_use_the_next_seeds_and_say_so() {
    let (code, out, _) = with_model(
        &["generate", "--prompt", "x", "--samples", "3", "--seed", "5", "--max-new", "6"],
        "",
    );
    assert_eq!(code, 0);
    assert!(out.contains("--- sample 1 (seed 5) ---"), "{out}");
    assert!(out.contains("--- sample 2 (seed 6) ---"), "{out}");
    assert!(out.contains("--- sample 3 (seed 7) ---"), "{out}");
    let (_, out, _) = with_model(
        &["generate", "--json", "--prompt", "x", "--samples", "2", "--seed", "5", "--max-new", "6"],
        "",
    );
    let doc = json(&out);
    let seeds: Vec<i64> = doc
        .get("samples")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .map(|s| s.get("seed").and_then(Value::as_i64).unwrap())
        .collect();
    assert_eq!(seeds, vec![5, 6]);
}

#[test]
fn a_fill_writes_the_prefix_the_middle_and_the_suffix() {
    let (code, out, err) =
        with_model(&["generate", "--prompt", "fn f() {", "--suffix", "}", "--max-new", "8"], "");
    assert_eq!(code, 0, "{err}");
    assert!(out.starts_with("fn f() {"), "{out:?}");
    assert!(out.ends_with("}\n"), "{out:?}");
}

#[test]
fn the_prompt_can_come_from_standard_input_or_a_file() {
    let (_, inline, _) = with_model(&["generate", "--prompt", "a b\nc", "--max-new", "5"], "");
    let (code, piped, err) =
        with_model(&["generate", "--prompt-file", "-", "--max-new", "5"], "a b\nc");
    assert_eq!(code, 0, "{err}");
    assert_eq!(inline, piped);
    let file = fixture().0.with_file_name("prompt.txt");
    std::fs::write(&file, "a b\nc").unwrap();
    let (_, from_file, _) =
        with_model(&["generate", "--prompt-file", file.to_str().unwrap(), "--max-new", "5"], "");
    assert_eq!(inline, from_file);
}

#[test]
fn a_long_prompt_is_cut_and_the_report_says_how_much() {
    let long = "x".repeat(400);
    let (code, out, err) = with_model(&["generate", "--prompt", &long, "--max-new", "4"], "");
    assert_eq!(code, 0, "{err}");
    assert!(err.contains("tokens of the prompt cut to fit the window"), "{err}");
    let (_, out_json, _) =
        with_model(&["generate", "--json", "--prompt", &long, "--max-new", "4"], "");
    let doc = json(&out_json);
    let sample = &doc.get("samples").and_then(Value::as_array).unwrap()[0];
    assert_eq!(sample.get("dropped_tokens").and_then(Value::as_i64), Some(400 - 124));
    assert!(out.starts_with(&long), "the prompt is written whole");
}

#[test]
fn usage_errors_exit_2_and_say_what_is_wrong() {
    for (args, wanted) in [
        (vec!["nope"], "unknown command `nope`"),
        (vec!["info", "--nope", "1"], "unknown flag `--nope`"),
        (vec!["info", "--prompt", "x"], "--prompt is not a flag of `info`"),
        (vec!["generate", "--max-new", "ten"], "`ten` is not a number for --max-new"),
        (vec!["generate", "--max-new"], "--max-new needs a value"),
        (vec!["generate", "--seed", "1", "--seed", "2"], "--seed is given twice"),
        (vec!["generate", "extra"], "unexpected argument `extra`"),
        (vec!["generate", "--special=1"], "--special takes no value"),
        (vec!["generate", "--preset", "huge"], "huge"),
        (vec!["generate"], "--weights is required"),
    ] {
        let (code, out, err) = cli(&args, "");
        assert_eq!(code, 2, "{args:?}: {err}");
        assert!(out.is_empty(), "{args:?}");
        assert!(err.contains(wanted), "{args:?}: {err}");
    }
    let (code, _, err) = with_model(&["generate", "--samples", "0"], "");
    assert_eq!((code, err.contains("--samples must be at least 1")), (2, true));
    let (code, _, err) = with_model(&["generate", "--prompt", "a", "--prompt-file", "-"], "");
    assert_eq!((code, err.contains("not both")), (2, true));
    let (code, _, err) = with_model(&["generate", "--prompt-file", "-", "--suffix-file", "-"], "");
    assert_eq!((code, err.contains("only one")), (2, true));
}

#[test]
fn a_usage_error_with_json_is_a_json_report() {
    let (code, out, err) = cli(&["generate", "--json", "--bogus"], "");
    assert_eq!(code, 2);
    assert!(err.is_empty(), "{err}");
    let doc = json(&out);
    assert_eq!(doc.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(doc.get("command").and_then(Value::as_str), Some("generate"));
    let error = doc.get("error").unwrap();
    assert_eq!(error.get("kind").and_then(Value::as_str), Some("usage"));
    assert!(error.get("message").and_then(Value::as_str).unwrap().contains("--bogus"));
}

#[test]
fn a_missing_file_exits_3_and_a_wrong_model_exits_1() {
    let (code, out, err) =
        cli(&["info", "--weights", "/no/such/file", "--tokenizer", "/no/such"], "");
    assert_eq!(code, 3, "{err}");
    assert!(out.is_empty());
    assert!(err.contains("/no/such/file"), "{err}");
    let (code, out, _) =
        cli(&["info", "--json", "--weights", "/no/such/file", "--tokenizer", "/no/such"], "");
    assert_eq!(code, 3);
    let kind = json(&out)
        .get("error")
        .and_then(|e| e.get("kind"))
        .and_then(Value::as_str)
        .map(String::from);
    assert_eq!(kind.as_deref(), Some("environment"));
    // A file that is not a checkpoint, and a tokenizer of another model.
    let dir = fixture().0.parent().unwrap().to_path_buf();
    let junk = dir.join("junk.safetensors");
    std::fs::write(&junk, b"not a checkpoint").unwrap();
    let (_, tokenizer) = fixture();
    let (code, _, err) = cli(
        &["info", "--weights", junk.to_str().unwrap(), "--tokenizer", tokenizer.to_str().unwrap()],
        "",
    );
    assert_eq!(code, 1, "{err}");
    let other = dir.join("other-tokenizer.txt");
    let small = Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), Vec::new()).unwrap();
    small.save(&other).unwrap();
    let (weights, _) = fixture();
    let (code, _, err) = cli(
        &["info", "--weights", weights.to_str().unwrap(), "--tokenizer", other.to_str().unwrap()],
        "",
    );
    assert_eq!(code, 1);
    assert!(err.contains("not from the same run"), "{err}");
}

#[test]
fn repl_writes_a_text_for_each_line_until_quit() {
    let input = "fn a\n\nfn b\\nx\n/quit\nnever read\n";
    let (code, out, err) = with_model(&["repl", "--max-new", "6"], input);
    assert_eq!(code, 0, "{err}");
    // Two prompts, so two texts; the blank line asks nothing.
    assert_eq!(err.matches("> ").count(), 4, "{err:?}");
    assert!(out.matches('\n').count() >= 2, "{out:?}");
    let (_, first, _) = with_model(&["generate", "--prompt", "fn a", "--max-new", "6"], "");
    let first_text = first.strip_prefix("fn a").unwrap().trim_end_matches('\n');
    assert!(out.starts_with(first_text), "{out:?} vs {first_text:?}");
    // The end of input leaves too.
    let (code, _, _) = with_model(&["repl"], "");
    assert_eq!(code, 0);
}

#[test]
fn repl_json_is_one_line_per_prompt() {
    let (code, out, err) =
        with_model(&["repl", "--json", "--max-new", "4", "--seed", "3"], "a\\nb\nc\n");
    assert_eq!(code, 0, "{err}");
    assert!(err.is_empty(), "{err:?}");
    let lines: Vec<&str> = out.lines().collect();
    assert_eq!(lines.len(), 2, "{out}");
    let first = json(lines[0]);
    assert_eq!(first.get("command").and_then(Value::as_str), Some("repl"));
    assert_eq!(first.get("prompt").and_then(Value::as_str), Some("a\nb"));
    assert_eq!(first.get("seed").and_then(Value::as_i64), Some(3));
    let second = json(lines[1]);
    assert_eq!(second.get("prompt").and_then(Value::as_str), Some("c"));
    assert_eq!(second.get("seed").and_then(Value::as_i64), Some(4));
}

#[test]
fn help_and_version_need_no_model() {
    for args in [vec![], vec!["help"], vec!["--help"], vec!["info", "--help"], vec!["-h"]] {
        let (code, out, _) = cli(&args, "");
        assert_eq!(code, 0, "{args:?}");
        assert!(out.contains("usage: midman <command>"), "{args:?}: {out}");
        assert!(out.contains("exit codes"), "{args:?}");
    }
    let (code, out, _) = cli(&["help", "--json"], "");
    assert_eq!(code, 0);
    let doc = json(&out);
    let commands = doc.get("commands").and_then(Value::as_array).unwrap();
    let names: Vec<&str> =
        commands.iter().map(|c| c.get("name").and_then(Value::as_str).unwrap()).collect();
    assert_eq!(names, vec!["help", "version", "info", "generate", "repl"]);
    let generate = commands
        .iter()
        .find(|c| c.get("name").and_then(Value::as_str) == Some("generate"))
        .unwrap();
    let flags = generate.get("flags").and_then(Value::as_array).unwrap();
    assert!(flags.iter().any(|f| f.as_str() == Some("suffix")));
    let (code, out, _) = cli(&["--version"], "");
    assert_eq!((code, out.as_str()), (0, concat!("midman ", env!("CARGO_PKG_VERSION"), "\n")));
    let (_, out, _) = cli(&["version", "--json"], "");
    assert_eq!(json(&out).get("version").and_then(Value::as_str), Some(env!("CARGO_PKG_VERSION")));
}

#[test]
fn the_real_binary_has_the_same_exit_codes_and_streams() {
    let bin = env!("CARGO_BIN_EXE_midman");
    let flags = model_flags();
    let run = std::process::Command::new(bin)
        .args(["generate", "--prompt", "fn", "--max-new", "5"])
        .args(&flags)
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(0));
    assert!(String::from_utf8(run.stdout).unwrap().starts_with("fn"));
    assert!(String::from_utf8(run.stderr).unwrap().contains("generate: preset smoke"));
    let bad =
        std::process::Command::new(bin).args(["info", "--weights", "/no/such"]).output().unwrap();
    assert_eq!(bad.status.code(), Some(2));
    let missing = std::process::Command::new(bin)
        .args(["info", "--weights", "/no/such", "--tokenizer", "/no/such"])
        .output()
        .unwrap();
    assert_eq!(missing.status.code(), Some(3));
}
