// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "tests/requests.rs"
// ============================================================================
//! The request suite through the judge and through the command line, run in-process on a small
//! random model (the Smoke shape) with a bytes-only vocabulary. A random model writes noise, so
//! what is checked is that the suite is correct (every example is true of its reference body)
//! and that the command line counts and reports the phrasings consistently.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_sandbox::Backend;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use midman_tools::json::{parse, Value};
use midman_trainer::judge::Judge;
use midman_trainer::requests::{requests, STYLES};
use midman_trainer::tasks::TASKS;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The files of the model, made once for all the tests of this process.
fn fixture() -> &'static (PathBuf, PathBuf, PathBuf) {
    static FILES: OnceLock<(PathBuf, PathBuf, PathBuf)> = OnceLock::new();
    FILES.get_or_init(|| {
        let dir =
            std::env::temp_dir().join(format!("midman-trainer-requests-{}", std::process::id()));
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
        (weights, tokens, dir)
    })
}

/// Runs the command line: the exit code, standard output, standard error.
fn trainer(args: &[String]) -> (u8, String, String) {
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_trainer::run(args, &mut out, &mut err);
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

/// The compile-rate command on the fixture model with these extra flags.
fn rate(extra: &[&str]) -> (u8, String, String) {
    let (weights, tokenizer, _) = fixture();
    let mut all = vec![
        "compile-rate".to_string(),
        "--weights".to_string(),
        weights.display().to_string(),
        "--tokenizer".to_string(),
        tokenizer.display().to_string(),
    ];
    all.extend(extra.iter().map(|a| (*a).to_string()));
    trainer(&all)
}

fn json(text: &str) -> Value {
    parse(text.trim()).unwrap_or_else(|e| panic!("not JSON ({e:?}): {text}"))
}

fn count(value: &Value, key: &str) -> i64 {
    value.get(key).and_then(Value::as_i64).unwrap_or_else(|| panic!("no number {key} in {value:?}"))
}

/// The call and the result stated by the example of a prompt of the `example` style.
fn example_of(prompt: &str) -> (&str, &str) {
    let line = prompt
        .lines()
        .nth(1)
        .and_then(|l| l.strip_prefix("// For example, "))
        .and_then(|l| l.strip_suffix('.'))
        .unwrap_or_else(|| panic!("no example in {prompt}"));
    line.split_once(" returns ").unwrap_or_else(|| panic!("no `returns` in {line}"))
}

#[test]
fn every_example_is_true_of_the_reference_body_of_its_function() {
    let judge = Judge::new(None, Backend::Bubblewrap, 60).expect("rustc, gcc and bubblewrap");
    assert!(judge.runs_tests());
    let mut seen = 0;
    for task in requests().iter().filter(|t| t.name.ends_with("/example")) {
        let (call, result) = example_of(task.prompt);
        // The test module of the task with one more test: the example.
        let module = task.test.strip_suffix("}\n").expect("a test module ends in a brace");
        let tests = format!("{module}\n    #[test]\n    fn example() {{\n        assert_eq!({call}, {result});\n    }}\n}}\n");
        let found = judge.judge(&task.source(task.reference), &tests).unwrap();
        assert!(
            found.compiled && found.passed == Some(true),
            "{}: `{call}` is not {result}: {found:?}",
            task.name
        );
        seen += 1;
    }
    assert_eq!(seen, 24);
}

#[test]
fn the_renamed_tests_still_tell_a_right_body_from_a_wrong_one() {
    let judge = Judge::new(None, Backend::Bubblewrap, 60).expect("rustc, gcc and bubblewrap");
    for style in ["neutral", "neutral-ask", "blind"] {
        let name = format!("add/{style}");
        let task = requests().iter().find(|t| t.name == name).unwrap();
        let right = judge.judge(&task.source(task.reference), task.test).unwrap();
        assert_eq!((right.compiled, right.passed), (true, Some(true)), "{name}: {right:?}");
        let wrong = judge.judge(&task.source("a - b\n}\n"), task.test).unwrap();
        assert_eq!((wrong.compiled, wrong.passed), (true, Some(false)), "{name}: {wrong:?}");
    }
}

#[test]
fn a_wrong_example_would_be_found_by_the_same_check() {
    let judge = Judge::new(None, Backend::Bubblewrap, 60).expect("rustc, gcc and bubblewrap");
    let task = requests().iter().find(|t| t.name == "add/example").unwrap();
    let module = task.test.strip_suffix("}\n").unwrap();
    let tests =
        format!("{module}\n    #[test]\n    fn example() {{\n        assert_eq!(add(2, 3), 6);\n    }}\n}}\n");
    let found = judge.judge(&task.source(task.reference), &tests).unwrap();
    assert!(found.compiled);
    assert_eq!(found.passed, Some(false));
}

#[test]
fn the_request_suite_is_run_and_reported_for_each_phrasing() {
    let (code, out, err) = rate(&[
        "--suite",
        "requests",
        "--samples",
        "1",
        "--max-new",
        "24",
        "--backend",
        "plain",
        "--json",
    ]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("suite").and_then(Value::as_str), Some("requests"));
    assert_eq!(count(&report, "samples"), 168);
    let tasks = report.get("tasks").and_then(Value::as_array).unwrap();
    assert_eq!(tasks.len(), 168);
    for (task, expected) in tasks.iter().zip(requests()) {
        assert_eq!(task.get("task").and_then(Value::as_str), Some(expected.name));
    }
    let styles = report.get("styles").and_then(Value::as_array).unwrap();
    let names: Vec<&str> =
        styles.iter().map(|s| s.get("style").and_then(Value::as_str).unwrap()).collect();
    assert_eq!(names, STYLES.map(|s| s.name()));
    for key in ["samples", "closed", "parsed", "compiled", "passed"] {
        assert_eq!(styles.iter().map(|s| count(s, key)).sum::<i64>(), count(&report, key), "{key}");
    }
    assert!(styles.iter().all(|s| count(s, "samples") == 24));
    assert_eq!(styles.len(), 7);
    // The first task is the first of the suite: seed + 1000 * task + sample is the same rule.
    let results = report.get("results").and_then(Value::as_array).unwrap();
    assert_eq!(results.len(), 168);
    assert_eq!(results[0].get("task").and_then(Value::as_str), Some("add/plain"));
    assert_eq!(results[95].get("task").and_then(Value::as_str), Some("repeat_text/example"));
    assert_eq!(results[96].get("task").and_then(Value::as_str), Some("add/neutral"));
    assert_eq!(results[167].get("task").and_then(Value::as_str), Some("repeat_text/blind"));
    // Sample 0 of task t has the seed 1 + 1000 t, so the old tasks have their old seeds.
    assert_eq!(count(&results[95], "seed"), 95_001);
}

#[test]
fn the_text_and_the_markdown_have_the_table_of_phrasings_and_the_json_of_the_default_does_not() {
    let (_, _, dir) = fixture();
    let markdown = dir.join("requests.md");
    let markdown_arg = markdown.display().to_string();
    let (code, out, err) = rate(&[
        "--suite",
        "requests",
        "--samples",
        "1",
        "--max-new",
        "8",
        "--backend",
        "plain",
        "--markdown",
        &markdown_arg,
    ]);
    // In text mode the progress goes to standard error: one line for each of the 168 samples.
    assert_eq!(code, 0, "{err}");
    assert_eq!(err.lines().count(), 168, "{err}");
    assert!(out.contains("samples 168 (168 tasks x 1)"), "{out}");
    assert!(out.contains("\nphrasing        n  closed  parsed  compiled  passed\n"), "{out}");
    for style in ["plain ", "doc ", "ask ", "example ", "neutral ", "neutral-ask ", "blind "] {
        assert!(out.lines().any(|l| l.starts_with(style)), "{style}: {out}");
    }
    let page = std::fs::read_to_string(&markdown).unwrap();
    assert!(page.contains("| phrasing | n | closed | parsed | compiled | passed |"), "{page}");
    assert!(page.contains("| example | 24 | "), "{page}");

    // The default suite is the basic tasks, as before: no table of phrasings.
    let (code, out, err) =
        rate(&["--samples", "1", "--max-new", "8", "--backend", "plain", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("suite").and_then(Value::as_str), Some("tasks"));
    assert!(report.get("styles").is_none());
    assert_eq!(count(&report, "samples"), TASKS.len() as i64);
}

#[test]
fn the_self_check_covers_every_prompt_of_the_suite() {
    let (code, out, err) =
        rate(&["--self-check", "--suite", "requests", "--backend", "plain", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("suite").and_then(Value::as_str), Some("requests"));
    let checks = report.get("checks").and_then(Value::as_array).unwrap();
    // A reference for each of the 168 prompts, a syntax error and a type error.
    assert_eq!(checks.len(), 168 + 2);
    assert_eq!(count(&report, "failed"), 0);
    let first = checks[0].get("name").and_then(Value::as_str).unwrap();
    assert_eq!(first, "reference of add/plain");
    let last_reference = checks[95].get("name").and_then(Value::as_str).unwrap();
    assert_eq!(last_reference, "reference of repeat_text/example");
    let renamed = checks[167].get("name").and_then(Value::as_str).unwrap();
    assert_eq!(renamed, "reference of repeat_text/blind");
}

#[test]
fn the_help_page_lists_the_suite_flag_with_its_two_suites() {
    let (code, out, err) = trainer(&["help".to_string()]);
    assert_eq!((code, err.as_str()), (0, ""));
    let line = out.lines().find(|l| l.contains("--suite NAME")).expect("the flag is listed");
    assert!(line.contains("tasks") && line.contains("requests"), "{line}");
    assert!(out.contains("plain, doc, ask, example"), "{out}");
    assert!(out.contains("called solve: neutral,"), "{out}");
    assert!(out.contains("neutral-ask, blind;"), "{out}");
}

#[test]
fn a_suite_that_does_not_exist_is_a_usage_error_and_the_flag_is_checked_for_the_command() {
    let (code, out, err) = rate(&["--suite", "everything"]);
    assert_eq!((code, out.as_str()), (2, ""));
    assert!(err.contains("`everything` is not a suite (tasks or requests)"), "{err}");
    let (code, _, err) =
        trainer(&["synth".to_string(), "--suite".to_string(), "tasks".to_string()]);
    assert_eq!(code, 2);
    assert!(err.contains("does not take --suite"), "{err}");
}
