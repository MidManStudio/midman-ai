// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "tests/compile_rate.rs"
// ============================================================================
//! The command line run in-process on a small random model (the Smoke shape) with a
//! bytes-only vocabulary, and once as the real binary. A random model writes noise, so what is
//! checked is that everything runs, counts and reports consistently; what the checking is worth
//! is checked by `--self-check` and by the judge's own tests.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, Tokenizer};
use midman_tools::json::{parse, Value};
use midman_trainer::tasks::TASKS;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::OnceLock;

/// The files of the model, made once for all the tests of this process.
fn fixture() -> &'static (PathBuf, PathBuf, PathBuf) {
    static FILES: OnceLock<(PathBuf, PathBuf, PathBuf)> = OnceLock::new();
    FILES.get_or_init(|| {
        let dir = std::env::temp_dir().join(format!("midman-trainer-test-{}", std::process::id()));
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

fn model_flags() -> Vec<String> {
    let (weights, tokenizer, _) = fixture();
    vec![
        "--weights".to_string(),
        weights.display().to_string(),
        "--tokenizer".to_string(),
        tokenizer.display().to_string(),
    ]
}

/// Runs the command line: the exit code, standard output, standard error.
fn trainer(args: &[&str]) -> (u8, String, String) {
    let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_trainer::run(&args, &mut out, &mut err);
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

/// The compile-rate command on the fixture model with these extra flags.
fn rate(extra: &[&str]) -> (u8, String, String) {
    let mut all = vec!["compile-rate"];
    let flags = model_flags();
    all.extend(flags.iter().map(String::as_str));
    all.extend_from_slice(extra);
    trainer(&all)
}

fn json(text: &str) -> Value {
    parse(text.trim()).unwrap_or_else(|e| panic!("not JSON ({e:?}): {text}"))
}

fn count(value: &Value, key: &str) -> i64 {
    value.get(key).and_then(Value::as_i64).unwrap_or_else(|| panic!("no number {key} in {value:?}"))
}

#[test]
fn a_run_counts_every_sample_and_the_counts_are_consistent() {
    let (code, out, err) =
        rate(&["--samples", "2", "--max-new", "24", "--backend", "plain", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(out.lines().count(), 1, "one document on one line");
    let report = json(&out);
    assert_eq!(report.get("schema").and_then(Value::as_i64), Some(1));
    assert_eq!(report.get("command").and_then(Value::as_str), Some("compile-rate"));
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(report.get("backend").and_then(Value::as_str), Some("plain"));
    assert_eq!(report.get("tests_run").and_then(Value::as_bool), Some(false));
    let model = report.get("model").unwrap();
    assert_eq!(model.get("preset").and_then(Value::as_str), Some("smoke"));
    assert!(count(model, "parameters") > 0);
    let settings = report.get("settings").unwrap();
    assert_eq!(
        (count(settings, "samples"), count(settings, "max_new"), count(settings, "seed")),
        (2, 24, 1)
    );
    // What was not given is the default.
    assert_eq!(count(settings, "top_k"), 40);
    assert!((settings.get("temperature").and_then(Value::as_f64).unwrap() - 0.8).abs() < 1e-6);
    assert!((settings.get("top_p").and_then(Value::as_f64).unwrap() - 0.95).abs() < 1e-6);

    let n = (TASKS.len() * 2) as i64;
    assert_eq!(count(&report, "samples"), n);
    let (closed, parsed, compiled, passed) = (
        count(&report, "closed"),
        count(&report, "parsed"),
        count(&report, "compiled"),
        count(&report, "passed"),
    );
    // Each step is a subset of the one before it, and no tests were run.
    assert!(n >= closed && closed >= parsed && parsed >= compiled, "{report:?}");
    assert_eq!(passed, 0);
    // Every sample either closed or stopped for one of three reasons.
    let stopped =
        count(&report, "ended_early") + count(&report, "hit_limit") + count(&report, "window_full");
    assert_eq!(closed + stopped, n, "{report:?}");
    assert_eq!(settings.get("no_end").and_then(Value::as_bool), Some(false));
    let tasks = report.get("tasks").and_then(Value::as_array).unwrap();
    assert_eq!(tasks.len(), TASKS.len());
    assert_eq!(tasks.iter().map(|t| count(t, "samples")).sum::<i64>(), n);
    assert_eq!(tasks.iter().map(|t| count(t, "closed")).sum::<i64>(), closed);
    for (task, expected) in tasks.iter().zip(&TASKS) {
        assert_eq!(task.get("task").and_then(Value::as_str), Some(expected.name));
    }
    let results = report.get("results").and_then(Value::as_array).unwrap();
    assert_eq!(results.len() as i64, n);
    assert_eq!(
        results.iter().filter(|r| r.get("closed").and_then(Value::as_bool) == Some(true)).count()
            as i64,
        closed
    );
    for result in results {
        // A sample that did not close has no verdicts and says why.
        if result.get("closed").and_then(Value::as_bool) == Some(false) {
            assert_eq!(result.get("parsed").and_then(Value::as_bool), Some(false));
            assert!(result
                .get("first_error")
                .and_then(Value::as_str)
                .unwrap()
                .contains("did not close"));
        }
        assert_eq!(result.get("passed"), Some(&Value::Null));
    }
    let rate = report.get("closed_rate").and_then(Value::as_f64).unwrap();
    assert!((rate - closed as f64 / n as f64).abs() < 1e-12);
}

#[test]
fn no_end_keeps_the_model_from_ending_the_text_so_samples_close_or_hit_the_limit() {
    let (code, out, err) =
        rate(&["--samples", "2", "--max-new", "24", "--backend", "plain", "--no-end", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("settings").unwrap().get("no_end").and_then(Value::as_bool), Some(true));
    let n = (TASKS.len() * 2) as i64;
    assert_eq!(count(&report, "samples"), n);
    // The model cannot end the text, so every sample that did not close ran into a limit.
    assert_eq!(count(&report, "ended_early"), 0);
    assert_eq!(
        count(&report, "closed") + count(&report, "hit_limit") + count(&report, "window_full"),
        n
    );
    for result in report.get("results").and_then(Value::as_array).unwrap() {
        let finish = result.get("finish").and_then(Value::as_str).unwrap();
        assert!(["closed", "max_tokens", "context_full"].contains(&finish), "{finish}");
    }
    // The text report says so too.
    let (code, out, _) =
        rate(&["--samples", "1", "--max-new", "12", "--backend", "plain", "--no-end"]);
    assert_eq!(code, 0);
    assert!(out.contains("end of text not allowed"), "{out}");
}

/// The body of every sample, by task: what the tab-separated table holds in its last column.
fn bodies_by_task(tsv: &str) -> Vec<(String, Vec<String>)> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    for line in tsv.lines().skip(1) {
        let fields: Vec<&str> = line.split('\t').collect();
        let (task, body) = (fields[0].to_string(), fields[fields.len() - 1].to_string());
        match out.iter_mut().find(|(name, _)| *name == task) {
            Some((_, list)) => list.push(body),
            None => out.push((task, vec![body])),
        }
    }
    out
}

#[test]
fn temperature_zero_is_greedy_so_the_samples_of_a_task_are_the_same_text() {
    let dir = &fixture().2;
    let (zero, hot) = (dir.join("zero.tsv"), dir.join("hot.tsv"));
    let (z, h) = (zero.display().to_string(), hot.display().to_string());
    let common = ["--samples", "3", "--max-new", "30", "--backend", "plain", "--tsv"];
    let mut args = common.to_vec();
    args.extend([z.as_str(), "--temperature", "0"]);
    let (code, _, err) = rate(&args);
    assert_eq!(code, 0, "{err}");
    let mut args = common.to_vec();
    args.push(h.as_str());
    let (code, _, _) = rate(&args);
    assert_eq!(code, 0);
    let greedy = bodies_by_task(&std::fs::read_to_string(&zero).unwrap());
    assert_eq!(greedy.len(), TASKS.len());
    for (task, list) in &greedy {
        assert_eq!(list.len(), 3, "{task}");
        assert!(list.iter().all(|b| b == &list[0]), "{task}: {list:?}");
    }
    // Control: at the default temperature the same model writes different texts for a task,
    // so the equality above is not what any model gives.
    let sampled = bodies_by_task(&std::fs::read_to_string(&hot).unwrap());
    assert!(sampled.iter().any(|(_, list)| list.iter().any(|b| b != &list[0])));
}

#[test]
fn the_same_seed_gives_the_same_report_and_another_seed_another_text() {
    let args = ["--samples", "1", "--max-new", "30", "--backend", "plain", "--json"];
    let (_, first, _) = rate(&args);
    let (_, second, _) = rate(&args);
    assert_eq!(first, second);
    let dir = &fixture().2;
    let (tsv_a, tsv_b) = (dir.join("a.tsv"), dir.join("b.tsv"));
    let a = tsv_a.display().to_string();
    let b = tsv_b.display().to_string();
    rate(&["--samples", "1", "--max-new", "30", "--backend", "plain", "--tsv", &a]);
    rate(&["--samples", "1", "--max-new", "30", "--backend", "plain", "--seed", "99", "--tsv", &b]);
    let (a, b) =
        (std::fs::read_to_string(&tsv_a).unwrap(), std::fs::read_to_string(&tsv_b).unwrap());
    assert_ne!(a, b);
}

#[test]
fn the_table_and_the_markdown_are_written_and_the_text_report_goes_to_standard_output() {
    let dir = &fixture().2;
    let (tsv, md) = (dir.join("run.tsv"), dir.join("run.md"));
    let (code, out, err) = rate(&[
        "--samples",
        "2",
        "--max-new",
        "16",
        "--backend",
        "plain",
        "--tsv",
        &tsv.display().to_string(),
        "--markdown",
        &md.display().to_string(),
    ]);
    assert_eq!(code, 0, "{err}");
    assert!(out.starts_with("smoke ("), "{out}");
    assert!(
        out.contains("closed") && out.contains("compiled") && out.contains("syntax errors in"),
        "{out}"
    );
    assert!(out.contains("task            n  closed"), "{out}");
    // Progress goes to standard error, one line for each sample.
    assert_eq!(err.lines().count(), TASKS.len() * 2, "{err}");
    assert!(
        err.lines().all(|l| l.contains("new tokens, closed") && l.contains(", finish ")),
        "{err}"
    );
    let table = std::fs::read_to_string(&tsv).unwrap();
    assert_eq!(table.lines().count(), TASKS.len() * 2 + 1);
    // The seeds are the first seed plus 1000 for each task plus the number of the sample.
    let seeds: Vec<&str> = table.lines().skip(1).map(|l| l.split('\t').nth(2).unwrap()).collect();
    assert_eq!(&seeds[..4], ["1", "2", "1001", "1002"]);
    // Each sample is written with its own seed: for some task the two bodies differ.
    let bodies: Vec<&str> = table.lines().skip(1).map(|l| l.split('\t').nth(10).unwrap()).collect();
    assert!(
        bodies.chunks(2).any(|pair| pair[0] != pair[1]),
        "every task wrote the same body twice: the samples share a seed"
    );
    assert!(table.starts_with("task\tsample\tseed\t"));
    assert!(table.lines().skip(1).all(|l| l.split('\t').count() == 11));
    let markdown = std::fs::read_to_string(&md).unwrap();
    assert!(
        markdown.contains("| compiled |") && markdown.contains("| task | n | closed |"),
        "{markdown}"
    );
    assert!(markdown.contains("Tests were not run"));
}

#[test]
fn the_default_backend_runs_the_tests_where_the_sandbox_works() {
    let (code, out, err) = rate(&["--samples", "1", "--max-new", "16", "--json"]);
    if code == 3 {
        // No bubblewrap or no linker here: said as an environment error, not a wrong answer.
        let report = json(&out);
        assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
        eprintln!("skipped: {out}");
        return;
    }
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("backend").and_then(Value::as_str), Some("bubblewrap"));
    assert_eq!(report.get("tests_run").and_then(Value::as_bool), Some(true));
    assert_eq!(count(&report, "samples"), TASKS.len() as i64);
}

#[test]
fn the_self_check_passes_on_the_plain_backend_and_reports_every_check() {
    let (code, out, err) =
        trainer(&["compile-rate", "--self-check", "--backend", "plain", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(report.get("tests_run").and_then(Value::as_bool), Some(false));
    assert_eq!(count(&report, "failed"), 0);
    let checks = report.get("checks").and_then(Value::as_array).unwrap();
    assert_eq!(checks.len(), TASKS.len() + 2);
    assert!(
        checks.iter().all(|c| c.get("ok").and_then(Value::as_bool) == Some(true)),
        "{checks:?}"
    );
    let (code, out, _) = trainer(&["compile-rate", "--self-check", "--backend", "plain"]);
    assert_eq!(code, 0);
    assert!(out.contains("ok    reference of add"), "{out}");
    assert!(out.contains("14 of 14 checks passed (tests are not run with this backend)"), "{out}");
}

#[test]
fn a_compiler_that_is_not_there_is_an_environment_error_in_both_forms() {
    let (code, _, err) = trainer(&[
        "compile-rate",
        "--self-check",
        "--rustc",
        "/no/such/rustc",
        "--backend",
        "plain",
    ]);
    assert_eq!(code, 3);
    assert!(err.contains("midman-trainer compile-rate:") && err.contains("cannot run"), "{err}");
    let (code, out, err) = trainer(&[
        "compile-rate",
        "--self-check",
        "--rustc",
        "/no/such/rustc",
        "--backend",
        "plain",
        "--json",
    ]);
    assert_eq!((code, err.as_str()), (3, ""));
    let report = json(&out);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(
        report.get("error").unwrap().get("kind").and_then(Value::as_str),
        Some("environment")
    );
}

/// A "compiler" that says yes to everything: `--print sysroot` gives the directory it is in.
fn yes_compiler() -> String {
    use std::os::unix::fs::PermissionsExt;
    let dir = fixture().2.join("fake-sysroot");
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    let script = dir.join("bin").join("rustc");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--print\" ]; then echo '{}'; fi\nexit 0\n",
            dir.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    script.display().to_string()
}

#[test]
fn a_checker_that_is_wrong_is_reported_as_failed_with_exit_1() {
    // A compiler that accepts everything cannot tell a syntax error from a good text.
    let rustc = yes_compiler();
    let (code, out, err) =
        trainer(&["compile-rate", "--self-check", "--backend", "plain", "--rustc", &rustc]);
    assert_eq!((code, err.as_str()), (1, ""), "{out}");
    assert!(out.contains("FAIL  a syntax error does not parse"), "{out}");
    assert!(out.contains("FAIL  a type error parses and does not compile"), "{out}");
    assert!(out.contains("12 of 14 checks passed"), "{out}");
    let (code, out, _) = trainer(&[
        "compile-rate",
        "--self-check",
        "--backend",
        "plain",
        "--rustc",
        &rustc,
        "--json",
    ]);
    assert_eq!(code, 1);
    let report = json(&out);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
    assert_eq!(count(&report, "failed"), 2);
}

#[test]
fn usage_mistakes_exit_2_and_say_what_is_wrong() {
    for (args, want) in [
        (vec!["compile-rate"], "--weights is needed"),
        (vec!["compile-rate", "--weights", "w"], "--tokenizer is needed"),
        (vec!["compile-rate", "--self-check", "--samples", "0"], "--samples is 0"),
        (vec!["compile-rate", "--self-check", "--samples", "1000"], "--samples is 1000"),
        (vec!["compile-rate", "--self-check", "--max-new", "0"], "--max-new is 0"),
        (vec!["compile-rate", "--self-check", "--max-new", "5000"], "--max-new is 5000"),
        (vec!["compile-rate", "--self-check", "--temperature", "-1"], "--temperature is -1"),
        (vec!["compile-rate", "--self-check", "--top-k", "0"], "--top-k is 0"),
        (vec!["compile-rate", "--self-check", "--top-p", "1.5"], "--top-p is 1.5"),
        (vec!["compile-rate", "--self-check", "--timeout", "0"], "--timeout is 0"),
        (vec!["compile-rate", "--bogus", "1"], "does not take --bogus"),
        (vec!["nonsense"], "unknown command"),
        (vec![], "no command"),
    ] {
        let (code, out, err) = trainer(&args);
        assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
        assert!(err.contains(want), "{args:?}: {err}");
    }
    // The same mistake with --json is one document on standard output and nothing on standard error.
    let (code, out, err) = trainer(&["compile-rate", "--samples", "x", "--json"]);
    assert_eq!((code, err.as_str()), (2, ""));
    assert_eq!(json(&out).get("error").unwrap().get("kind").and_then(Value::as_str), Some("usage"));
}

#[test]
fn files_that_are_missing_or_not_a_model_are_told_apart() {
    let (code, _, err) = trainer(&[
        "compile-rate",
        "--weights",
        "/no/such/w",
        "--tokenizer",
        "/no/such/t",
        "--backend",
        "plain",
    ]);
    assert_eq!(code, 3);
    assert!(err.contains("cannot read the weights /no/such/w"), "{err}");
    let dir = &fixture().2;
    let junk = dir.join("junk.safetensors");
    std::fs::write(&junk, b"not a model").unwrap();
    let tokenizer = fixture().1.display().to_string();
    let (code, _, err) = trainer(&[
        "compile-rate",
        "--weights",
        &junk.display().to_string(),
        "--tokenizer",
        &tokenizer,
        "--backend",
        "plain",
    ]);
    assert_eq!(code, 1);
    assert!(err.contains("cannot load the model"), "{err}");
}

#[test]
fn help_and_version_are_text_or_json() {
    let (code, out, _) = trainer(&["help"]);
    assert_eq!(code, 0);
    assert!(
        out.contains("compile-rate") && out.contains("--self-check") && out.contains("Exit codes"),
        "{out}"
    );
    let (_, out, _) = trainer(&["help", "--json"]);
    let commands = json(&out).get("commands").and_then(Value::as_array).unwrap().len();
    assert_eq!(commands, 4);
    let (_, out, _) = trainer(&["--version"]);
    assert_eq!(out, format!("midman-trainer {}\n", env!("CARGO_PKG_VERSION")));
    let (_, out, _) = trainer(&["version", "--json"]);
    assert_eq!(json(&out).get("version").and_then(Value::as_str), Some(env!("CARGO_PKG_VERSION")));
}

#[test]
fn the_real_binary_has_the_same_exit_codes() {
    let bin = env!("CARGO_BIN_EXE_midman-trainer");
    let run = |args: &[&str]| std::process::Command::new(bin).args(args).output().unwrap();
    let done = run(&["version"]);
    assert_eq!(done.status.code(), Some(0));
    assert!(String::from_utf8_lossy(&done.stdout).starts_with("midman-trainer "));
    assert_eq!(run(&["compile-rate", "--samples", "x"]).status.code(), Some(2));
    assert_eq!(
        run(&["compile-rate", "--weights", "/no/such", "--tokenizer", "/no/such"]).status.code(),
        Some(3)
    );
    let check = run(&["compile-rate", "--self-check", "--backend", "plain", "--json"]);
    assert_eq!(check.status.code(), Some(0), "{}", String::from_utf8_lossy(&check.stderr));
    let model = model_flags();
    let mut args =
        vec!["compile-rate", "--samples", "1", "--max-new", "12", "--backend", "plain", "--json"];
    args.extend(model.iter().map(String::as_str));
    let done = run(&args);
    assert_eq!(done.status.code(), Some(0), "{}", String::from_utf8_lossy(&done.stderr));
    assert_eq!(
        count(&json(&String::from_utf8(done.stdout).unwrap()), "samples"),
        TASKS.len() as i64
    );
}
