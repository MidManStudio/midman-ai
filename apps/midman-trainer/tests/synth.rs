// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "tests/synth.rs"
// ============================================================================
//! The `synth` command run in-process on small corpora, and once as the real binary: the
//! mistakes it refuses, what a run writes and reports, that the same seed gives the same
//! files, and the exit codes when the checking fails or cannot run.

use midman_tools::json::{parse, Value};
use midman_trainer::families::FAMILIES;
use std::path::{Path, PathBuf};

fn trainer(args: &[&str]) -> (u8, String, String) {
    let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_trainer::run(&args, &mut out, &mut err);
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

/// A new empty directory for one test.
fn dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("midman-synth-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn synth(dir: &Path, extra: &[&str]) -> (u8, String, String) {
    let path = dir.display().to_string();
    let mut all = vec!["synth", "--out", path.as_str()];
    all.extend_from_slice(extra);
    trainer(&all)
}

fn json(text: &str) -> Value {
    parse(text.trim()).unwrap_or_else(|e| panic!("not JSON ({e:?}): {text}"))
}

fn count(value: &Value, key: &str) -> i64 {
    value.get(key).and_then(Value::as_i64).unwrap_or_else(|| panic!("no number {key} in {value:?}"))
}

fn set<'a>(report: &'a Value, name: &str) -> &'a Value {
    report
        .get("sets")
        .and_then(Value::as_array)
        .unwrap()
        .iter()
        .find(|s| s.get("name").and_then(Value::as_str) == Some(name))
        .unwrap_or_else(|| panic!("no set {name}"))
}

/// The text of every file a list names, in order.
fn files_of(list: &Path) -> Vec<String> {
    std::fs::read_to_string(list)
        .unwrap()
        .lines()
        .map(|path| std::fs::read_to_string(path).unwrap())
        .collect()
}

#[test]
fn the_flags_are_checked_and_each_mistake_is_named() {
    let d = dir("usage");
    let cases: [(Vec<&str>, &str); 9] = [
        (vec!["--mb", "0"], "--mb is 0, not from 0.01 to 2000"),
        (vec!["--mb", "5000"], "--mb is 5000"),
        (vec!["--held-mb", "0"], "--held-mb is 0, not from 0.01 to 200"),
        (vec!["--verify-percent", "101"], "--verify-percent is 101, not from 0 to 100"),
        (vec!["--request-percent", "101"], "--request-percent is 101, not from 0 to 100"),
        (vec!["--max-failure-percent", "101"], "--max-failure-percent is 101"),
        (vec!["--timeout", "0"], "--timeout is 0, not from 1 to 3600"),
        (vec!["--weights", "x"], "does not take --weights"),
        (vec!["--mb", "many"], "--mb"),
    ];
    for (extra, message) in cases {
        let (code, out, err) = synth(&d, &extra);
        assert_eq!((code, out.as_str()), (2, ""), "{extra:?}");
        assert!(err.contains(message), "{extra:?}: {err}");
    }
    let (code, _, err) = trainer(&["synth"]);
    assert_eq!(code, 2);
    assert!(err.contains("--out"), "{err}");
    // Nothing was made by a refused command.
    assert!(!d.exists());
}

#[test]
fn help_lists_the_command_and_its_flags() {
    let (code, out, _) = trainer(&["help"]);
    assert_eq!(code, 0);
    assert!(out.contains("synth          make the in-house training corpus"), "{out}");
    for flag in [
        "--out DIR",
        "--mb X",
        "--held-mb X",
        "--verify-percent N",
        "--request-percent N",
        "--max-failure-percent X",
    ] {
        assert!(out.contains(flag), "{flag}");
    }
    let (code, out, _) = trainer(&["help", "--json"]);
    assert_eq!(code, 0);
    assert!(out.contains("\"synth\""), "{out}");
}

#[test]
fn a_small_run_writes_three_sets_with_lists_and_reports_what_it_checked() {
    let d = dir("small");
    let (code, out, err) = synth(
        &d,
        &["--mb", "0.04", "--held-mb", "0.02", "--verify-percent", "100", "--seed", "3", "--json"],
    );
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    assert_eq!(out.lines().count(), 1);
    let report = json(&out);
    assert_eq!(report.get("command").and_then(Value::as_str), Some("synth"));
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(true));
    assert_eq!(count(&report, "seed"), 3);
    let mut files = 0;
    for (name, least) in [("train", 40_000), ("held-in", 20_000), ("held-out", 20_000)] {
        let s = set(&report, name);
        let n = count(s, "files");
        files += n;
        assert!(n > 0 && count(s, "bytes") >= least && count(s, "functions") >= n, "{name}: {s:?}");
        let list = d.join(format!("{name}.txt"));
        // The list of training files holds the conversations too, after the files of code.
        let chats = if name == "train" { count(&report, "chats") } else { 0 };
        assert_eq!(files_of(&list).len() as i64, n + chats);
        let first = std::fs::read_to_string(
            std::fs::read_to_string(&list).unwrap().lines().next().unwrap(),
        )
        .unwrap();
        assert!(first.starts_with("// ") || first.starts_with("/// "), "{first}");
    }
    assert_eq!(count(&report, "chat_percent"), 20);
    assert!(count(&report, "chats") > 0 && count(&report, "chat_bytes") >= 8_000);
    let listed = std::fs::read_to_string(d.join("train.txt")).unwrap();
    let talks: Vec<&str> = listed.lines().filter(|p| p.ends_with(".md")).collect();
    assert_eq!(talks.len() as i64, count(&report, "chats"));
    let bytes: usize = talks
        .iter()
        .map(|p| {
            let text = std::fs::read_to_string(p).unwrap();
            assert!(text.starts_with("<|user|>\n") && text.contains("<|assistant|>\n"), "{text}");
            text.len()
        })
        .sum();
    assert_eq!(bytes as i64, count(&report, "chat_bytes"));
    let verified = report.get("verified").unwrap();
    assert_eq!(count(verified, "percent"), 100);
    assert_eq!(count(verified, "checked"), files);
    assert_eq!(
        (count(verified, "failed"), count(verified, "compiles")),
        (0, count(verified, "batches"))
    );
    assert!(matches!(verified.get("first_error"), Some(Value::Null)));
    let families = report.get("families").and_then(Value::as_array).unwrap();
    assert_eq!(families.len(), FAMILIES.len());
    let made: i64 = families.iter().map(|f| count(f, "functions")).sum();
    assert_eq!(made, count(&report, "functions"));
    // A run that checked everything and found nothing removes its working files.
    assert!(!d.join("work").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn five_percent_of_the_files_are_checked_unless_the_flag_says_otherwise() {
    let d = dir("default");
    let (code, out, err) = synth(&d, &["--mb", "0.2", "--held-mb", "0.05", "--json"]);
    assert_eq!((code, err.as_str()), (0, ""), "{out}");
    let report = json(&out);
    let verified = report.get("verified").unwrap();
    assert_eq!(count(verified, "percent"), 5);
    let files: i64 =
        ["train", "held-in", "held-out"].iter().map(|n| count(set(&report, n), "files")).sum();
    let checked = count(verified, "checked");
    assert!(checked > 0 && checked * 10 < files, "{checked} of {files}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_text_report_names_the_sets_the_checking_and_the_progress() {
    let d = dir("text");
    let (code, out, err) =
        synth(&d, &["--mb", "0.02", "--held-mb", "0.01", "--verify-percent", "100", "--seed", "4"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.starts_with("synth: seed 4\n"), "{out}");
    for needle in [
        "  train ",
        "  held-in ",
        "  held-out ",
        "functions: ",
        "checked 100% of the files",
        "0 failed (0.00%)",
    ] {
        assert!(out.contains(needle), "{needle}: {out}");
    }
    assert!(err.contains("made ") && err.contains("checked "), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_share_of_requests_is_set_by_the_flag_and_the_reports_count_them() {
    let (a, b, c, e) = (dir("req-default"), dir("req-zero"), dir("req-all"), dir("req-text"));
    let base =
        ["--mb", "0.05", "--held-mb", "0.02", "--verify-percent", "100", "--seed", "4", "--json"];
    let run = |d: &Path, share: Option<&str>| {
        let mut args = base.to_vec();
        if let Some(share) = share {
            args.extend(["--request-percent", share]);
        }
        let (code, out, err) = synth(d, &args);
        assert_eq!(code, 0, "{err}");
        json(&out)
    };
    // The lines of the written files that ask for a function or give an example.
    let lines = |d: &Path, what: &str| -> usize {
        ["train", "held-in", "held-out"]
            .iter()
            .flat_map(|name| files_of(&d.join(format!("{name}.txt"))))
            .map(|text| text.lines().filter(|l| l.contains(what)).count())
            .sum()
    };
    let default = run(&a, None);
    assert_eq!(count(&default, "request_percent"), 40);
    let (asked, examples) = (count(&default, "asked"), count(&default, "examples"));
    assert!(asked > 0 && examples > 0, "{default:?}");
    assert_eq!(lines(&a, "// Write a function that ") as i64, asked);
    assert_eq!(lines(&a, "// For example, ") as i64, examples);

    let zero = run(&b, Some("0"));
    assert_eq!(count(&zero, "request_percent"), 0);
    assert_eq!((count(&zero, "asked"), count(&zero, "examples")), (0, 0));
    assert_eq!(lines(&b, "// Write a function that "), 0);
    assert_eq!(lines(&b, "// For example, "), 0);

    let all = run(&c, Some("100"));
    assert_eq!(count(&all, "request_percent"), 100);
    assert!(count(&all, "asked") > asked && count(&all, "examples") > examples);
    // Every file was compiled and its checks run, with the phrasings in the comments.
    for report in [&default, &zero, &all] {
        let verified = report.get("verified").unwrap();
        assert!(count(verified, "checked") > 0);
        assert_eq!(count(verified, "failed"), 0, "{report:?}");
    }

    let args = ["--mb", "0.03", "--held-mb", "0.01", "--verify-percent", "0", "--seed", "4"];
    let (code, _, err) = synth(&e, &args);
    assert_eq!(code, 0, "{err}");
    let (code, out, _) = synth(&dir("req-text-b"), &args);
    assert_eq!(code, 0);
    let mut as_json = args.to_vec();
    as_json.push("--json");
    let (code, out_json, err) = synth(&dir("req-text-c"), &as_json);
    assert_eq!(code, 0, "{err}");
    let report = json(&out_json);
    let line = format!(
        "phrasing: {} comments written as a request and {} with an example line (--request-percent 40)\n",
        count(&report, "asked"),
        count(&report, "examples")
    );
    assert!(out.contains(&line), "{line} not in {out}");
    for d in [a, b, c, e] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn the_same_seed_gives_the_same_files_and_another_seed_other_ones() {
    let (a, b, c) = (dir("same-a"), dir("same-b"), dir("same-c"));
    let args = |seed: &'static str| {
        ["--mb", "0.03", "--held-mb", "0.01", "--verify-percent", "0", "--seed", seed]
    };
    for (d, seed) in [(&a, "5"), (&b, "5"), (&c, "6")] {
        let (code, _, err) = synth(d, &args(seed));
        assert_eq!(code, 0, "{err}");
    }
    for name in ["train", "held-in", "held-out"] {
        let list = |d: &Path| d.join(format!("{name}.txt"));
        assert_eq!(files_of(&list(&a)), files_of(&list(&b)), "{name}");
    }
    assert_ne!(files_of(&a.join("train.txt")), files_of(&c.join("train.txt")));
    for d in [a, b, c] {
        let _ = std::fs::remove_dir_all(&d);
    }
}

#[test]
fn nothing_checked_means_nothing_needs_a_compiler() {
    let d = dir("unchecked");
    let (code, out, err) = synth(
        &d,
        &[
            "--mb",
            "0.02",
            "--held-mb",
            "0.01",
            "--verify-percent",
            "0",
            "--rustc",
            "/nonexistent/rustc",
            "--json",
        ],
    );
    assert_eq!((code, err.as_str()), (0, ""));
    let verified = json(&out);
    let verified = verified.get("verified").unwrap();
    assert_eq!(
        (count(verified, "checked"), count(verified, "batches"), count(verified, "compiles")),
        (0, 0, 0)
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn a_missing_compiler_is_an_environment_error() {
    let d = dir("missing");
    let (code, out, err) = synth(
        &d,
        &[
            "--mb",
            "0.02",
            "--held-mb",
            "0.01",
            "--verify-percent",
            "100",
            "--rustc",
            "/nonexistent/rustc",
        ],
    );
    assert_eq!((code, out.as_str()), (3, ""), "{err}");
    assert!(err.contains("cannot run /nonexistent/rustc"), "{err}");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn when_too_many_files_fail_the_run_fails_and_the_work_is_kept() {
    let d = dir("failing");
    let common = [
        "--mb",
        "0.02",
        "--held-mb",
        "0.01",
        "--verify-percent",
        "100",
        "--rustc",
        "/bin/false",
        "--json",
    ];
    let (code, out, _) = synth(&d, &common);
    assert_eq!(code, 1, "{out}");
    let report = json(&out);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
    let verified = report.get("verified").unwrap();
    assert!(count(verified, "failed") > 0);
    assert_eq!(count(verified, "failed"), count(verified, "checked"));
    // A file that failed is not written.
    for name in ["train", "held-in", "held-out"] {
        assert_eq!(count(set(&report, name), "files"), 0, "{name}");
    }
    assert!(d.join("work").exists());
    // The share allowed to fail is inclusive: all of them may fail if that is what is allowed.
    let mut tolerant = common.to_vec();
    tolerant.extend(["--max-failure-percent", "100"]);
    let (code, out, _) = synth(&d, &tolerant);
    assert_eq!(code, 0, "{out}");
    assert_eq!(json(&out).get("ok").and_then(Value::as_bool), Some(true));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_real_binary_makes_the_corpus() {
    let d = dir("binary");
    let path = d.display().to_string();
    let output = std::process::Command::new(env!("CARGO_BIN_EXE_midman-trainer"))
        .args([
            "synth",
            "--out",
            path.as_str(),
            "--mb",
            "0.02",
            "--held-mb",
            "0.01",
            "--verify-percent",
            "0",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(0), "{}", String::from_utf8_lossy(&output.stderr));
    let report = json(&String::from_utf8(output.stdout).unwrap());
    assert_eq!(report.get("command").and_then(Value::as_str), Some("synth"));
    assert!(
        d.join("train.txt").exists()
            && d.join("held-in.txt").exists()
            && d.join("held-out.txt").exists()
    );
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn conversations_can_be_turned_off_and_their_share_is_checked() {
    let d = dir("nochat");
    let (code, out, err) = synth(&d, &["--mb", "0.02", "--held-mb", "0.01", "--chat-percent", "0"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("chat: 0 conversations, 0.00 MB (--chat-percent 0)"), "{out}");
    assert!(!d.join("chat").exists());
    assert!(std::fs::read_to_string(d.join("train.txt"))
        .unwrap()
        .lines()
        .all(|p| p.ends_with(".rs")));
    let (code, _, err) = synth(&d, &["--chat-percent", "101"]);
    assert_eq!(code, 2);
    assert!(err.contains("--chat-percent is 101, not from 0 to 100"), "{err}");
}
