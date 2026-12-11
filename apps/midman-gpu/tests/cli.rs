// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/cli.rs"
// ============================================================================
//! The command line, in-process and once as the real binary: help and version in text and
//! JSON, each usage mistake with its message and exit code 2, and the environment error (3)
//! that a build without the `cuda` feature, or a machine with no card, gives for `probe`.

use midman_tools::json::{parse, Value};

fn gpu(args: &[&str]) -> (u8, String, String) {
    let args: Vec<String> = args.iter().map(|a| (*a).to_string()).collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_gpu::run(&args, &mut out, &mut err);
    (code, String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap())
}

fn json(text: &str) -> Value {
    parse(text.trim()).unwrap_or_else(|e| panic!("not JSON ({e:?}): {text}"))
}

#[test]
fn help_and_version_are_text_or_one_line_of_json() {
    let (code, out, err) = gpu(&["help"]);
    assert_eq!((code, err.as_str()), (0, ""));
    assert!(out.starts_with("midman-gpu: what is a free GPU worth to MidMan?"), "{out}");
    for needle in [
        "probe",
        "--shapes",
        "--min-ms",
        "--skip-cpu",
        "mini_up",
        "square_4096",
        "Exit codes",
        "step flags:",
        "train flags",
        "--resume",
        "--eval-set NAME=DIR",
        "--minutes M",
        "--preset NAME",
        "--batch N",
        "--seq N",
        "--steps N",
        "--lr X",
        "--vocab N",
        "--seed N",
    ] {
        assert!(out.contains(needle), "{needle}");
    }
    assert_eq!(gpu(&[]).1, out);
    assert_eq!(gpu(&["--help"]).1, out);

    let (code, out, _) = gpu(&["help", "--json"]);
    assert_eq!(code, 0);
    assert_eq!(out.lines().count(), 1);
    let report = json(&out);
    assert_eq!(report.get("schema").and_then(Value::as_i64), Some(1));
    assert_eq!(report.get("command").and_then(Value::as_str), Some("help"));
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(true));
    let commands = report.get("commands").and_then(Value::as_array).unwrap();
    let names: Vec<&str> =
        commands.iter().filter_map(|c| c.get("name").and_then(Value::as_str)).collect();
    assert_eq!(names, ["probe", "step", "train", "help", "version"]);

    let (code, out, _) = gpu(&["version"]);
    assert_eq!((code, out.as_str()), (0, "midman-gpu 0.0.1\n"));
    let report = json(&gpu(&["version", "--json"]).1);
    assert_eq!(report.get("version").and_then(Value::as_str), Some("0.0.1"));
}

#[test]
fn each_mistake_is_refused_with_exit_code_2_and_a_message() {
    let cases: [(&[&str], &str); 17] = [
        (&["frobnicate"], "unknown command `frobnicate`"),
        (&["probe", "stray"], "unexpected argument `stray`"),
        (&["probe", "--bogus"], "`probe` does not take --bogus"),
        (&["version", "--skip-cpu"], "`version` does not take --skip-cpu"),
        (&["probe", "--min-ms", "0"], "--min-ms is 0, not from 1 to 60000"),
        (&["probe", "--min-ms", "70000"], "--min-ms is 70000"),
        (&["probe", "--shapes", "mini_up,nothing"], "`nothing`"),
        (&["step", "--shapes", "mini_up"], "`step` does not take --shapes"),
        (&["probe", "--steps", "3"], "`probe` does not take --steps"),
        (&["step", "--preset", "huge"], "--preset is `huge`"),
        (&["step", "--preset", "base"], "too big for the check"),
        (&["step", "--batch", "0"], "at least 1"),
        (&["step", "--steps", "x"], "--steps is `x`, not a number"),
        (&["step", "--lr", "0"], "learning rate"),
        (&["step", "--seq", "-4"], "--seq is `-4`"),
        (&["step", "stray"], "unexpected argument `stray`"),
        (&["step", "--seed"], "--seed needs a value"),
    ];
    for (args, message) in cases {
        let (code, out, err) = gpu(args);
        assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
        assert!(err.contains(message), "{args:?}: {err}");
    }
    // With --json the mistake is a document on the output, not text on the error stream.
    let (code, out, err) = gpu(&["probe", "--min-ms", "x", "--json"]);
    assert_eq!((code, err.as_str()), (2, ""));
    let report = json(&out);
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(false));
    let error = report.get("error").unwrap();
    assert_eq!(error.get("kind").and_then(Value::as_str), Some("usage"));
    assert!(error.get("message").and_then(Value::as_str).unwrap().contains("--min-ms"));
}

/// The flags of a valid `train` command, to which a test adds or from which it takes.
const TRAIN: [&str; 14] = [
    "train", "--shards", "d", "--out", "o", "--preset", "smoke", "--steps", "2", "--batch", "2",
    "--seq", "8", "--json",
];

fn train_without(flag: &str) -> Vec<&'static str> {
    let at = TRAIN.iter().position(|a| *a == flag).unwrap();
    // Without the --json at the end: these are text reports.
    TRAIN[..13]
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != at && *i != at + 1)
        .map(|(_, a)| *a)
        .collect()
}

#[test]
fn each_mistake_in_a_train_command_is_refused_with_its_message_before_any_device_is_asked() {
    let with = |extra: &[&'static str]| {
        let mut args: Vec<&str> = TRAIN.to_vec();
        args.pop(); // the --json: these are text reports
        args.extend(extra);
        args
    };
    let cases: Vec<(Vec<&str>, &str)> = vec![
        (vec!["train"], "--shards is required"),
        (train_without("--out"), "--out is required"),
        (train_without("--preset"), "--preset is required"),
        (train_without("--steps"), "--steps is required"),
        (train_without("--batch"), "--batch is required"),
        (train_without("--seq"), "--seq is required"),
        (with(&["--bogus", "1"]), "unknown argument `--bogus`"),
        (with(&["--minutes"]), "--minutes needs a value"),
        (with(&["--steps", "x"]), "`x` is not a number for --steps"),
        (with(&["--preset", "huge"]), "--preset"),
        (with(&["--anneal-steps", "3"]), "--anneal-steps needs --resume"),
        (with(&["--resume", "--anneal-steps", "0"]), "--anneal-steps must be above zero"),
        (with(&["--save-every", "0"]), "must be above zero"),
        (with(&["--eval-every", "0"]), "must be above zero"),
        (with(&["--log-every", "0"]), "must be above zero"),
        (with(&["--eval-set", "Bad=x"]), "`Bad` is not a name for --eval-set"),
        (with(&["--eval-set", "nodir"]), "`nodir` is not NAME=DIR for --eval-set"),
        (with(&["--eval-set", "a=x", "--eval-set", "a=y"]), "--eval-set `a` is given twice"),
    ];
    for (args, message) in cases {
        let (code, out, err) = gpu(&args);
        assert_eq!((code, out.as_str()), (2, ""), "{args:?}");
        assert!(err.contains(message), "{args:?}: {err}");
        assert!(err.contains("usage: midman-gpu train --shards DIR"), "{args:?}: {err}");
    }
    // With --json the mistake is a document on the output.
    let (code, out, err) = gpu(&["train", "--json"]);
    assert_eq!((code, err.as_str()), (2, ""));
    let error = json(&out);
    assert_eq!(error.get("command").and_then(Value::as_str), Some("train"));
    let error = error.get("error").unwrap();
    assert_eq!(error.get("kind").and_then(Value::as_str), Some("usage"));
    assert!(error.get("message").and_then(Value::as_str).unwrap().contains("--shards is required"));
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_build_without_cuda_says_so_for_train_after_checking_the_flags() {
    let (code, out, err) = gpu(&TRAIN[..13]);
    assert_eq!((code, out.as_str()), (3, ""));
    assert!(err.contains("built without the cuda feature"), "{err}");
    let (code, out, _) = gpu(&TRAIN);
    assert_eq!(code, 3);
    let error = json(&out);
    assert_eq!(error.get("command").and_then(Value::as_str), Some("train"));
    assert_eq!(
        error.get("error").unwrap().get("kind").and_then(Value::as_str),
        Some("environment")
    );
}

#[cfg(feature = "cuda")]
#[test]
fn train_without_a_card_gives_exit_code_3_and_with_one_fails_on_data_that_is_not_there() {
    let (code, _, err) = gpu(&TRAIN[..13]);
    assert!(code == 3 || code == 1, "exit {code}: {err}");
}

#[test]
fn the_limits_of_min_ms_are_inclusive() {
    // A usage error is 2; where there is no CUDA (or no card) the valid values reach the
    // environment error instead, 3, and where there is a card they run (0).
    for value in ["1", "60000"] {
        let (code, _, err) =
            gpu(&["probe", "--min-ms", value, "--shapes", "mini_attn", "--skip-cpu"]);
        assert!(code == 3 || code == 0, "--min-ms {value}: exit {code}: {err}");
    }
    for value in ["0.5", "60001"] {
        assert_eq!(gpu(&["probe", "--min-ms", value]).0, 2, "--min-ms {value}");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_build_without_cuda_says_so_for_step_too_after_checking_the_flags() {
    // Good flags: the environment is what is wrong.
    let (code, out, err) = gpu(&["step", "--preset", "smoke", "--steps", "1"]);
    assert_eq!((code, out.as_str()), (3, ""));
    assert!(err.contains("built without the cuda feature"), "{err}");
    // Bad flags are still a usage error, whether or not there is a card.
    assert_eq!(gpu(&["step", "--batch", "0"]).0, 2);
}

#[cfg(feature = "cuda")]
#[test]
fn step_without_a_card_gives_exit_code_3_and_with_one_runs_and_says_right_or_wrong() {
    let (code, out, err) =
        gpu(&["step", "--preset", "smoke", "--batch", "2", "--seq", "8", "--steps", "2"]);
    assert!(code == 3 || code == 0 || code == 1, "exit {code}: {err}");
    if code == 0 {
        assert!(out.contains("result: right"), "{out}");
    }
}

#[cfg(not(feature = "cuda"))]
#[test]
fn a_build_without_cuda_says_so_with_exit_code_3() {
    let (code, out, err) = gpu(&["probe"]);
    assert_eq!((code, out.as_str()), (3, ""));
    assert!(
        err.contains("built without the cuda feature") && err.contains("--features cuda"),
        "{err}"
    );
    let (code, out, _) = gpu(&["probe", "--json", "--shapes", "mini_up"]);
    assert_eq!(code, 3);
    let error = json(&out);
    assert_eq!(
        error.get("error").unwrap().get("kind").and_then(Value::as_str),
        Some("environment")
    );
}

#[cfg(feature = "cuda")]
#[test]
fn a_machine_with_no_card_gives_exit_code_3_or_runs_the_probe() {
    // Where there is no NVIDIA driver this is an environment error; where there is one the
    // probe runs (and exits 0, or 1 if a kernel were wrong). Nothing else is acceptable.
    let (code, _, err) = gpu(&["probe", "--min-ms", "1", "--shapes", "mini_attn", "--skip-cpu"]);
    assert!(code == 3 || code == 0, "exit {code}: {err}");
}

#[test]
fn the_real_binary_exits_with_the_code_of_the_run() {
    let exe = env!("CARGO_BIN_EXE_midman-gpu");
    let out = std::process::Command::new(exe).arg("version").output().unwrap();
    assert_eq!(out.status.code(), Some(0));
    assert_eq!(String::from_utf8_lossy(&out.stdout), "midman-gpu 0.0.1\n");
    let out = std::process::Command::new(exe).arg("nonsense").output().unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown command"));
}
