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
    for needle in
        ["probe", "--shapes", "--min-ms", "--skip-cpu", "mini_up", "square_4096", "Exit codes"]
    {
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
    assert_eq!(report.get("commands").and_then(Value::as_array).unwrap().len(), 3);

    let (code, out, _) = gpu(&["version"]);
    assert_eq!((code, out.as_str()), (0, "midman-gpu 0.0.1\n"));
    let report = json(&gpu(&["version", "--json"]).1);
    assert_eq!(report.get("version").and_then(Value::as_str), Some("0.0.1"));
}

#[test]
fn each_mistake_is_refused_with_exit_code_2_and_a_message() {
    let cases: [(&[&str], &str); 7] = [
        (&["frobnicate"], "unknown command `frobnicate`"),
        (&["probe", "stray"], "unexpected argument `stray`"),
        (&["probe", "--bogus"], "`probe` does not take --bogus"),
        (&["version", "--skip-cpu"], "`version` does not take --skip-cpu"),
        (&["probe", "--min-ms", "0"], "--min-ms is 0, not from 1 to 60000"),
        (&["probe", "--min-ms", "70000"], "--min-ms is 70000"),
        (&["probe", "--shapes", "mini_up,nothing"], "`nothing`"),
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
