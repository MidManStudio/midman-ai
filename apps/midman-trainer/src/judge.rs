// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "judge.rs"
// ============================================================================
//! Compiles and tests Rust text in the sandbox and reads what `rustc` says.
//!
//! A text is judged in up to three steps: does it parse, does it compile (as a library crate,
//! stopping after type checking), and, if it compiles, does the unit test of its task pass. The
//! test is built and run only with the bubblewrap backend: the plain backend is not an
//! isolation boundary, and a test runs the model's code.

use midman_sandbox::{Backend, Finish, Limits, Network, Policy, Sandbox, Spec};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;

use crate::tasks::{Task, TASKS};

/// The longest first error kept for a report.
const FIRST_ERROR_LIMIT: usize = 160;

/// Messages `rustc` gives without an error code that come after parsing, so they do not mean
/// the text is not Rust. Anything else without a code is taken as a syntax error.
const LATER_STAGE: [&str; 4] = [
    "cannot find macro",
    "cannot find attribute",
    "cannot find derive macro",
    "format argument must be a string literal",
];

/// One error from `rustc`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    /// The error code (`E0425`), if `rustc` gave one.
    pub code: Option<String>,
    /// The message.
    pub message: String,
}

/// What was found out about one text.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Judgement {
    /// No syntax error was reported (see [`parsed`]).
    pub parsed: bool,
    /// `rustc` accepted it.
    pub compiled: bool,
    /// The unit test passed; `None` if the test was not run.
    pub passed: Option<bool>,
    /// The error codes `rustc` gave, sorted, each once.
    pub codes: Vec<String>,
    /// The first error, on one line, cut short; empty if there was none.
    pub first_error: String,
}

/// The errors in the output of `rustc --error-format=short`, one for each line that has one.
pub fn diagnostics(stderr: &str) -> Vec<Diagnostic> {
    let mut found = Vec::new();
    for line in stderr.lines() {
        let rest = match line.find(": error") {
            Some(at) => &line[at + 2..],
            None if line.starts_with("error") => line,
            None => continue,
        };
        let after = &rest["error".len()..];
        let (code, message) = if let Some(inner) = after.strip_prefix('[') {
            match inner.split_once("]: ") {
                Some((code, message)) => (Some(code.to_string()), message),
                None => continue,
            }
        } else if let Some(message) = after.strip_prefix(": ") {
            (None, message)
        } else {
            continue;
        };
        if message.starts_with("aborting due to")
            || message.starts_with("could not compile")
            || message.starts_with("For more information")
        {
            continue;
        }
        found.push(Diagnostic { code, message: message.trim().to_string() });
    }
    found
}

/// Whether the errors leave open that the text parsed: none is a syntax error. An error without
/// a code is taken for a syntax error unless it is one of a short list of later-stage messages.
/// This is a reading of `rustc`'s words, not a parser, and is tested against its real output.
pub fn parsed(errors: &[Diagnostic]) -> bool {
    !errors
        .iter()
        .any(|d| d.code.is_none() && !LATER_STAGE.iter().any(|p| d.message.starts_with(p)))
}

/// The first line of a message, cut to a length a report can hold.
fn one_line(text: &str) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    line.chars().take(FIRST_ERROR_LIMIT).collect()
}

/// Judges Rust text with `rustc` inside a sandbox.
#[derive(Debug)]
pub struct Judge {
    sandbox: Sandbox,
    rustc: String,
    /// The linker the unit tests are built with; present exactly when tests are run.
    linker: Option<String>,
}

/// The real path of the `cc` on the search path. A link such as `/usr/bin/cc` often points
/// through `/etc/alternatives`, which the sandbox does not have, so the compiler is told the
/// file itself.
fn find_linker() -> Option<String> {
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join("cc");
        if candidate.is_file() {
            if let Ok(real) = std::fs::canonicalize(&candidate) {
                return Some(real.display().to_string());
            }
        }
    }
    None
}

impl Judge {
    /// A judge using this `rustc` (the one on the path if `None`) and backend, with this many
    /// seconds for each command.
    ///
    /// # Errors
    ///
    /// Returns what is wrong with the environment: no `rustc`, or a sandbox that cannot work.
    pub fn new(rustc: Option<&str>, backend: Backend, wall_seconds: u64) -> Result<Judge, String> {
        let command = rustc.unwrap_or("rustc");
        let output = Command::new(command).args(["--print", "sysroot"]).output().map_err(|e| {
            format!("cannot run `{command} --print sysroot`: {e} (is Rust installed?)")
        })?;
        if !output.status.success() {
            return Err(format!(
                "`{command} --print sysroot` failed: {}",
                String::from_utf8_lossy(&output.stderr).trim()
            ));
        }
        let sysroot = String::from_utf8_lossy(&output.stdout).trim().to_string();
        // The compiler itself, not a launcher for it: the sandbox can then see only the
        // toolchain's own directory.
        let compiler = PathBuf::from(&sysroot).join("bin").join("rustc");
        if !compiler.is_file() {
            return Err(format!("there is no compiler at {}", compiler.display()));
        }
        let compiler = compiler.display().to_string();
        let mut policy = Policy::new(&[compiler.as_str(), "/bin/sh"]);
        policy.network = match backend {
            Backend::Bubblewrap => Network::Denied,
            Backend::Plain => Network::Allowed,
        };
        policy.read_only_paths = vec![PathBuf::from(&sysroot)];
        let limits = Limits {
            wall_time: Duration::from_secs(wall_seconds),
            cpu_seconds: Some(wall_seconds),
            memory_bytes: Some(8 << 30),
            file_bytes: Some(512 << 20),
            open_files: Some(512),
            tmp_bytes: Some(256 << 20),
            max_output_bytes: 256 * 1024,
        };
        let linker = match backend {
            Backend::Bubblewrap => Some(find_linker().ok_or_else(|| {
                "no C linker (`cc`) on the path: rustc needs one to build the unit tests; install gcc, or use --backend plain to compile only".to_string()
            })?),
            Backend::Plain => None,
        };
        let sandbox = Sandbox::new(policy, limits, backend)
            .map_err(|e| format!("cannot start the sandbox: {e}"))?;
        Ok(Judge { sandbox, rustc: compiler, linker })
    }

    /// Whether the unit tests are run (only with the bubblewrap backend).
    pub fn runs_tests(&self) -> bool {
        self.linker.is_some()
    }

    /// The backend of the sandbox.
    pub fn backend(&self) -> Backend {
        self.sandbox.backend()
    }

    /// Judges `source`; if it compiles and tests are run, builds it with `tests` after it and
    /// runs them.
    ///
    /// # Errors
    ///
    /// Returns an error if the sandbox cannot run `rustc` at all (the machine is not as
    /// expected), not if the text is bad.
    pub fn judge(&self, source: &str, tests: &str) -> Result<Judgement, String> {
        let mut spec = Spec::new(
            &self.rustc,
            &[
                "--edition",
                "2021",
                "--crate-type",
                "lib",
                "--emit=metadata",
                "-A",
                "warnings",
                "--error-format=short",
                "-o",
                "out.rmeta",
                "sample.rs",
            ],
        );
        spec.files = vec![("sample.rs".to_string(), source.as_bytes().to_vec())];
        let outcome = self.sandbox.run(&spec).map_err(|e| format!("the sandbox failed: {e}"))?;
        if let Finish::Denied(reason) = &outcome.finish {
            return Err(format!("the sandbox refused rustc: {reason}"));
        }
        let stderr = outcome.stderr_text();
        let errors = diagnostics(&stderr);
        let mut judgement = Judgement::default();
        let mut codes: Vec<String> = errors.iter().filter_map(|d| d.code.clone()).collect();
        codes.sort();
        codes.dedup();
        judgement.codes = codes;
        match &outcome.finish {
            Finish::Exited(_) => {
                judgement.parsed = parsed(&errors);
                judgement.compiled = outcome.success();
                judgement.first_error = match errors.first() {
                    Some(first) => one_line(&first.message),
                    None if outcome.success() => String::new(),
                    None => one_line(&stderr),
                };
            }
            other => {
                judgement.first_error = format!("rustc did not finish: {other:?}");
            }
        }
        if let (true, Some(linker)) = (judgement.compiled, &self.linker) {
            let mut spec = Spec::new(
                "/bin/sh",
                &[
                    "-c",
                    "\"$1\" --edition 2021 --test -A warnings --error-format=short -C linker=\"$2\" -o checks sample.rs && ./checks",
                    "sh",
                    &self.rustc,
                    linker,
                ],
            );
            spec.files = vec![("sample.rs".to_string(), format!("{source}{tests}").into_bytes())];
            let outcome =
                self.sandbox.run(&spec).map_err(|e| format!("the sandbox failed: {e}"))?;
            if let Finish::Denied(reason) = &outcome.finish {
                return Err(format!("the sandbox refused the test run: {reason}"));
            }
            judgement.passed = Some(outcome.success());
            if !outcome.success() {
                judgement.first_error = match &outcome.finish {
                    Finish::Exited(_) => {
                        let stderr = outcome.stderr_text();
                        let line = one_line(&stderr);
                        if line.is_empty() {
                            format!("the test run failed: {:?}", outcome.finish)
                        } else {
                            format!("the test run failed: {line}")
                        }
                    }
                    other => format!("the test run did not finish: {other:?}"),
                };
            }
        }
        Ok(judgement)
    }
}

/// One check of the checking.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Check {
    /// What was checked.
    pub name: String,
    /// Whether it came out as it should.
    pub ok: bool,
    /// What was seen, for the report.
    pub detail: String,
}

/// Runs texts whose verdict is known through the judge: every task's reference body must
/// compile and (when tests run) pass; text with a syntax error must not parse; text with a type
/// error must parse and not compile; a body that compiles and is wrong must fail its test. A
/// rate of zero from a model means nothing unless these hold.
///
/// # Errors
///
/// Returns an error if the sandbox cannot run `rustc`.
pub fn self_check(judge: &Judge) -> Result<Vec<Check>, String> {
    self_check_tasks(judge, &TASKS)
}

/// [`self_check`] for the tasks of another suite: the reference of every one of `tasks`, then
/// the checks of the judge itself, which use the first task (so the first task must be a
/// function of two parameters named `a` and `b`, like `add`).
///
/// # Errors
///
/// Returns an error if the sandbox cannot run `rustc`, or if `tasks` is empty.
pub fn self_check_tasks(judge: &Judge, tasks: &[Task]) -> Result<Vec<Check>, String> {
    let mut checks = Vec::new();
    for task in tasks {
        let found = judge.judge(&task.source(task.reference), task.test)?;
        let ok = found.parsed && found.compiled && found.passed.unwrap_or(true);
        checks.push(Check {
            name: format!("reference of {}", task.name),
            ok,
            detail: format!(
                "parsed {} compiled {} passed {:?} {}",
                found.parsed, found.compiled, found.passed, found.first_error
            ),
        });
    }
    let task = tasks.first().ok_or("there are no tasks to check")?;
    let syntax = judge.judge(&task.source("a + + ;\n}\n"), task.test)?;
    checks.push(Check {
        name: "a syntax error does not parse".to_string(),
        ok: !syntax.parsed && !syntax.compiled && syntax.passed.is_none(),
        detail: format!(
            "parsed {} compiled {} {}",
            syntax.parsed, syntax.compiled, syntax.first_error
        ),
    });
    let typed = judge.judge(&task.source("a + \"text\"\n}\n"), task.test)?;
    checks.push(Check {
        name: "a type error parses and does not compile".to_string(),
        ok: typed.parsed && !typed.compiled && typed.passed.is_none() && !typed.codes.is_empty(),
        detail: format!(
            "parsed {} compiled {} codes {:?}",
            typed.parsed, typed.compiled, typed.codes
        ),
    });
    if judge.runs_tests() {
        let wrong = judge.judge(&task.source("a - b\n}\n"), task.test)?;
        checks.push(Check {
            name: "a wrong body compiles and fails its test".to_string(),
            ok: wrong.compiled && wrong.passed == Some(false),
            detail: format!("compiled {} passed {:?}", wrong.compiled, wrong.passed),
        });
        let endless = judge.judge(&task.source("loop {}\n}\n"), task.test)?;
        checks.push(Check {
            name: "a body that never ends fails its test".to_string(),
            ok: endless.compiled && endless.passed == Some(false),
            detail: format!("compiled {} passed {:?}", endless.compiled, endless.passed),
        });
    }
    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn diag(code: Option<&str>, message: &str) -> Diagnostic {
        Diagnostic { code: code.map(str::to_string), message: message.to_string() }
    }

    #[test]
    fn short_format_errors_are_read_with_and_without_codes() {
        let text = "sample.rs:3:5: error[E0425]: cannot find value `x` in this scope\n\
                    sample.rs:4:1: error: expected one of `;`, `}`, found `fn`\n\
                    error: aborting due to 2 previous errors\n\
                    For more information about this error, try `rustc --explain E0425`.\n";
        assert_eq!(
            diagnostics(text),
            vec![
                diag(Some("E0425"), "cannot find value `x` in this scope"),
                diag(None, "expected one of `;`, `}`, found `fn`"),
            ]
        );
    }

    #[test]
    fn lines_that_are_not_errors_are_skipped() {
        let text = "warning: unused variable: `x`\nsample.rs:1:1: warning: unused\nnote: a note\n\
                    error[E0425 broken\nerrors are fun\n\n";
        assert_eq!(diagnostics(text), Vec::new());
        assert_eq!(diagnostics(""), Vec::new());
    }

    #[test]
    fn an_error_line_without_a_file_prefix_is_read_too() {
        assert_eq!(
            diagnostics("error: expected item, found `}`\n"),
            vec![diag(None, "expected item, found `}`")]
        );
        assert_eq!(
            diagnostics("error[E0601]: `main` function not found\n"),
            vec![diag(Some("E0601"), "`main` function not found")]
        );
    }

    #[test]
    fn an_error_without_a_code_is_a_syntax_error_except_the_later_stage_ones() {
        assert!(parsed(&[]));
        assert!(parsed(&[diag(Some("E0308"), "mismatched types")]));
        assert!(!parsed(&[diag(None, "expected item, found `}`")]));
        assert!(!parsed(&[
            diag(Some("E0308"), "mismatched types"),
            diag(None, "unexpected token")
        ]));
        for later in LATER_STAGE {
            assert!(parsed(&[diag(None, &format!("{later} `x` in this scope"))]), "{later}");
        }
    }

    #[test]
    fn the_first_error_is_one_short_line() {
        assert_eq!(one_line("first\nsecond"), "first");
        assert_eq!(one_line(""), "");
        let long = "x".repeat(500);
        assert_eq!(one_line(&long).len(), FIRST_ERROR_LIMIT);
    }

    /// A judge on this machine's `rustc` with the given backend, or None if it cannot be had
    /// (no `rustc`, or no bubblewrap that works here).
    fn judge(backend: Backend) -> Option<Judge> {
        Judge::new(None, backend, 60).ok()
    }

    #[test]
    fn rustcs_own_words_are_read_the_way_the_rules_expect() {
        let Some(judge) = judge(Backend::Plain) else {
            eprintln!("no rustc here: skipped");
            return;
        };
        let task = &TASKS[0];
        let good = judge.judge(&task.source(task.reference), task.test).unwrap();
        assert!(good.parsed && good.compiled, "{good:?}");
        assert!(good.codes.is_empty() && good.first_error.is_empty());
        assert_eq!(good.passed, None, "the plain backend does not run tests");

        let typed = judge.judge(&task.source("a + \"x\"\n}\n"), "").unwrap();
        assert!(typed.parsed && !typed.compiled, "{typed:?}");
        assert!(
            typed.codes.contains(&"E0277".to_string())
                || typed.codes.contains(&"E0308".to_string()),
            "{typed:?}"
        );
        assert!(!typed.first_error.is_empty());

        let missing = judge.judge(&task.source("c + 1\n}\n"), "").unwrap();
        assert!(missing.parsed && !missing.compiled);
        assert_eq!(missing.codes, vec!["E0425".to_string()]);

        for (name, body) in [
            ("an operator with nothing after it", "a + + ;\n}\n"),
            ("an unclosed block", "if a {\n}\n"),
            ("a stray token", "a $ b\n}\n"),
            ("a missing delimiter", "(a + b\n}\n"),
        ] {
            let found = judge.judge(&task.source(body), "").unwrap();
            assert!(!found.parsed && !found.compiled, "{name}: {found:?}");
        }
        // A macro that does not exist is found after parsing.
        let later = judge.judge(&task.source("nosuchmacro!(a)\n}\n"), "").unwrap();
        assert!(later.parsed && !later.compiled, "{later:?}");
    }

    #[test]
    fn the_references_pass_and_wrong_bodies_fail_their_tests_with_bubblewrap() {
        let Some(judge) = judge(Backend::Bubblewrap) else {
            eprintln!("no working bubblewrap here: skipped");
            return;
        };
        assert!(judge.runs_tests());
        for task in &TASKS {
            let found = judge.judge(&task.source(task.reference), task.test).unwrap();
            assert_eq!(
                (found.parsed, found.compiled, found.passed),
                (true, true, Some(true)),
                "{}: {found:?}",
                task.name
            );
        }
        let task = &TASKS[0];
        let wrong = judge.judge(&task.source("a - b\n}\n"), task.test).unwrap();
        assert_eq!((wrong.compiled, wrong.passed), (true, Some(false)));
        assert!(wrong.first_error.starts_with("the test run failed"), "{wrong:?}");
        assert!(good_has_no_error(&judge));
        let endless = Judge::new(None, Backend::Bubblewrap, 8).unwrap();
        let hung = endless.judge(&task.source("loop {}\n}\n"), task.test).unwrap();
        assert_eq!((hung.compiled, hung.passed), (true, Some(false)));
    }

    #[test]
    fn a_text_that_compiles_but_breaks_the_test_build_does_not_pass_and_says_why() {
        let Some(judge) = judge(Backend::Bubblewrap) else {
            eprintln!("no working bubblewrap here: skipped");
            return;
        };
        let task = &TASKS[0];
        // Built without `cfg(test)` this is a library; with the test module added after it,
        // the name `tests` is defined twice.
        let source = task.source("a + b\n}\n#[cfg(test)]\nmod tests {}\n");
        let found = judge.judge(&source, task.test).unwrap();
        assert!(found.parsed && found.compiled, "{found:?}");
        assert_eq!(found.passed, Some(false));
        assert!(found.first_error.contains("E0428"), "{found:?}");
        assert!(found.first_error.starts_with("the test run failed: "), "{found:?}");
    }

    /// A reference body leaves no error text behind.
    fn good_has_no_error(judge: &Judge) -> bool {
        let task = &TASKS[0];
        judge.judge(&task.source(task.reference), task.test).unwrap().first_error.is_empty()
    }

    #[test]
    fn the_self_check_passes_on_a_machine_that_works() {
        for backend in [Backend::Plain, Backend::Bubblewrap] {
            let Some(judge) = judge(backend) else {
                continue;
            };
            let checks = self_check(&judge).unwrap();
            let expected = TASKS.len() + 2 + if judge.runs_tests() { 2 } else { 0 };
            assert_eq!(checks.len(), expected);
            for check in &checks {
                assert!(check.ok, "{}: {}", check.name, check.detail);
            }
        }
    }

    #[test]
    fn the_self_check_of_a_list_of_tasks_checks_each_of_them_and_an_empty_list_is_an_error() {
        let Some(judge) = judge(Backend::Plain) else {
            eprintln!("no rustc here: skipped");
            return;
        };
        // `square` first: the checks of the judge use the first task, whose parameter is `x`,
        // so the `a` of the text with a type error is not found (E0425, not E0277).
        let two = [TASKS[3], TASKS[0]];
        let checks = self_check_tasks(&judge, &two).unwrap();
        let names: Vec<&str> = checks.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "reference of square",
                "reference of add",
                "a syntax error does not parse",
                "a type error parses and does not compile"
            ]
        );
        assert!(checks.iter().all(|c| c.ok), "{checks:?}");
        assert!(checks[3].detail.contains("E0425"), "{:?}", checks[3]);
        let err = self_check_tasks(&judge, &[]).unwrap_err();
        assert!(err.contains("no tasks"), "{err}");
    }

    #[test]
    fn a_missing_compiler_is_an_environment_error() {
        let err = Judge::new(Some("/no/such/rustc"), Backend::Plain, 10).unwrap_err();
        assert!(err.contains("cannot run"), "{err}");
    }
}
