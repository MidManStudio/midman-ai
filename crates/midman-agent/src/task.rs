// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-agent.md, section "task.rs"
// ============================================================================
//! What an agent is asked to do, and how the result is checked.

use midman_sandbox::{Finish, Spec};
use midman_tools::Env;

/// The largest file a check reads.
const MAX_CHECK_FILE: usize = 1 << 20;

/// One thing that has to be true of the workspace when the agent is done.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    /// A command line, run with `bash -c` in the workspace, exits with status 0.
    Shell(String),
    /// A file has exactly this text.
    FileEquals {
        /// The path, relative to the workspace.
        path: String,
        /// The text.
        content: String,
    },
    /// A file has this text somewhere in it.
    FileContains {
        /// The path, relative to the workspace.
        path: String,
        /// The text.
        text: String,
    },
    /// There is no file or directory at the path.
    Missing(String),
}

impl Check {
    /// What the check says, for a report.
    pub fn describe(&self) -> String {
        match self {
            Check::Shell(command) => format!("`{command}` exits with status 0"),
            Check::FileEquals { path, .. } => format!("`{path}` has exactly the expected text"),
            Check::FileContains { path, text } => format!("`{path}` contains {text:?}"),
            Check::Missing(path) => format!("`{path}` is not there"),
        }
    }
}

/// A task: what to ask, and what has to be true afterwards.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Task {
    /// A short name, for a log.
    pub name: String,
    /// What the model is asked.
    pub prompt: String,
    /// What is checked when the episode is over.
    pub checks: Vec<Check>,
}

/// The result of one check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckResult {
    /// What was checked ([`Check::describe`]).
    pub description: String,
    /// Whether it was true.
    pub passed: bool,
    /// Why not, or what the command printed; empty if it passed.
    pub detail: String,
}

/// The results of all the checks of a task.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Score {
    /// One result for each check, in order.
    pub results: Vec<CheckResult>,
}

impl Score {
    /// How many checks passed.
    pub fn passed(&self) -> usize {
        self.results.iter().filter(|r| r.passed).count()
    }

    /// How many checks there were.
    pub fn total(&self) -> usize {
        self.results.len()
    }

    /// Whether every check passed (and there was at least one).
    pub fn all_passed(&self) -> bool {
        !self.results.is_empty() && self.passed() == self.total()
    }

    /// The share of the checks that passed, from 0 to 1; 0 if there were none.
    pub fn reward(&self) -> f64 {
        if self.results.is_empty() {
            0.0
        } else {
            self.passed() as f64 / self.total() as f64
        }
    }
}

fn result(check: &Check, passed: bool, detail: impl Into<String>) -> CheckResult {
    CheckResult {
        description: check.describe(),
        passed,
        detail: if passed { String::new() } else { detail.into() },
    }
}

fn run_check(check: &Check, env: &Env<'_>) -> CheckResult {
    match check {
        Check::Shell(command) => {
            let spec = Spec::new("bash", &["-c", command]);
            match env.sandbox.run_in(&spec, env.workspace) {
                Ok(outcome) => {
                    let said = |bytes: &[u8]| String::from_utf8_lossy(bytes).trim().to_string();
                    match outcome.finish {
                        Finish::Exited(0) => result(check, true, ""),
                        Finish::Exited(code) => result(
                            check,
                            false,
                            format!(
                                "exit status {code}; {} {}",
                                said(&outcome.stdout),
                                said(&outcome.stderr)
                            ),
                        ),
                        other => result(
                            check,
                            false,
                            format!("the command did not end by itself: {other:?}"),
                        ),
                    }
                }
                Err(e) => result(check, false, format!("the command could not be run: {e}")),
            }
        }
        Check::FileEquals { path, content } => {
            match env.workspace.read_file(path, MAX_CHECK_FILE) {
                Ok(bytes) if bytes == content.as_bytes() => result(check, true, ""),
                Ok(bytes) => {
                    result(check, false, format!("it has {} bytes of other text", bytes.len()))
                }
                Err(e) => result(check, false, e.to_string()),
            }
        }
        Check::FileContains { path, text } => match env.workspace.read_file(path, MAX_CHECK_FILE) {
            Ok(bytes) if String::from_utf8_lossy(&bytes).contains(text.as_str()) => {
                result(check, true, "")
            }
            Ok(_) => result(check, false, "the text is not in it"),
            Err(e) => result(check, false, e.to_string()),
        },
        Check::Missing(path) => match env.workspace.kind(path) {
            Ok(None) => result(check, true, ""),
            Ok(Some(kind)) => result(check, false, format!("there is a {kind:?}")),
            Err(e) => result(check, false, e.to_string()),
        },
    }
}

/// Runs the checks, in order, in the workspace of `env`. A check that cannot be run has failed.
pub fn run_checks(checks: &[Check], env: &Env<'_>) -> Score {
    Score { results: checks.iter().map(|c| run_check(c, env)).collect() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(passed: bool) -> CheckResult {
        CheckResult { description: String::new(), passed, detail: String::new() }
    }

    #[test]
    fn the_reward_is_the_share_of_checks_that_passed() {
        let none = Score::default();
        assert_eq!(
            (none.passed(), none.total(), none.reward(), none.all_passed()),
            (0, 0, 0.0, false)
        );
        let s = Score { results: vec![r(true), r(false), r(true), r(true)] };
        assert_eq!((s.passed(), s.total()), (3, 4));
        assert!((s.reward() - 0.75).abs() < 1e-12);
        assert!(!s.all_passed());
        let all = Score { results: vec![r(true), r(true)] };
        assert!(all.all_passed() && (all.reward() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn each_check_says_what_it_wants() {
        assert_eq!(Check::Shell("make".into()).describe(), "`make` exits with status 0");
        assert_eq!(
            Check::FileEquals { path: "a".into(), content: "x".into() }.describe(),
            "`a` has exactly the expected text"
        );
        assert_eq!(
            Check::FileContains { path: "a".into(), text: "hi".into() }.describe(),
            "`a` contains \"hi\""
        );
        assert_eq!(Check::Missing("tmp".into()).describe(), "`tmp` is not there");
    }

    #[test]
    fn a_passing_result_has_no_detail_and_a_failing_one_keeps_it() {
        let c = Check::Missing("x".into());
        assert_eq!(result(&c, true, "ignored").detail, "");
        assert_eq!(result(&c, false, "why").detail, "why");
    }
}
