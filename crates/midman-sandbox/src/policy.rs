// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "policy.rs"
// ============================================================================
//! What a command may do: which programs, which network, which paths.

use crate::run::Spec;
use std::path::{Component, Path, PathBuf};

/// Whether a command may use the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Network {
    /// The command shares the host's network.
    Allowed,
    /// The command has a network of its own with only a loopback interface, so it can reach
    /// nothing. Only the [`Backend::Bubblewrap`] backend can do this.
    Denied,
}

/// How a command is run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Backend {
    /// A supervised child process: the environment is cleared, the working directory is a
    /// scratch directory, resource limits and a time limit apply, and the whole process group
    /// is killed at the end. **This is not an isolation boundary**: the command can read and
    /// write anything the user running it can. Use it for code that is trusted not to be
    /// hostile, on a machine that can be thrown away.
    Plain,
    /// The command runs inside `bwrap` (bubblewrap) with a minimal root: `/usr` read-only, a
    /// writable scratch directory at `/work`, nothing of the host's home, `/etc` or other
    /// files, a process namespace of its own, and no network unless allowed.
    Bubblewrap,
}

/// What commands may do.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Policy {
    /// The programs that may be run, matched against `Spec::program` exactly. Nothing is
    /// allowed when the list is empty.
    pub allowed_programs: Vec<String>,
    /// Whether the network may be used.
    pub network: Network,
    /// Host paths shown read-only inside a [`Backend::Bubblewrap`] sandbox at the same path
    /// (absolute; one that does not exist is skipped). Ignored by [`Backend::Plain`].
    pub read_only_paths: Vec<PathBuf>,
}

impl Policy {
    /// A policy that allows these programs, with no network and no extra paths.
    pub fn new(allowed_programs: &[&str]) -> Policy {
        Policy {
            allowed_programs: allowed_programs.iter().map(|p| (*p).to_string()).collect(),
            network: Network::Denied,
            read_only_paths: Vec::new(),
        }
    }
}

/// Why a command is refused, or `Ok` if the policy and the spec allow it.
///
/// Everything that reaches a command line, an environment or the file system is checked here,
/// before anything is created or started.
pub(crate) fn check(policy: &Policy, spec: &Spec) -> Result<(), String> {
    if spec.program.is_empty() || spec.program.contains('\0') {
        return Err("the program name is empty or contains a NUL byte".to_string());
    }
    if !policy.allowed_programs.iter().any(|p| p == &spec.program) {
        return Err(format!("program `{}` is not allowed", spec.program));
    }
    if let Some(bad) = spec.args.iter().find(|a| a.contains('\0')) {
        return Err(format!("an argument contains a NUL byte: {bad:?}"));
    }
    for (key, value) in &spec.env {
        if key.is_empty() || key.contains('=') || key.contains('\0') {
            return Err(format!("environment variable name {key:?} is not valid"));
        }
        if value.contains('\0') {
            return Err(format!("the value of {key} contains a NUL byte"));
        }
    }
    for (path, _) in &spec.files {
        check_relative_path(path)?;
    }
    for path in &policy.read_only_paths {
        if !path.is_absolute() || path.to_string_lossy().contains('\0') {
            return Err(format!("read-only path {} is not absolute", path.display()));
        }
    }
    Ok(())
}

/// A path for a file to create in the scratch directory: relative, no `..`, no NUL, not empty.
pub(crate) fn check_relative_path(path: &str) -> Result<(), String> {
    if path.is_empty() || path.contains('\0') {
        return Err(format!("file path {path:?} is empty or contains a NUL byte"));
    }
    let p = Path::new(path);
    if p.is_absolute() {
        return Err(format!("file path {path:?} is absolute"));
    }
    for component in p.components() {
        match component {
            Component::Normal(_) | Component::CurDir => {}
            _ => return Err(format!("file path {path:?} leaves the scratch directory")),
        }
    }
    if p.components().all(|c| matches!(c, Component::CurDir)) {
        return Err(format!("file path {path:?} names no file"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(program: &str) -> Spec {
        Spec::new(program, &[])
    }

    #[test]
    fn an_allowed_program_passes_and_others_do_not() {
        let policy = Policy::new(&["sh", "cat"]);
        assert!(check(&policy, &spec("sh")).is_ok());
        assert!(check(&policy, &spec("cat")).is_ok());
        let err = check(&policy, &spec("rm")).unwrap_err();
        assert!(err.contains("`rm` is not allowed"), "{err}");
        // Exact match only: neither a prefix, a path to it, nor a different case.
        for other in ["s", "shh", "/bin/sh", "./sh", "SH", " sh", "sh "] {
            assert!(check(&policy, &spec(other)).is_err(), "{other:?}");
        }
    }

    #[test]
    fn an_empty_list_allows_nothing() {
        assert!(check(&Policy::new(&[]), &spec("sh")).is_err());
    }

    #[test]
    fn a_program_given_by_path_is_allowed_only_when_listed_that_way() {
        let policy = Policy::new(&["/usr/bin/sh", "./built"]);
        assert!(check(&policy, &spec("/usr/bin/sh")).is_ok());
        assert!(check(&policy, &spec("./built")).is_ok());
        assert!(check(&policy, &spec("sh")).is_err());
    }

    #[test]
    fn the_empty_name_and_nul_are_refused_even_if_listed() {
        let policy = Policy::new(&["", "a\0b"]);
        assert!(check(&policy, &spec("")).is_err());
        assert!(check(&policy, &spec("a\0b")).is_err());
    }

    #[test]
    fn nul_in_an_argument_is_refused() {
        let policy = Policy::new(&["sh"]);
        let mut s = spec("sh");
        s.args = vec!["ok".into(), "a\0b".into()];
        assert!(check(&policy, &s).unwrap_err().contains("NUL"));
        s.args = vec!["any $(thing) `at` all; | & > < '\"".into()];
        assert!(check(&policy, &s).is_ok(), "shell characters are only text");
    }

    #[test]
    fn environment_names_and_values_are_checked() {
        let policy = Policy::new(&["sh"]);
        for (key, value, ok) in [
            ("GOOD", "v", true),
            ("A_B1", "", true),
            ("", "v", false),
            ("A=B", "v", false),
            ("A\0", "v", false),
            ("K", "v\0", false),
        ] {
            let mut s = spec("sh");
            s.env.insert(key.to_string(), value.to_string());
            assert_eq!(check(&policy, &s).is_ok(), ok, "{key:?}={value:?}");
        }
    }

    #[test]
    fn file_paths_must_stay_inside_the_scratch_directory() {
        for (path, ok) in [
            ("a.txt", true),
            ("dir/a.txt", true),
            ("./a.txt", true),
            ("a/./b", true),
            ("", false),
            (".", false),
            ("./.", false),
            ("/etc/passwd", false),
            ("../a", false),
            ("a/../../b", false),
            ("a/..", false),
            ("a\0b", false),
        ] {
            assert_eq!(check_relative_path(path).is_ok(), ok, "{path:?}");
        }
        let mut s = spec("sh");
        s.files.push(("../x".to_string(), Vec::new()));
        assert!(check(&Policy::new(&["sh"]), &s).is_err());
    }

    #[test]
    fn each_rule_for_file_paths_says_which_it_is() {
        // The checks overlap (an absolute path also has a root component), so a test of the
        // verdict alone would not notice one of them being gone; the reason does.
        for (path, reason) in [
            ("", "empty"),
            ("a\0b", "NUL"),
            ("/etc/passwd", "is absolute"),
            ("../a", "leaves the scratch directory"),
            ("a/../../b", "leaves the scratch directory"),
            (".", "names no file"),
            ("./.", "names no file"),
        ] {
            let err = check_relative_path(path).unwrap_err();
            assert!(err.contains(reason), "{path:?} gave {err:?}, not one that says {reason:?}");
        }
    }

    #[test]
    fn read_only_paths_must_be_absolute() {
        let mut policy = Policy::new(&["sh"]);
        policy.read_only_paths.push(PathBuf::from("relative/dir"));
        assert!(check(&policy, &spec("sh")).unwrap_err().contains("not absolute"));
        policy.read_only_paths = vec![PathBuf::from("/opt/tools")];
        assert!(check(&policy, &spec("sh")).is_ok());
    }

    #[test]
    fn the_default_policy_denies_the_network() {
        let policy = Policy::new(&["sh"]);
        assert_eq!(policy.network, Network::Denied);
        assert!(policy.read_only_paths.is_empty());
    }
}
