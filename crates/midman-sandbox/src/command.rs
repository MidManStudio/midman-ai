// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "command.rs"
// ============================================================================
//! The command lines of the two backends and the environment a command sees. Pure functions:
//! nothing here starts a process, so every line of it is tested without one.

use crate::limits::Limits;
use crate::policy::{Backend, Network, Policy};
use crate::run::Spec;
use std::collections::BTreeMap;
use std::path::Path;

/// Where the two helper programs are. The defaults are the Debian and Ubuntu places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tools {
    pub(crate) prlimit: String,
    pub(crate) bwrap: String,
}

impl Default for Tools {
    fn default() -> Tools {
        Tools { prlimit: "/usr/bin/prlimit".to_string(), bwrap: "/usr/bin/bwrap".to_string() }
    }
}

/// The `PATH` a command gets unless the spec sets one.
pub(crate) const DEFAULT_PATH: &str = "/usr/local/bin:/usr/bin:/bin";

/// Where the scratch directory is inside a bubblewrap sandbox.
pub(crate) const WORK_DIR: &str = "/work";

/// The environment of the command, and nothing else: `PATH`, `HOME` and `TMPDIR` (the scratch
/// directory, or `/work` and `/tmp` inside bubblewrap), then the spec's own variables, which
/// win. Nothing is taken from the environment of the supervisor, so a token in it cannot reach
/// the command.
pub(crate) fn effective_env(
    spec: &Spec,
    backend: Backend,
    scratch: &Path,
) -> BTreeMap<String, String> {
    let mut env = BTreeMap::new();
    env.insert("PATH".to_string(), DEFAULT_PATH.to_string());
    match backend {
        Backend::Plain => {
            let dir = scratch.to_string_lossy().into_owned();
            env.insert("HOME".to_string(), dir.clone());
            env.insert("TMPDIR".to_string(), dir);
        }
        Backend::Bubblewrap => {
            env.insert("HOME".to_string(), WORK_DIR.to_string());
            env.insert("TMPDIR".to_string(), "/tmp".to_string());
        }
    }
    for (key, value) in &spec.env {
        env.insert(key.clone(), value.clone());
    }
    env
}

/// `prlimit <limits> -- <program> <args>`: what runs the command with its limits. The program
/// and the arguments are separate words, never part of a script, so no character in them
/// means anything to a shell (there is none).
fn limited(tools: &Tools, limits: &Limits, spec: &Spec) -> Vec<String> {
    let mut words = vec![tools.prlimit.clone()];
    words.extend(limits.prlimit_args());
    words.push("--".to_string());
    words.push(spec.program.clone());
    words.extend(spec.args.iter().cloned());
    words
}

/// The program and arguments that run the command with the plain backend.
pub(crate) fn plain_command(tools: &Tools, limits: &Limits, spec: &Spec) -> (String, Vec<String>) {
    let mut words = limited(tools, limits, spec);
    let program = words.remove(0);
    (program, words)
}

/// The program and arguments that run the command inside bubblewrap.
///
/// The root is empty except for what is listed: `/usr` read-only (and `/bin`, `/sbin`, `/lib`
/// and `/lib64` as links into it), `/proc`, `/dev`, a private `/tmp`, the policy's read-only
/// paths, and the scratch directory writable at `/work`. Everything of the host that is not
/// listed is not there. All namespaces are new; the network is shared only when the policy
/// allows it. All capabilities are dropped, and the environment is the given one alone. The
/// order matters: a mount made later covers what an earlier one put at the same place, so
/// `/tmp` comes before the read-only paths, and the root is made read-only last.
pub(crate) fn bwrap_command(
    tools: &Tools,
    policy: &Policy,
    limits: &Limits,
    spec: &Spec,
    scratch: &Path,
    env: &BTreeMap<String, String>,
) -> (String, Vec<String>) {
    let mut args: Vec<String> = Vec::new();
    let mut add = |words: &[&str]| args.extend(words.iter().map(|w| (*w).to_string()));
    add(&["--unshare-all"]);
    if policy.network == Network::Allowed {
        add(&["--share-net"]);
    }
    add(&["--die-with-parent", "--new-session", "--cap-drop", "ALL"]);
    add(&["--ro-bind", "/usr", "/usr"]);
    add(&["--symlink", "usr/bin", "/bin"]);
    add(&["--symlink", "usr/sbin", "/sbin"]);
    add(&["--symlink", "usr/lib", "/lib"]);
    add(&["--symlink", "usr/lib64", "/lib64"]);
    add(&["--proc", "/proc", "--dev", "/dev"]);
    if let Some(bytes) = limits.tmp_bytes {
        add(&["--size", &bytes.to_string()]);
    }
    add(&["--tmpfs", "/tmp"]);
    // After /tmp: a path under /tmp that came before it would be hidden by it.
    for path in &policy.read_only_paths {
        let text = path.to_string_lossy().into_owned();
        add(&["--ro-bind-try", &text, &text]);
    }
    let scratch_text = scratch.to_string_lossy().into_owned();
    add(&["--dir", WORK_DIR, "--bind", &scratch_text, WORK_DIR, "--chdir", WORK_DIR]);
    // The root is a tmpfs that bubblewrap makes; with every mount in place it is made
    // read-only, so the only places to write are /work and /tmp.
    add(&["--remount-ro", "/"]);
    add(&["--clearenv"]);
    for (key, value) in env {
        add(&["--setenv", key, value]);
    }
    add(&["--"]);
    args.extend(limited(tools, limits, spec));
    (tools.bwrap.clone(), args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn spec() -> Spec {
        Spec::new("cat", &["a b", "$(id)", "--help"])
    }

    fn tools() -> Tools {
        Tools { prlimit: "/p/prlimit".to_string(), bwrap: "/p/bwrap".to_string() }
    }

    fn limits() -> Limits {
        Limits {
            cpu_seconds: Some(3),
            memory_bytes: None,
            file_bytes: Some(100),
            open_files: None,
            ..Limits::default()
        }
    }

    #[test]
    fn the_environment_has_three_defaults_and_nothing_inherited() {
        let env = effective_env(&spec(), Backend::Plain, Path::new("/s/scratch"));
        let keys: Vec<&str> = env.keys().map(String::as_str).collect();
        assert_eq!(keys, vec!["HOME", "PATH", "TMPDIR"]);
        assert_eq!(env["PATH"], "/usr/local/bin:/usr/bin:/bin");
        assert_eq!(env["HOME"], "/s/scratch");
        assert_eq!(env["TMPDIR"], "/s/scratch");
    }

    #[test]
    fn inside_bubblewrap_home_and_tmp_are_the_sandbox_paths() {
        let env = effective_env(&spec(), Backend::Bubblewrap, Path::new("/s/scratch"));
        assert_eq!(env["HOME"], "/work");
        assert_eq!(env["TMPDIR"], "/tmp");
    }

    #[test]
    fn the_specs_variables_win_over_the_defaults() {
        let mut s = spec();
        s.env.insert("PATH".to_string(), "/custom".to_string());
        s.env.insert("EXTRA".to_string(), "1".to_string());
        let env = effective_env(&s, Backend::Plain, Path::new("/x"));
        assert_eq!(env["PATH"], "/custom");
        assert_eq!(env["EXTRA"], "1");
        assert_eq!(env.len(), 4);
    }

    #[test]
    fn the_plain_command_is_prlimit_then_the_program_with_its_arguments_as_separate_words() {
        let (program, args) = plain_command(&tools(), &limits(), &spec());
        assert_eq!(program, "/p/prlimit");
        assert_eq!(
            args,
            vec!["--core=0", "--cpu=3", "--fsize=100", "--", "cat", "a b", "$(id)", "--help"]
        );
    }

    #[test]
    fn a_program_that_looks_like_an_option_stays_after_the_separator() {
        let (_, args) = plain_command(&tools(), &limits(), &Spec::new("--as=1", &[]));
        let separator = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(args[separator + 1], "--as=1");
        assert_eq!(args.iter().filter(|a| a.starts_with("--as")).count(), 1);
    }

    fn bwrap(policy: &Policy) -> Vec<String> {
        let env = effective_env(&spec(), Backend::Bubblewrap, Path::new("/host/scratch"));
        let (program, args) =
            bwrap_command(&tools(), policy, &limits(), &spec(), Path::new("/host/scratch"), &env);
        assert_eq!(program, "/p/bwrap");
        args
    }

    fn has_run(args: &[String], run: &[&str]) -> bool {
        args.windows(run.len()).any(|w| w.iter().map(String::as_str).eq(run.iter().copied()))
    }

    #[test]
    fn bubblewrap_gets_a_minimal_root_and_every_namespace() {
        let args = bwrap(&Policy::new(&["cat"]));
        assert_eq!(args[0], "--unshare-all");
        for run in [
            &["--die-with-parent"][..],
            &["--new-session"],
            &["--cap-drop", "ALL"],
            &["--ro-bind", "/usr", "/usr"],
            &["--symlink", "usr/bin", "/bin"],
            &["--symlink", "usr/lib64", "/lib64"],
            &["--proc", "/proc"],
            &["--dev", "/dev"],
            &["--size", "67108864", "--tmpfs", "/tmp"],
            &["--dir", "/work"],
            &["--bind", "/host/scratch", "/work"],
            &["--chdir", "/work"],
            &["--remount-ro", "/"],
            &["--clearenv"],
        ] {
            assert!(has_run(&args, run), "missing {run:?} in {args:?}");
        }
        // Nothing else of the host is bound: the only binds are /usr read-only and the scratch.
        let binds: Vec<&String> =
            args.iter().filter(|a| a.ends_with("bind") || a.as_str() == "--bind").collect();
        assert_eq!(binds.len(), 2, "{args:?}");
        assert!(!args.iter().any(|a| a == "--share-net" || a == "--ro-bind-try"));
        // The host's root is never bound: no bind has "/" as its source.
        assert!(
            !has_run(&args, &["--ro-bind", "/", "/"]) && !has_run(&args, &["--bind", "/", "/"])
        );
    }

    #[test]
    fn the_size_of_tmp_is_set_before_it_is_made_and_left_out_when_unlimited() {
        let policy = Policy::new(&["cat"]);
        let env = effective_env(&spec(), Backend::Bubblewrap, Path::new("/host/scratch"));
        let small = Limits { tmp_bytes: Some(4096), ..limits() };
        let (_, args) =
            bwrap_command(&tools(), &policy, &small, &spec(), Path::new("/host/scratch"), &env);
        assert!(has_run(&args, &["--size", "4096", "--tmpfs", "/tmp"]));
        let free = Limits { tmp_bytes: None, ..limits() };
        let (_, args) =
            bwrap_command(&tools(), &policy, &free, &spec(), Path::new("/host/scratch"), &env);
        assert!(!args.iter().any(|a| a == "--size"));
        assert!(has_run(&args, &["--tmpfs", "/tmp"]));
    }

    #[test]
    fn the_mounts_come_in_an_order_in_which_none_covers_another() {
        let mut policy = Policy::new(&["cat"]);
        policy.read_only_paths = vec![PathBuf::from("/tmp/shared")];
        let args = bwrap(&policy);
        let at =
            |word: &str| args.iter().position(|a| a == word).unwrap_or_else(|| panic!("no {word}"));
        let tmpfs = at("--tmpfs");
        let read_only = at("--ro-bind-try");
        let scratch = args.iter().position(|a| a == "/host/scratch").unwrap();
        let remount = at("--remount-ro");
        let clearenv = at("--clearenv");
        // /tmp first (it would hide a path under /tmp bound before it), the scratch directory
        // after, the root read-only after every mount, and the environment last.
        assert!(
            tmpfs < read_only && read_only < scratch && scratch < remount && remount < clearenv
        );
    }

    #[test]
    fn the_network_is_shared_only_when_allowed_and_after_unshare_all() {
        let denied = bwrap(&Policy::new(&["cat"]));
        assert!(!denied.iter().any(|a| a == "--share-net"));
        let mut allowed = Policy::new(&["cat"]);
        allowed.network = Network::Allowed;
        let args = bwrap(&allowed);
        let unshare = args.iter().position(|a| a == "--unshare-all").unwrap();
        let share = args.iter().position(|a| a == "--share-net").unwrap();
        assert!(unshare < share);
    }

    #[test]
    fn read_only_paths_are_bound_at_their_own_path_and_only_those() {
        let mut policy = Policy::new(&["cat"]);
        policy.read_only_paths = vec![PathBuf::from("/opt/a"), PathBuf::from("/srv/b c")];
        let args = bwrap(&policy);
        assert!(has_run(&args, &["--ro-bind-try", "/opt/a", "/opt/a"]));
        assert!(has_run(&args, &["--ro-bind-try", "/srv/b c", "/srv/b c"]));
        assert_eq!(args.iter().filter(|a| a.as_str() == "--ro-bind-try").count(), 2);
    }

    #[test]
    fn the_environment_goes_in_as_sorted_setenv_pairs_after_clearenv() {
        let args = bwrap(&Policy::new(&["cat"]));
        let clear = args.iter().position(|a| a == "--clearenv").unwrap();
        let rest: Vec<&str> = args[clear + 1..].iter().map(String::as_str).collect();
        assert_eq!(
            &rest[..9],
            &[
                "--setenv",
                "HOME",
                "/work",
                "--setenv",
                "PATH",
                "/usr/local/bin:/usr/bin:/bin",
                "--setenv",
                "TMPDIR",
                "/tmp"
            ]
        );
        assert_eq!(rest[9], "--");
    }

    #[test]
    fn the_command_runs_through_prlimit_after_the_last_separator() {
        let args = bwrap(&Policy::new(&["cat"]));
        let split = args.iter().position(|a| a == "--").unwrap();
        assert_eq!(
            &args[split + 1..],
            &[
                "/p/prlimit",
                "--core=0",
                "--cpu=3",
                "--fsize=100",
                "--",
                "cat",
                "a b",
                "$(id)",
                "--help"
            ]
        );
    }
}
