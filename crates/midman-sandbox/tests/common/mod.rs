// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "tests/common/mod.rs"
// ============================================================================
//! Shared helpers for the tests that run real processes.
#![allow(dead_code)]

use midman_sandbox::{Backend, Limits, Network, Outcome, Policy, Sandbox, Spec};
use std::path::PathBuf;
use std::time::Duration;

/// Limits with a short wall-clock limit and everything else at its default.
pub fn limits(wall_ms: u64) -> Limits {
    Limits { wall_time: Duration::from_millis(wall_ms), ..Limits::default() }
}

/// A plain sandbox that allows these programs (and the network, which it cannot deny).
pub fn plain(programs: &[&str], limits: Limits) -> Sandbox {
    let mut policy = Policy::new(programs);
    policy.network = Network::Allowed;
    Sandbox::new(policy, limits, Backend::Plain)
        .expect("the plain backend needs /usr/bin/prlimit and /bin/sh")
}

/// An empty directory of the test's own for scratch directories, so a test can see that nothing
/// is left in it.
pub fn scratch_root(name: &str) -> PathBuf {
    let root =
        std::env::temp_dir().join(format!("midman-sandbox-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

/// How many entries a directory has.
pub fn entries(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir).map(|d| d.count()).unwrap_or(0)
}

/// Whether a process exists and is not a zombie. A killed process that nobody has waited for
/// stays in the table as a zombie, which is dead for every purpose of these tests.
pub fn alive(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => {
            let after = &stat[stat.rfind(')').map_or(0, |i| i + 1)..];
            !matches!(after.trim_start().chars().next(), Some('Z' | 'X') | None)
        }
        Err(_) => false,
    }
}

/// Ids of the live processes whose command line contains `needle`, found in `/proc` (so also
/// those inside a pid namespace, which the host sees under their host ids).
pub fn processes_with(needle: &str) -> Vec<u32> {
    let mut found = Vec::new();
    let Ok(dir) = std::fs::read_dir("/proc") else { return found };
    for entry in dir.flatten() {
        let Some(pid) = entry.file_name().to_str().and_then(|n| n.parse::<u32>().ok()) else {
            continue;
        };
        let Ok(cmdline) = std::fs::read(format!("/proc/{pid}/cmdline")) else { continue };
        if String::from_utf8_lossy(&cmdline).contains(needle) && alive(pid) {
            found.push(pid);
        }
    }
    found
}

/// Whether no live process has `needle` in its command line, waiting up to two seconds for that
/// to be true. A process that has been sent SIGKILL takes a moment to die, and one inside a pid
/// namespace dies when the kernel takes the namespace down, a little after the supervisor
/// returns; a test that looked at once would be racing the kernel.
pub fn gone(needle: &str) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    loop {
        if processes_with(needle).is_empty() {
            return true;
        }
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Like [`alive`], but waits up to two seconds for the process to be gone.
pub fn is_dead(pid: u32) -> bool {
    let deadline = std::time::Instant::now() + Duration::from_secs(2);
    while alive(pid) {
        if std::time::Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    true
}

/// The numbers a command wrote to a file, one per line.
pub fn pids_in(path: &std::path::Path) -> Vec<u32> {
    std::fs::read_to_string(path)
        .unwrap_or_default()
        .lines()
        .filter_map(|l| l.trim().parse().ok())
        .collect()
}

/// The kinds of the events, without their times, for comparing the order.
pub fn kinds(outcome: &Outcome) -> Vec<String> {
    outcome
        .events
        .iter()
        .map(|e| format!("{:?}", e.kind).split('(').next().unwrap_or("").to_string())
        .collect()
}

/// A spec for `sh -c <script> sh <args...>`: the arguments are `$1`, `$2`, and so on.
pub fn sh(script: &str, args: &[&str]) -> Spec {
    let mut all = vec!["-c", script, "sh"];
    all.extend_from_slice(args);
    Spec::new("sh", &all)
}
