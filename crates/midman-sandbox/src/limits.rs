// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "limits.rs"
// ============================================================================
//! Resource limits of one command.

use std::time::Duration;

/// How much a command may use. A limit that is `None` is not set.
///
/// The memory, file, CPU and open-file limits are applied with `prlimit` (util-linux), which
/// sets them on the process just before it runs the command; they hold for the command and its
/// children. The wall-clock limit and the output limit are enforced by the supervisor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Limits {
    /// The most time a command may run, from start to end. When it is up the command and its
    /// process group are killed.
    pub wall_time: Duration,
    /// CPU seconds (`RLIMIT_CPU`): the command is signalled when it has used this many.
    pub cpu_seconds: Option<u64>,
    /// Address space in bytes (`RLIMIT_AS`). Programs that reserve a lot of address space
    /// without using it (some language runtimes, `rustc`) need a generous value or none.
    pub memory_bytes: Option<u64>,
    /// The largest file the command may write, in bytes (`RLIMIT_FSIZE`).
    pub file_bytes: Option<u64>,
    /// How many files it may have open (`RLIMIT_NOFILE`).
    pub open_files: Option<u64>,
    /// The size of the private `/tmp` of a bubblewrap sandbox, in bytes. It lives in memory, so
    /// without a limit a command could fill half of the machine's memory with files. `None`
    /// leaves bubblewrap's default (half of the memory). The plain backend has no private
    /// `/tmp` and ignores it.
    pub tmp_bytes: Option<u64>,
    /// The most bytes of standard output and, separately, of standard error to keep. A command
    /// that writes more is killed.
    pub max_output_bytes: usize,
}

impl Default for Limits {
    /// 10 seconds of wall time and 10 of CPU, 64 MiB of files, 256 open files, 64 MiB of
    /// private `/tmp`, 1 MiB of output per stream, no memory limit.
    fn default() -> Limits {
        Limits {
            wall_time: Duration::from_secs(10),
            cpu_seconds: Some(10),
            memory_bytes: None,
            file_bytes: Some(64 * 1024 * 1024),
            open_files: Some(256),
            tmp_bytes: Some(64 * 1024 * 1024),
            max_output_bytes: 1024 * 1024,
        }
    }
}

impl Limits {
    /// The `prlimit` options that apply these limits, `--core=0` (no core files) always first.
    /// Every value is a number, so nothing here can carry text into a command line.
    pub(crate) fn prlimit_args(&self) -> Vec<String> {
        let mut args = vec!["--core=0".to_string()];
        if let Some(n) = self.cpu_seconds {
            args.push(format!("--cpu={n}"));
        }
        if let Some(n) = self.memory_bytes {
            args.push(format!("--as={n}"));
        }
        if let Some(n) = self.file_bytes {
            args.push(format!("--fsize={n}"));
        }
        if let Some(n) = self.open_files {
            args.push(format!("--nofile={n}"));
        }
        args
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_limits_still_forbids_core_files() {
        let none = Limits {
            wall_time: Duration::from_secs(1),
            cpu_seconds: None,
            memory_bytes: None,
            file_bytes: None,
            open_files: None,
            tmp_bytes: None,
            max_output_bytes: 1,
        };
        assert_eq!(none.prlimit_args(), vec!["--core=0"]);
    }

    #[test]
    fn each_limit_becomes_one_numeric_option_in_a_fixed_order() {
        let all = Limits {
            wall_time: Duration::from_secs(1),
            cpu_seconds: Some(5),
            memory_bytes: Some(1_048_576),
            file_bytes: Some(2048),
            open_files: Some(64),
            tmp_bytes: Some(999),
            max_output_bytes: 1,
        };
        // The size of /tmp is not a process limit: prlimit does not see it.
        assert_eq!(
            all.prlimit_args(),
            vec!["--core=0", "--cpu=5", "--as=1048576", "--fsize=2048", "--nofile=64"]
        );
        let only_files = Limits { cpu_seconds: None, memory_bytes: None, open_files: None, ..all };
        assert_eq!(only_files.prlimit_args(), vec!["--core=0", "--fsize=2048"]);
    }

    #[test]
    fn zero_is_a_limit_and_not_unset() {
        let zero = Limits { cpu_seconds: Some(0), ..Limits::default() };
        assert!(zero.prlimit_args().contains(&"--cpu=0".to_string()));
    }

    #[test]
    fn the_defaults_are_the_documented_ones() {
        let d = Limits::default();
        assert_eq!(d.wall_time, Duration::from_secs(10));
        assert_eq!(d.cpu_seconds, Some(10));
        assert_eq!(d.memory_bytes, None);
        assert_eq!(d.file_bytes, Some(64 * 1024 * 1024));
        assert_eq!(d.open_files, Some(256));
        assert_eq!(d.tmp_bytes, Some(64 * 1024 * 1024));
        assert_eq!(d.max_output_bytes, 1024 * 1024);
    }
}
