// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "verify.rs"
// ============================================================================
//! Shows that generated documents are correct by compiling and running them.
//!
//! Compiling one file for each document would take most of a second each. Instead a batch of
//! documents becomes one crate (`mod m0 { ... }`, `mod m1 { ... }`, each with its own test
//! module), compiled once with `rustc --test` and run once. If the batch does not compile,
//! the compiler's messages say which lines are wrong; the documents those lines belong to are
//! left out and the rest is compiled again.
//!
//! The text here is made by this program, so it is compiled and run directly, not in the
//! sandbox the model's code goes in.

use crate::synth::Doc;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Documents in one crate.
pub const PER_BATCH: usize = 250;

/// How the checking went.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Report {
    /// Documents checked.
    pub checked: usize,
    /// Indices (into the corpus's list) of documents that did not compile or did not pass.
    pub failed: Vec<usize>,
    /// Crates built.
    pub batches: usize,
    /// Times `rustc` ran (more than `batches` when a batch had to be compiled again).
    pub compiles: usize,
    /// The first message of a failure, to show what went wrong.
    pub first_error: Option<String>,
}

/// The indices of the documents to check when `percent` of them are checked: in every hundred
/// documents, the first `percent`.
pub fn select(total: usize, percent: u32) -> Vec<usize> {
    let percent = percent.min(100) as usize;
    (0..total).filter(|i| i % 100 < percent).collect()
}

struct Ran {
    success: bool,
    stdout: String,
    stderr: String,
}

/// Runs a program with the output going to files (so a full pipe cannot block it) and kills
/// it if it takes longer than `timeout`.
fn run(
    program: &str,
    args: &[&str],
    dir: &Path,
    tag: &str,
    timeout: Duration,
) -> Result<Ran, String> {
    let out_path = dir.join(format!("{tag}.out"));
    let err_path = dir.join(format!("{tag}.err"));
    let stdout =
        std::fs::File::create(&out_path).map_err(|e| format!("cannot create {tag}.out: {e}"))?;
    let stderr =
        std::fs::File::create(&err_path).map_err(|e| format!("cannot create {tag}.err: {e}"))?;
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(stdout)
        .stderr(stderr)
        .spawn()
        .map_err(|e| format!("cannot run {program}: {e}"))?;
    let start = Instant::now();
    let status = loop {
        match child.try_wait().map_err(|e| format!("cannot wait for {program}: {e}"))? {
            Some(status) => break Some(status),
            None if start.elapsed() > timeout => {
                let _ = child.kill();
                let _ = child.wait();
                break None;
            }
            None => std::thread::sleep(Duration::from_millis(20)),
        }
    };
    let read =
        |p: &Path| String::from_utf8_lossy(&std::fs::read(p).unwrap_or_default()).into_owned();
    Ok(Ran {
        success: status.is_some_and(|s| s.success()),
        stdout: read(&out_path),
        stderr: if status.is_none() {
            format!("{program} took more than {timeout:?}")
        } else {
            read(&err_path)
        },
    })
}

/// The source of a crate holding the documents, and the lines each one occupies.
fn build(docs: &[Doc], ids: &[usize]) -> (String, Vec<(usize, usize, usize)>) {
    let mut source = String::from("#![allow(warnings)]\n");
    let mut line = 1;
    let mut ranges = Vec::new();
    for &id in ids {
        let doc = &docs[id];
        let mut block = format!("mod m{id} {{\n{}", doc.text);
        block.push_str("    #[cfg(test)]\n    mod tests {\n        use super::*;\n\n        #[test]\n        fn checks() {\n");
        for check in &doc.checks {
            block.push_str("            ");
            block.push_str(check);
            block.push('\n');
        }
        block.push_str("        }\n    }\n}\n");
        let lines = block.lines().count();
        ranges.push((id, line + 1, line + lines));
        line += lines;
        source.push_str(&block);
    }
    // The header line is line 1; the first block starts on line 2.
    (source, ranges)
}

/// The documents the compiler's short-format messages point into.
fn failing_docs(stderr: &str, file: &str, ranges: &[(usize, usize, usize)]) -> Vec<usize> {
    let mut bad = Vec::new();
    for line in stderr.lines() {
        if !line.contains(": error") {
            continue;
        }
        let Some(at) = line.find(&format!("{file}:")) else { continue };
        let digits: String =
            line[at + file.len() + 1..].chars().take_while(char::is_ascii_digit).collect();
        let Ok(n) = digits.parse::<usize>() else { continue };
        if let Some((id, _, _)) = ranges.iter().find(|(_, from, to)| (*from..=*to).contains(&n)) {
            if !bad.contains(id) {
                bad.push(*id);
            }
        }
    }
    bad
}

fn first_message(stderr: &str) -> String {
    let line = stderr
        .lines()
        .find(|l| l.contains(": error"))
        .or_else(|| stderr.lines().find(|l| !l.trim().is_empty()))
        .unwrap_or("no message");
    line.chars().take(300).collect()
}

/// Checks the documents at `picks`: builds crates of [`PER_BATCH`] documents in `work`, compiles
/// them with `rustc`, runs the tests, and reports which documents failed.
///
/// # Errors
///
/// A message when `rustc` cannot be run or a file cannot be written.
pub fn verify(
    docs: &[Doc],
    picks: &[usize],
    rustc: &str,
    work: &Path,
    timeout: Duration,
) -> Result<Report, String> {
    std::fs::create_dir_all(work).map_err(|e| format!("cannot create {}: {e}", work.display()))?;
    let mut report = Report { checked: picks.len(), ..Report::default() };
    for (n, chunk) in picks.chunks(PER_BATCH).enumerate() {
        report.batches += 1;
        let file = format!("batch_{n}.rs");
        let mut active: Vec<usize> = chunk.to_vec();
        let mut round = 0;
        while !active.is_empty() {
            round += 1;
            report.compiles += 1;
            let (source, ranges) = build(docs, &active);
            let src = work.join(&file);
            std::fs::write(&src, source)
                .map_err(|e| format!("cannot write {}: {e}", src.display()))?;
            let bin = work.join(format!("batch_{n}"));
            let src_arg = src.display().to_string();
            let bin_arg = bin.display().to_string();
            let compiled = run(
                rustc,
                &[
                    "--edition",
                    "2021",
                    "--test",
                    "-C",
                    "opt-level=0",
                    "-C",
                    "debuginfo=0",
                    "--error-format=short",
                    "-o",
                    &bin_arg,
                    &src_arg,
                ],
                work,
                &format!("rustc_{n}_{round}"),
                timeout,
            )?;
            if compiled.success {
                let ran =
                    run(&bin_arg, &["--test-threads=4"], work, &format!("test_{n}"), timeout)?;
                let mut failed_here = Vec::new();
                for line in ran.stdout.lines() {
                    let Some(rest) = line.strip_prefix("test m") else { continue };
                    if !line.ends_with("... FAILED") {
                        continue;
                    }
                    let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
                    if let Ok(id) = digits.parse::<usize>() {
                        failed_here.push(id);
                    }
                }
                if !ran.success && failed_here.is_empty() {
                    // The test program crashed or ran out of time: no document can be trusted.
                    failed_here = active.clone();
                }
                if !failed_here.is_empty() && report.first_error.is_none() {
                    let message = ran
                        .stdout
                        .lines()
                        .find(|l| l.contains("panicked") || l.contains("assertion"))
                        .map_or_else(
                            || first_message(&ran.stderr),
                            |l| l.chars().take(300).collect(),
                        );
                    report.first_error = Some(message);
                }
                report.failed.extend(failed_here);
                break;
            }
            let bad = failing_docs(&compiled.stderr, &file, &ranges);
            if report.first_error.is_none() {
                report.first_error = Some(first_message(&compiled.stderr));
            }
            if bad.is_empty() || round >= 8 {
                // Errors that point at no document (or too many rounds): leave the batch out.
                report.failed.extend(active.iter().copied());
                break;
            }
            report.failed.extend(bad.iter().copied());
            active.retain(|id| !bad.contains(id));
        }
        // The test program is large; the sources and the messages stay for a failure to be read.
        let _ = std::fs::remove_file(work.join(format!("batch_{n}")));
    }
    report.failed.sort_unstable();
    report.failed.dedup();
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn doc(text: &str, checks: &[&str]) -> Doc {
        Doc {
            text: text.to_string(),
            checks: checks.iter().map(|c| (*c).to_string()).collect(),
            functions: 1,
            families: vec!["t"],
        }
    }

    fn work(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("midman-verify-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn the_first_percent_of_every_hundred_files_are_picked() {
        assert_eq!(select(200, 3), [0, 1, 2, 100, 101, 102]);
        assert_eq!(select(10, 30).len(), 10);
        assert_eq!(select(250, 40).len(), 40 + 40 + 40);
        assert_eq!(select(250, 40)[40], 100);
        assert!(select(5, 0).is_empty());
        assert_eq!(select(5, 100), [0, 1, 2, 3, 4]);
        assert_eq!(select(5, 400), [0, 1, 2, 3, 4]);
        assert_eq!(select(0, 50), Vec::<usize>::new());
    }

    #[test]
    fn a_batch_crate_has_one_module_and_one_test_for_each_file_and_the_lines_are_counted() {
        let docs = vec![
            doc("pub fn one() -> i32 {\n    1\n}\n", &["assert_eq!(one(), 1);"]),
            doc("fn two() -> i32 {\n    2\n}\n", &["assert_eq!(two(), 2);", "assert!(true);"]),
        ];
        let (source, ranges) = build(&docs, &[1, 0]);
        assert!(source.starts_with("#![allow(warnings)]\nmod m1 {\nfn two()"));
        assert!(source.contains("mod m0 {\npub fn one()"));
        let lines: Vec<&str> = source.lines().collect();
        // First block: line 2 up to the line before the second block.
        let (first, second) = (ranges[0], ranges[1]);
        assert_eq!((first.0, first.1), (1, 2));
        assert_eq!(second.0, 0);
        assert_eq!(second.1, first.2 + 1);
        assert_eq!(lines[first.1 - 1], "mod m1 {");
        assert_eq!(lines[first.2 - 1], "}");
        assert_eq!(lines[second.1 - 1], "mod m0 {");
        assert_eq!(second.2, lines.len());
        assert!(source.contains("            assert_eq!(two(), 2);\n            assert!(true);\n"));
    }

    #[test]
    fn compiler_messages_are_matched_to_the_file_whose_lines_they_name() {
        let ranges = [(3, 2, 10), (5, 11, 20), (9, 21, 30)];
        let at = |line: usize| format!("/w/batch_0.rs:{line}:5: error[E0308]: mismatched types\n");
        assert_eq!(failing_docs(&at(2), "batch_0.rs", &ranges), [3]);
        assert_eq!(failing_docs(&at(10), "batch_0.rs", &ranges), [3]);
        assert_eq!(failing_docs(&at(11), "batch_0.rs", &ranges), [5]);
        assert_eq!(failing_docs(&at(30), "batch_0.rs", &ranges), [9]);
        assert!(failing_docs(&at(1), "batch_0.rs", &ranges).is_empty());
        assert!(failing_docs(&at(31), "batch_0.rs", &ranges).is_empty());
        let both = format!("{}{}", at(12), at(25));
        assert_eq!(failing_docs(&both, "batch_0.rs", &ranges), [5, 9]);
        // The same file twice is one file; warnings and other files are not errors of ours.
        let twice = format!("{}{}", at(12), at(13));
        assert_eq!(failing_docs(&twice, "batch_0.rs", &ranges), [5]);
        assert!(
            failing_docs("/w/batch_0.rs:12:5: warning: unused\n", "batch_0.rs", &ranges).is_empty()
        );
        assert!(failing_docs("/w/other.rs:12:5: error: x\n", "batch_0.rs", &ranges).is_empty());
        assert!(failing_docs("error: aborting due to previous error\n", "batch_0.rs", &ranges)
            .is_empty());
    }

    #[test]
    fn the_first_message_is_the_first_error_line() {
        assert_eq!(
            first_message("warning: x\nbatch.rs:1:1: error[E0425]: nope\nerror: aborting"),
            "batch.rs:1:1: error[E0425]: nope"
        );
        assert_eq!(first_message("\n  \nsomething odd\n"), "something odd");
        assert_eq!(first_message(""), "no message");
        assert_eq!(first_message(&format!("x: error {}", "a".repeat(500))).chars().count(), 300);
    }

    #[test]
    fn good_files_pass_and_only_the_bad_ones_are_named() {
        let docs = vec![
            doc("pub fn one() -> i32 {\n    1\n}\n", &["assert_eq!(one(), 1);"]),
            doc("pub fn bad_type() -> i32 {\n    \"text\"\n}\n", &["assert_eq!(bad_type(), 1);"]),
            doc("pub fn two() -> i32 {\n    2\n}\n", &["assert_eq!(two(), 2);"]),
            doc("pub fn wrong() -> i32 {\n    3\n}\n", &["assert_eq!(wrong(), 4);"]),
            doc("fn three() -> i32 {\n    3\n}\n", &["assert_eq!(three(), 3);"]),
        ];
        let picks: Vec<usize> = (0..docs.len()).collect();
        let dir = work("mixed");
        let report = verify(&docs, &picks, "rustc", &dir, Duration::from_secs(120)).unwrap();
        assert_eq!(report.failed, [1, 3]);
        assert_eq!(report.checked, 5);
        assert_eq!(report.batches, 1);
        // One compile that failed on file 1, one that built the rest.
        assert_eq!(report.compiles, 2);
        assert!(report.first_error.as_deref().unwrap().contains("E0308"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_failing_check_is_named_and_the_message_is_the_assertion() {
        let docs = vec![
            doc("pub fn right() -> i32 {\n    1\n}\n", &["assert_eq!(right(), 1);"]),
            doc("pub fn wrong() -> i32 {\n    1\n}\n", &["assert_eq!(wrong(), 2);"]),
        ];
        let dir = work("check");
        let report = verify(&docs, &[0, 1], "rustc", &dir, Duration::from_secs(120)).unwrap();
        assert_eq!(report.failed, [1]);
        assert_eq!(report.compiles, 1);
        assert!(report.first_error.as_deref().unwrap().contains("panicked"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn only_the_picked_files_are_checked_and_everything_good_reports_no_failure() {
        let docs = vec![
            doc("pub fn one() -> i32 {\n    1\n}\n", &["assert_eq!(one(), 1);"]),
            doc("pub fn wrong() -> i32 {\n    1\n}\n", &["assert_eq!(wrong(), 2);"]),
        ];
        let dir = work("picked");
        let report = verify(&docs, &[0], "rustc", &dir, Duration::from_secs(120)).unwrap();
        assert_eq!(
            (report.checked, report.failed.len(), report.first_error.is_none()),
            (1, 0, true)
        );
        let none = verify(&docs, &[], "rustc", &dir, Duration::from_secs(120)).unwrap();
        assert_eq!((none.checked, none.batches, none.compiles), (0, 0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_compiler_is_an_error_and_a_compiler_that_always_fails_fails_the_batch() {
        let docs = vec![doc("pub fn one() -> i32 {\n    1\n}\n", &["assert_eq!(one(), 1);"])];
        let dir = work("missing");
        let error =
            verify(&docs, &[0], "/nonexistent/rustc", &dir, Duration::from_secs(5)).unwrap_err();
        assert!(error.contains("cannot run"), "{error}");
        let failed = verify(&docs, &[0], "/bin/false", &dir, Duration::from_secs(5)).unwrap();
        assert_eq!(failed.failed, [0]);
        // Errors that point at no file end the batch at once, not after eight more compiles.
        assert_eq!(failed.compiles, 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_test_that_never_ends_is_killed_and_fails_its_batch() {
        let docs =
            vec![doc("pub fn spin() -> i32 {\n    loop {}\n}\n", &["assert_eq!(spin(), 1);"])];
        let dir = work("spin");
        let report = verify(&docs, &[0], "rustc", &dir, Duration::from_secs(20)).unwrap();
        assert_eq!(report.failed, [0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
