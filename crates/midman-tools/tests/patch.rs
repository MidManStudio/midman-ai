// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/patch.rs"
// ============================================================================
//! The `apply_patch` tool, called through the registry, with a real sandbox and workspace.
#![cfg(target_os = "linux")]

mod common;

use common::{s, Rig};
use midman_tools::{Status, Value};
use std::os::unix::fs::symlink;

fn rig(name: &str) -> Rig {
    Rig::plain(name, 10_000, 1 << 20, 100_000)
}

fn diff(lines: &[&str]) -> Value {
    s(&format!("{}\n", lines.join("\n")))
}

fn apply(r: &mut Rig, patch: Value) -> midman_tools::ToolResult {
    r.call("apply_patch", &[("patch", patch)])
}

#[test]
fn a_patch_changes_a_file_a_command_wrote_and_the_command_sees_the_change() {
    let mut r = rig("patch-basic");
    r.shell("printf 'one\\ntwo\\nthree\\nfour\\n' > f.txt");
    let out = apply(
        &mut r,
        diff(&[
            "--- a/f.txt",
            "+++ b/f.txt",
            "@@ -1,4 +1,4 @@",
            " one",
            "-two",
            "+2",
            " three",
            " four",
        ]),
    );
    assert_eq!(out.status, Status::Ok, "{}", out.text);
    assert_eq!(
        out.text,
        "applied the patch: 1 file, 1 hunk.\nf.txt: modified (1 hunk, +1 -1 lines)\n"
    );
    assert_eq!(r.shell("cat f.txt").text, "exit status: 0\n--- stdout ---\none\n2\nthree\nfour\n");
    assert_eq!(r.workspace.read_file("f.txt", 100).unwrap(), b"one\n2\nthree\nfour\n");
}

#[test]
fn check_only_says_whether_it_would_apply_and_changes_nothing() {
    let mut r = rig("patch-check");
    r.call("write_file", &[("path", s("f")), ("content", s("a\nb\n"))]);
    let good = diff(&["--- a/f", "+++ b/f", "@@ -1,2 +1,2 @@", " a", "-b", "+B"]);
    let out = r.call("apply_patch", &[("patch", good.clone()), ("check_only", Value::Bool(true))]);
    assert_eq!(out.status, Status::Ok);
    assert_eq!(out.text, "the patch applies cleanly (1 file, 1 hunk); nothing was written.\nf: would be modified (1 hunk, +1 -1 lines)\n");
    assert_eq!(r.workspace.read_file("f", 100).unwrap(), b"a\nb\n");
    let bad = diff(&["--- a/f", "+++ b/f", "@@ -1,2 +1,2 @@", " a", "-zzz", "+B"]);
    let out = r.call("apply_patch", &[("patch", bad), ("check_only", Value::Bool(true))]);
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("does not fit"), "{}", out.text);
    // And the real thing afterwards.
    assert!(apply(&mut r, good).is_ok());
    assert_eq!(r.workspace.read_file("f", 100).unwrap(), b"a\nB\n");
}

#[test]
fn a_patch_that_does_not_fit_changes_nothing_and_says_where_it_disagrees() {
    let mut r = rig("patch-nofit");
    r.call("write_file", &[("path", s("a.txt")), ("content", s("1\n2\n3\n"))]);
    r.call("write_file", &[("path", s("b.txt")), ("content", s("x\ny\nz\n"))]);
    let out = apply(
        &mut r,
        diff(&[
            "--- a/a.txt",
            "+++ b/a.txt",
            "@@ -1,3 +1,3 @@",
            " 1",
            "-2",
            "+two",
            " 3", //
            "--- a/b.txt",
            "+++ b/b.txt",
            "@@ -1,3 +1,3 @@",
            " x",
            "-WRONG",
            "+why",
            " z",
        ]),
    );
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.starts_with("The patch was not applied and nothing was changed.\nb.txt, hunk 1: the hunk `@@ -1,3 +1,3 @@` at line 10 of the patch does not fit:"), "{}", out.text);
    assert!(
        out.text.contains("line 2 of the hunk expects `WRONG` where the file has `y`"),
        "{}",
        out.text
    );
    assert_eq!(
        r.workspace.read_file("a.txt", 100).unwrap(),
        b"1\n2\n3\n",
        "the file that would have applied is unchanged"
    );
}

#[test]
fn text_that_is_not_a_patch_is_invalid_arguments_with_a_picture_of_a_patch() {
    let mut r = rig("patch-invalid");
    for (patch, wanted) in [
        ("I changed the file.\n", "line 1:"),
        ("--- a/f\n+++ b/f\n@@ -1,3 +1,3 @@\n a\n-b\n", "the patch ends inside this hunk"),
        ("--- a/f\n+++ b/g\n@@ -1 +1 @@\n-a\n+b\n", "renames are not supported"),
    ] {
        let out = apply(&mut r, s(patch));
        assert_eq!(out.status, Status::InvalidArguments, "{patch:?}: {}", out.text);
        assert!(out.text.contains(wanted), "{patch:?}: {}", out.text);
        assert!(
            out.text.contains("A patch looks like this")
                && out.text.contains("@@ -OLDSTART,OLDCOUNT"),
            "{}",
            out.text
        );
    }
    // The arguments are checked before anything is read.
    assert_eq!(r.call("apply_patch", &[("patch", s(""))]).status, Status::InvalidArguments);
    assert_eq!(r.call("apply_patch", &[]).status, Status::InvalidArguments);
    assert_eq!(
        r.call("apply_patch", &[("patch", s("x")), ("check_only", s("true"))]).status,
        Status::InvalidArguments
    );
    assert_eq!(
        r.call("apply_patch", &[("patch", s("x")), ("dry_run", Value::Bool(true))]).status,
        Status::InvalidArguments
    );
    let long = format!(
        "--- a/f\n+++ b/f\n@@ -1 +1 @@\n-{}\n+b\n",
        "x".repeat(midman_tools::patch::MAX_PATCH_BYTES)
    );
    let out = apply(&mut r, s(&long));
    assert_eq!(out.status, Status::InvalidArguments);
    assert!(out.text.contains("over the limit of 262144"), "{}", out.text);
}

#[test]
fn files_are_made_in_new_directories_and_removed_with_the_directories_they_leave_empty() {
    let mut r = rig("patch-make");
    r.call("write_file", &[("path", s("old/deep/gone.txt")), ("content", s("a\nb\n"))]);
    let out = apply(
        &mut r,
        diff(&[
            "diff --git a/new/dir/made.txt b/new/dir/made.txt",
            "new file mode 100644",
            "index 0000000..1111111",
            "--- /dev/null",
            "+++ b/new/dir/made.txt",
            "@@ -0,0 +1,2 @@",
            "+hello",
            "+world", //
            "diff --git a/old/deep/gone.txt b/old/deep/gone.txt",
            "deleted file mode 100644",
            "index 2222222..0000000",
            "--- a/old/deep/gone.txt",
            "+++ /dev/null",
            "@@ -1,2 +0,0 @@",
            "-a",
            "-b",
        ]),
    );
    assert_eq!(out.status, Status::Ok, "{}", out.text);
    assert_eq!(out.text, "applied the patch: 2 files, 2 hunks.\nnew/dir/made.txt: created (2 lines)\nold/deep/gone.txt: deleted\n");
    assert_eq!(r.workspace.read_file("new/dir/made.txt", 100).unwrap(), b"hello\nworld\n");
    assert_eq!(r.shell("ls old 2>&1; echo done").text, "exit status: 0\n--- stdout ---\nls: cannot access 'old': No such file or directory\ndone\n");
    // A file that is there is not made again.
    let out = apply(
        &mut r,
        diff(&["--- /dev/null", "+++ b/new/dir/made.txt", "@@ -0,0 +1 @@", "+again"]),
    );
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("it is there already"), "{}", out.text);
}

#[test]
fn paths_that_leave_the_workspace_or_go_through_a_link_are_refused_and_the_host_is_untouched() {
    let mut r = rig("patch-links");
    let host = common::root("patch-links-host");
    std::fs::write(host.join("secret.txt"), "host-only\n").unwrap();
    symlink(host.join("secret.txt"), r.workspace.path().join("link.txt")).unwrap();
    symlink(&host, r.workspace.path().join("out")).unwrap();
    for (name, patch) in [
        (
            "a link to a file",
            diff(&["--- a/link.txt", "+++ b/link.txt", "@@ -1 +1 @@", "-host-only", "+changed"]),
        ),
        (
            "a link to a directory",
            diff(&[
                "--- a/out/secret.txt",
                "+++ b/out/secret.txt",
                "@@ -1 +1 @@",
                "-host-only",
                "+changed",
            ]),
        ),
        (
            "a file made through a link",
            diff(&["--- /dev/null", "+++ b/out/new.txt", "@@ -0,0 +1 @@", "+x"]),
        ),
        (
            "a path above the workspace",
            diff(&["--- /dev/null", "+++ b/../escape.txt", "@@ -0,0 +1 @@", "+x"]),
        ),
        (
            "an absolute path",
            diff(&["--- /dev/null", "+++ /tmp/midman-escape.txt", "@@ -0,0 +1 @@", "+x"]),
        ),
        (
            "a link removed",
            diff(&["--- a/link.txt", "+++ /dev/null", "@@ -1 +0,0 @@", "-host-only"]),
        ),
    ] {
        let out = apply(&mut r, patch);
        assert_eq!(out.status, Status::Failed, "{name}: {}", out.text);
    }
    assert_eq!(std::fs::read(host.join("secret.txt")).unwrap(), b"host-only\n");
    assert!(!host.join("new.txt").exists());
    assert!(!r.workspace.path().parent().unwrap().join("escape.txt").exists());
    assert!(!std::path::Path::new("/tmp/midman-escape.txt").exists());
    assert!(std::fs::symlink_metadata(r.workspace.path().join("link.txt"))
        .unwrap()
        .file_type()
        .is_symlink());
}

#[test]
fn a_file_that_is_not_text_or_is_a_directory_is_refused() {
    let mut r = rig("patch-kinds");
    r.shell("printf '\\377\\376\\n' > bin; mkdir d");
    for name in ["bin", "d"] {
        let out = apply(
            &mut r,
            diff(&[&format!("--- a/{name}"), &format!("+++ b/{name}"), "@@ -1 +1 @@", "-a", "+b"]),
        );
        assert_eq!(out.status, Status::Failed, "{name}");
    }
    let out = apply(&mut r, diff(&["--- a/bin", "+++ b/bin", "@@ -1 +1 @@", "-a", "+b"]));
    assert!(out.text.contains("not valid UTF-8"), "{}", out.text);
    assert_eq!(r.shell("od -An -c bin").text, "exit status: 0\n--- stdout ---\n 377 376  \\n\n");
}

#[test]
fn a_job_from_start_to_finish_with_a_patch_for_the_fix() {
    let mut r = rig("patch-job");
    r.call("write_file", &[("path", s("sum.sh")), ("content", s("#!/bin/sh\ntotal=0\nfor n in 1 2 3 4; do\n  total=$((total + n))\ndone\n# print the total\necho \"total: $totl\"\n"))]);
    let run = r.shell("sh sum.sh");
    assert_eq!(run.exit_status, Some(0));
    assert!(run.text.contains("total: \n"), "the bug: {}", run.text);
    let out = apply(
        &mut r,
        diff(&[
            "--- a/sum.sh",
            "+++ b/sum.sh",
            "@@ -5,3 +5,3 @@",
            " done",
            " # print the total",
            "-echo \"total: $totl\"",
            "+echo \"total: $total\"",
        ]),
    );
    assert_eq!(out.status, Status::Ok, "{}", out.text);
    assert_eq!(r.shell("sh sum.sh").text, "exit status: 0\n--- stdout ---\ntotal: 10\n");
}

#[test]
fn the_tool_is_in_the_prompt_with_its_parameters_and_every_call_is_recorded() {
    let mut r = rig("patch-prompt");
    let prompt = r.registry.prompt_text();
    assert!(prompt.contains("apply_patch"), "{prompt}");
    assert!(prompt.contains("patch") && prompt.contains("check_only"), "{prompt}");
    assert!(r.registry.names().contains(&"apply_patch"));
    r.call("apply_patch", &[("patch", s("nonsense"))]);
    r.call("apply_patch", &[("patch", diff(&["--- /dev/null", "+++ b/x", "@@ -0,0 +1 @@", "+a"]))]);
    let records = r.registry.records();
    let kinds: Vec<(String, Status)> = records.iter().map(|c| (c.tool.clone(), c.status)).collect();
    assert_eq!(
        kinds,
        [
            ("apply_patch".to_string(), Status::InvalidArguments),
            ("apply_patch".to_string(), Status::Ok)
        ]
    );
}

#[test]
fn zero_context_lets_a_patch_with_no_context_apply_and_the_default_refuses_it() {
    let mut r = rig("patch-zero");
    r.call("write_file", &[("path", s("f")), ("content", s("one\ntwo\nthree\nfour\nfive\n"))]);
    let patch = diff(&["--- a/f", "+++ b/f", "@@ -2 +2 @@", "-two", "+2"]);
    let out = apply(&mut r, patch.clone());
    assert_eq!(out.status, Status::Failed, "{}", out.text);
    assert!(out.text.contains("`zero_context`"), "{}", out.text);
    assert_eq!(r.workspace.read_file("f", 100).unwrap(), b"one\ntwo\nthree\nfour\nfive\n");
    let out = r.call("apply_patch", &[("patch", patch), ("zero_context", Value::Bool(true))]);
    assert_eq!(out.status, Status::Ok, "{}", out.text);
    assert_eq!(r.workspace.read_file("f", 100).unwrap(), b"one\n2\nthree\nfour\nfive\n");
}
