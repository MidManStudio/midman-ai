// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/tools.rs"
// ============================================================================
//! The built-in tools, called through the registry, with a real sandbox.
#![cfg(target_os = "linux")]

mod common;

use common::{n, s, Rig};
use midman_tools::{Status, Value};
use std::fmt::Write as _;
use std::os::unix::fs::symlink;

fn rig(name: &str) -> Rig {
    Rig::plain(name, 10_000, 1 << 20, 100_000)
}

#[test]
fn shell_runs_a_command_and_shows_the_status_and_both_streams() {
    let mut r = rig("sh-basic");
    let out = r.shell("echo out; echo err >&2; echo more");
    assert_eq!((out.status, out.exit_status), (Status::Ok, Some(0)));
    assert_eq!(out.text, "exit status: 0\n--- stdout ---\nout\nmore\n--- stderr ---\nerr\n");
    // Only the stream that has something is shown, and a missing final newline is added.
    assert_eq!(r.shell("printf abc").text, "exit status: 0\n--- stdout ---\nabc\n");
    assert_eq!(r.shell("printf oops >&2").text, "exit status: 0\n--- stderr ---\noops\n");
    assert_eq!(r.shell("true").text, "exit status: 0\n(no output)");
}

#[test]
fn a_command_that_fails_is_a_result_the_model_reads_not_a_failure_of_the_tool() {
    let mut r = rig("sh-exit");
    let out = r.shell("echo nope >&2; exit 3");
    assert_eq!((out.status, out.exit_status), (Status::Ok, Some(3)));
    assert!(out.text.starts_with("exit status: 3\n"), "{}", out.text);
    assert_eq!(r.shell("exit 0").exit_status, Some(0));
    assert_eq!(r.shell("no-such-command-xyz").exit_status, Some(127));
    // The status of a command that was ended by a signal, as the shell reports it, gets a hint.
    let out = r.shell("sh -c 'kill -9 $$'; echo after");
    assert_eq!(out.exit_status, Some(0));
    let hint = r.shell("exit 137");
    assert!(hint.text.contains("ended by signal 9 (SIGKILL)"), "{}", hint.text);
    assert!(!r.shell("exit 128").text.contains("signal"));
    assert!(r.shell("exit 129").text.contains("ended by signal 1"));
    assert!(r.shell("exit 192").text.contains("ended by signal 64"));
    assert!(!r.shell("exit 193").text.contains("signal"));
}

#[test]
fn files_stay_between_calls_and_variables_and_the_directory_do_not() {
    let mut r = rig("sh-state");
    r.shell("echo data > note.txt; export KEPT=1; cd /");
    let out = r.shell("echo \"[$KEPT]\"; pwd; cat note.txt");
    assert!(out.text.contains("[]"), "a variable carried over: {}", out.text);
    assert!(out.text.contains(r.workspace.path().to_str().unwrap()), "{}", out.text);
    assert!(out.text.contains("data"));
    assert_eq!(r.workspace.read_file("note.txt", 100).unwrap(), b"data\n");
}

#[test]
fn the_command_is_one_argument_nothing_is_interpolated_by_the_tool() {
    let mut r = rig("sh-text");
    let tricky =
        "echo 'a \"b\" $(echo no) `x`' \"\\$HOME\"; printf '%s\\n' line1\nprintf 'line2\\n'";
    let out = r.shell(tricky);
    assert!(out.text.contains("a \"b\" $(echo no) `x` $HOME"), "{}", out.text);
    assert!(out.text.contains("line1\nline2"), "{}", out.text);
}

#[test]
fn the_shell_can_be_chosen() {
    let mut r = rig("sh-which");
    let bash = r
        .call("shell", &[("command", s("echo \"[${BASH_VERSION:-none}]\"")), ("shell", s("bash"))]);
    assert!(!bash.text.contains("[none]"), "{}", bash.text);
    let sh =
        r.call("shell", &[("command", s("echo \"[${BASH_VERSION:-none}]\"")), ("shell", s("sh"))]);
    assert!(sh.text.contains("[none]"), "{}", sh.text);
    // Left out, it is bash.
    let default = r.shell("echo \"[${BASH_VERSION:-none}]\"");
    assert!(!default.text.contains("[none]"), "{}", default.text);
    let bad = r.call("shell", &[("command", s("true")), ("shell", s("zsh"))]);
    assert_eq!(bad.status, Status::InvalidArguments);
    assert!(bad.text.contains("one of \"bash\", \"sh\""), "{}", bad.text);
}

#[test]
fn the_limits_of_the_sandbox_end_a_command_and_the_result_says_which() {
    let mut r = Rig::plain("sh-limits", 800, 2000, 100_000);
    let out = r.shell("echo started; sleep 30");
    assert_eq!(out.status, Status::TimedOut);
    assert!(
        out.text.contains("longer than the limit of 0 seconds") || out.text.contains("limit of"),
        "{}",
        out.text
    );
    assert!(out.text.contains("started"), "what was printed before is kept: {}", out.text);
    let out = r.shell("yes");
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("more than 2000 bytes to standard output"), "{}", out.text);
    let out = r.shell("exec sh -c 'kill -11 $$'");
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("signal 11 (SIGSEGV"), "{}", out.text);
}

#[test]
fn a_shell_the_policy_does_not_allow_is_refused() {
    use midman_sandbox::{Backend, Network, Policy};
    let mut policy = Policy::new(&["bash"]);
    policy.network = Network::Allowed;
    let mut r =
        Rig::with("sh-denied", policy, Backend::Plain, common::limits(5000, 1 << 20), 10_000)
            .unwrap();
    assert!(r.shell("echo ok").is_ok());
    let out = r.call("shell", &[("command", s("echo no")), ("shell", s("sh"))]);
    assert_eq!(out.status, Status::Denied);
    assert!(out.text.contains("`sh` is not allowed"), "{}", out.text);
}

#[test]
fn read_file_numbers_the_lines_and_reads_in_parts() {
    let mut r = rig("read");
    let mut content = String::new();
    for i in 1..=10 {
        writeln!(content, "line {i}").unwrap();
    }
    r.workspace.write_file("f.txt", content.as_bytes()).unwrap();
    let all = r.call("read_file", &[("path", s("f.txt"))]);
    assert_eq!(all.status, Status::Ok);
    assert!(
        all.text.starts_with("f.txt: lines 1 to 10 of 10\n1\tline 1\n2\tline 2\n"),
        "{}",
        all.text
    );
    assert!(all.text.ends_with("10\tline 10\n") && !all.text.contains("more lines"));
    let part =
        r.call("read_file", &[("path", s("f.txt")), ("start_line", n(4)), ("max_lines", n(3))]);
    assert_eq!(part.text, "f.txt: lines 4 to 6 of 10\n4\tline 4\n5\tline 5\n6\tline 6\n[4 more lines: use start_line=7]\n");
    let last = r.call("read_file", &[("path", s("f.txt")), ("start_line", n(10))]);
    assert_eq!(last.text, "f.txt: lines 10 to 10 of 10\n10\tline 10\n");
    let past = r.call("read_file", &[("path", s("f.txt")), ("start_line", n(11))]);
    assert_eq!(past.status, Status::Failed);
    assert!(past.text.contains("10 lines") && past.text.contains("start_line 11"), "{}", past.text);
}

#[test]
fn read_file_handles_empty_binary_missing_and_unsafe_paths() {
    let mut r = rig("read-odd");
    r.workspace.write_file("empty", b"").unwrap();
    assert_eq!(r.call("read_file", &[("path", s("empty"))]).text, "empty: empty file");
    r.workspace.write_file("bin", b"ok\xff\xfe\nnext\n").unwrap();
    let out = r.call("read_file", &[("path", s("bin"))]);
    assert!(
        out.text.contains("not valid UTF-8") && out.text.contains("1\tok\u{FFFD}\u{FFFD}"),
        "{}",
        out.text
    );
    r.workspace.write_file("d/inner", b"x").unwrap();
    for (path, needle) in [
        ("missing", "reading `missing`"),
        ("d", "not a regular file"),
        ("../x", "leaves the scratch directory"),
        ("/etc/passwd", "is absolute"),
    ] {
        let out = r.call("read_file", &[("path", s(path))]);
        assert_eq!(out.status, Status::Failed, "{path}");
        assert!(out.text.contains(needle), "{path}: {}", out.text);
    }
    let big = vec![b'x'; (1 << 20) + 1];
    r.workspace.write_file("big", &big).unwrap();
    assert!(r.call("read_file", &[("path", s("big"))]).text.contains("over the limit"));
}

#[test]
fn read_file_is_not_led_through_a_link_a_command_made() {
    let mut r = rig("read-link");
    let outside = common::root("read-link-outside");
    std::fs::write(outside.join("secret.txt"), "host-only").unwrap();
    r.shell(&format!("ln -s {0}/secret.txt direct; ln -s {0} dir", outside.display()));
    for path in ["direct", "dir/secret.txt"] {
        let out = r.call("read_file", &[("path", s(path))]);
        assert_eq!(out.status, Status::Failed, "{path}");
        assert!(out.text.contains("passes through a link"), "{}", out.text);
        assert!(!out.text.contains("host-only"));
    }
}

#[test]
fn write_file_creates_replaces_and_makes_directories() {
    let mut r = rig("write");
    let out = r.call("write_file", &[("path", s("a/b/c.txt")), ("content", s("one"))]);
    assert_eq!(out.text, "created a/b/c.txt (3 bytes)");
    let out = r.call("write_file", &[("path", s("a/b/c.txt")), ("content", s("three"))]);
    assert_eq!(out.text, "replaced a/b/c.txt (5 bytes)");
    assert_eq!(r.workspace.read_file("a/b/c.txt", 100).unwrap(), b"three");
    assert_eq!(
        r.call("write_file", &[("path", s("e")), ("content", s(""))]).text,
        "created e (0 bytes)"
    );
    // What was written is there for the next command.
    assert_eq!(r.shell("cat a/b/c.txt").text, "exit status: 0\n--- stdout ---\nthree\n");
    // Quotes, newlines and unicode survive the trip through JSON.
    let tricky = "line \"1\"\n\ttab \\ back é \u{1F980}\n";
    r.call("write_file", &[("path", s("t.txt")), ("content", s(tricky))]);
    assert_eq!(r.workspace.read_file("t.txt", 100).unwrap(), tricky.as_bytes());
}

#[test]
fn write_file_refuses_what_it_should() {
    let mut r = rig("write-no");
    let outside = common::root("write-no-outside");
    std::fs::write(outside.join("secret.txt"), "host-only").unwrap();
    symlink(outside.join("secret.txt"), r.workspace.path().join("link")).unwrap();
    symlink(&outside, r.workspace.path().join("dir")).unwrap();
    r.workspace.write_file("real/f", b"x").unwrap();
    for (path, needle) in [
        ("link", "passes through a link"),
        ("dir/new.txt", "passes through a link"),
        ("../x", "leaves the scratch directory"),
        ("/tmp/x", "is absolute"),
        ("real", "not a regular file"),
        ("real/f/g", "not a directory"),
    ] {
        let out = r.call("write_file", &[("path", s(path)), ("content", s("PWNED"))]);
        assert_eq!(out.status, Status::Failed, "{path}");
        assert!(out.text.contains(needle), "{path}: {}", out.text);
    }
    assert_eq!(std::fs::read(outside.join("secret.txt")).unwrap(), b"host-only");
    assert!(!outside.join("new.txt").exists());
    let big = "x".repeat((1 << 20) + 1);
    let out = r.call("write_file", &[("path", s("big")), ("content", s(&big))]);
    assert_eq!(out.status, Status::InvalidArguments);
    assert!(
        out.text.contains("over the limit of 1048576"),
        "{}",
        &out.text[..200.min(out.text.len())]
    );
}

#[test]
fn list_dir_sorts_and_says_what_each_entry_is() {
    let mut r = rig("list");
    assert_eq!(r.call("list_dir", &[]).text, ".: empty directory");
    r.workspace.write_file("b.txt", b"12345").unwrap();
    r.workspace.write_file("a.txt", b"").unwrap();
    r.workspace.write_file("sub/x", b"x").unwrap();
    symlink("a.txt", r.workspace.path().join("m-link")).unwrap();
    let out = r.call("list_dir", &[]);
    assert_eq!(
        out.text,
        ".: 4 entries\nfile  a.txt  (0 bytes)\nfile  b.txt  (5 bytes)\nlink  m-link\ndir   sub/\n"
    );
    assert_eq!(
        r.call("list_dir", &[("path", s("sub"))]).text,
        "sub: 1 entries\nfile  x  (1 bytes)\n"
    );
    for (path, needle) in [
        ("nope", "listing"),
        ("a.txt", "not a directory"),
        ("../x", "leaves"),
        ("m-link/x", "passes through a link"),
    ] {
        let out = r.call("list_dir", &[("path", s(path))]);
        assert_eq!(out.status, Status::Failed, "{path}");
        assert!(out.text.contains(needle), "{path}: {}", out.text);
    }
}

#[test]
fn list_dir_says_when_there_are_more_entries_than_it_shows() {
    let mut r = rig("list-many");
    for i in 0..520 {
        r.workspace.write_file(&format!("f{i:04}"), b"").unwrap();
    }
    let out = r.call("list_dir", &[]);
    assert!(
        out.text.starts_with(".: 500 entries shown, there are more (the limit is 500)\n"),
        "{}",
        &out.text[..80]
    );
    assert!(out.text.contains("f0499") && !out.text.contains("f0500"));
}

#[test]
fn replace_in_file_changes_one_exact_match_and_says_where() {
    let mut r = rig("replace");
    r.workspace
        .write_file("code.rs", b"fn main() {\n    let x = 1;\n    println!(\"{x}\");\n}\n")
        .unwrap();
    let out = r.call(
        "replace_in_file",
        &[("path", s("code.rs")), ("old", s("let x = 1;")), ("new", s("let x = 2;"))],
    );
    assert_eq!(out.text, "replaced 1 occurrence in code.rs at line 2");
    assert_eq!(
        r.workspace.read_file("code.rs", 1000).unwrap(),
        b"fn main() {\n    let x = 2;\n    println!(\"{x}\");\n}\n"
    );
    // Several lines, with the indentation as it is.
    let out = r.call(
        "replace_in_file",
        &[
            ("path", s("code.rs")),
            ("old", s("    let x = 2;\n    println!(\"{x}\");\n")),
            ("new", s("    println!(\"two\");\n")),
        ],
    );
    assert_eq!(out.text, "replaced 1 occurrence in code.rs at line 2");
    assert_eq!(
        r.workspace.read_file("code.rs", 1000).unwrap(),
        b"fn main() {\n    println!(\"two\");\n}\n"
    );
    // An empty new text deletes.
    r.call(
        "replace_in_file",
        &[("path", s("code.rs")), ("old", s("    println!(\"two\");\n")), ("new", s(""))],
    );
    assert_eq!(r.workspace.read_file("code.rs", 1000).unwrap(), b"fn main() {\n}\n");
}

#[test]
fn replace_in_file_changes_nothing_when_the_match_is_not_exactly_one() {
    let mut r = rig("replace-no");
    let original = b"a b a\nc\n";
    r.workspace.write_file("f.txt", original).unwrap();
    let none =
        r.call("replace_in_file", &[("path", s("f.txt")), ("old", s("zzz")), ("new", s("y"))]);
    assert_eq!(none.status, Status::Failed);
    assert!(
        none.text.contains("was not found in f.txt") && none.text.contains("Nothing was changed"),
        "{}",
        none.text
    );
    let many = r.call("replace_in_file", &[("path", s("f.txt")), ("old", s("a")), ("new", s("y"))]);
    assert_eq!(many.status, Status::Failed);
    assert!(
        many.text.contains("occurs 2 times") && many.text.contains("Nothing was changed"),
        "{}",
        many.text
    );
    let same = r.call("replace_in_file", &[("path", s("f.txt")), ("old", s("a")), ("new", s("a"))]);
    assert!(same.text.contains("the same"), "{}", same.text);
    let spaces =
        r.call("replace_in_file", &[("path", s("f.txt")), ("old", s("a  b")), ("new", s("y"))]);
    assert!(spaces.text.contains("not found"), "whitespace must match exactly");
    assert_eq!(r.workspace.read_file("f.txt", 100).unwrap(), original);
    // Overlapping matches count as the occurrences they are not: "aa" in "aaa" is found once.
    r.workspace.write_file("g.txt", b"aaa").unwrap();
    let out = r.call("replace_in_file", &[("path", s("g.txt")), ("old", s("aa")), ("new", s("b"))]);
    assert!(out.is_ok(), "{}", out.text);
    assert_eq!(r.workspace.read_file("g.txt", 100).unwrap(), b"ba");
    // Not text, missing, empty `old`, unsafe path.
    r.workspace.write_file("bin", b"\xff\xfe").unwrap();
    assert!(r
        .call("replace_in_file", &[("path", s("bin")), ("old", s("x")), ("new", s("y"))])
        .text
        .contains("not valid UTF-8"));
    assert_eq!(
        r.call("replace_in_file", &[("path", s("missing")), ("old", s("x")), ("new", s("y"))])
            .status,
        Status::Failed
    );
    let empty_old =
        r.call("replace_in_file", &[("path", s("f.txt")), ("old", s("")), ("new", s("y"))]);
    assert_eq!(empty_old.status, Status::InvalidArguments);
    assert!(empty_old.text.contains("`old`: must not be empty"), "{}", empty_old.text);
    assert_eq!(
        r.call("replace_in_file", &[("path", s("../x")), ("old", s("x")), ("new", s("y"))]).status,
        Status::Failed
    );
}

#[test]
fn arguments_are_checked_and_the_reply_says_how_to_put_them_right() {
    let mut r = rig("args");
    let out =
        r.call("read_file", &[("path", s("f")), ("max_lines", n(5000)), ("start_line", s("1"))]);
    assert_eq!(out.status, Status::InvalidArguments);
    assert!(out.text.contains("`max_lines`: 5000 is outside the range 1 to 2000"), "{}", out.text);
    assert!(
        out.text
            .contains("`start_line`: expected integer from 1 to 10000000, got the string \"1\""),
        "{}",
        out.text
    );
    assert!(out.text.contains("- path (string, 1 to 4096 bytes, required)"), "{}", out.text);
    let out = r.call("shell", &[]);
    assert!(out.text.contains("`command`: is required"), "{}", out.text);
    let out = r.call("list_dir", &[("dir", s("."))]);
    assert!(
        out.text.contains("`dir`: is not a parameter (the parameters are: path)"),
        "{}",
        out.text
    );
    let out = r.call("nothing", &[]);
    assert_eq!(out.status, Status::UnknownTool);
    assert!(
        out.text.contains("shell, read_file, write_file, list_dir, replace_in_file"),
        "{}",
        out.text
    );
}

#[test]
fn the_prompt_shows_all_six_tools_with_their_parameters() {
    let r = rig("prompt");
    let text = r.registry.prompt_text();
    for tool in [
        "### shell",
        "### read_file",
        "### write_file",
        "### list_dir",
        "### replace_in_file",
        "### apply_patch",
    ] {
        assert!(text.contains(tool), "missing {tool}");
    }
    assert!(text.contains("- command (string, 1 to 16384 bytes, required)"));
    assert!(text.contains("- shell (one of \"bash\", \"sh\", optional, default \"bash\")"));
    assert!(text.contains("- max_lines (integer from 1 to 2000, optional, default 200)"));
    assert!(text.contains("- path (string, at most 4096 bytes, optional, default \".\")"));
    assert_eq!(
        r.registry.names(),
        vec!["shell", "read_file", "write_file", "list_dir", "replace_in_file", "apply_patch"]
    );
}

#[test]
fn a_big_result_is_cut_in_the_middle_for_the_model_and_the_call_is_recorded() {
    let mut r = Rig::plain("cut", 10_000, 1 << 20, 2000);
    let out = r.shell("seq 1 50000");
    assert!(out.is_ok() && out.text.len() <= 2000, "{} bytes", out.text.len());
    assert!(out.text.starts_with("exit status: 0\n--- stdout ---\n1\n2\n"), "{}", &out.text[..40]);
    assert!(
        out.text.contains("bytes omitted") && out.text.trim_end().ends_with("50000"),
        "the end of the output must be kept"
    );
    let rec = r.registry.records().last().unwrap();
    assert!(rec.truncated && rec.tool == "shell" && rec.result_bytes == out.text.len());
}

#[test]
fn calls_are_recorded_with_their_status() {
    let mut r = rig("records");
    r.shell("true");
    r.shell("exit 2");
    r.call("read_file", &[("path", s("missing"))]);
    r.call("nothing", &[]);
    r.call("shell", &[]);
    let seen: Vec<(String, Status)> =
        r.registry.records().iter().map(|c| (c.tool.clone(), c.status)).collect();
    assert_eq!(
        seen,
        vec![
            ("shell".to_string(), Status::Ok),
            ("shell".to_string(), Status::Ok),
            ("read_file".to_string(), Status::Failed),
            ("nothing".to_string(), Status::UnknownTool),
            ("shell".to_string(), Status::InvalidArguments)
        ]
    );
    assert!(r.registry.records().iter().all(|c| c.result_bytes > 0));
}

#[test]
fn a_small_job_from_start_to_finish_with_only_the_tools() {
    // What an agent would do: write a script, run it, see it fail, read it, fix it, run it.
    let mut r = rig("scenario");
    r.call("write_file", &[("path", s("count.sh")), ("content", s("#!/bin/bash\nfor i in 1 2 3; do\n  echo $((i * 2))\ndone\necho total $((i + j))\n"))]);
    let first = r.shell("bash count.sh");
    assert_eq!(first.exit_status, Some(0));
    assert!(first.text.contains("2\n4\n6\ntotal 3"), "{}", first.text);
    let shown = r.call("read_file", &[("path", s("count.sh"))]);
    assert!(shown.text.contains("5\techo total $((i + j))"), "{}", shown.text);
    let fixed = r.call(
        "replace_in_file",
        &[("path", s("count.sh")), ("old", s("$((i + j))")), ("new", s("$((i * 100))"))],
    );
    assert_eq!(fixed.text, "replaced 1 occurrence in count.sh at line 5");
    let second = r.shell("bash count.sh | tail -1");
    assert!(second.text.contains("total 300"), "{}", second.text);
    let listing = r.call("list_dir", &[]);
    assert!(listing.text.contains("file  count.sh"), "{}", listing.text);
    assert_eq!(r.registry.records().len(), 6);
}

#[test]
fn a_value_that_is_not_a_string_where_a_string_is_wanted_is_told_what_it_was() {
    let mut r = rig("types");
    let out = r.call("write_file", &[("path", s("f")), ("content", Value::Array(vec![s("a")]))]);
    assert_eq!(out.status, Status::InvalidArguments);
    assert!(
        out.text
            .contains("`content`: expected string, at most 1048576 bytes, got an array of 1 items"),
        "{}",
        &out.text[..250.min(out.text.len())]
    );
    let out = r.call("read_file", &[("path", Value::Null)]);
    assert!(
        out.text.contains("`path`: expected string, 1 to 4096 bytes, got null"),
        "{}",
        out.text
    );
}
