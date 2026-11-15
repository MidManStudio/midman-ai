// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/bubblewrap.rs"
// ============================================================================
//! The tools with the bubblewrap backend, with the real kernel.
//!
//! They need `bwrap` and permission to make namespaces. Where that is missing they say
//! "skipped" on standard error and pass, unless `MIDMAN_REQUIRE_BWRAP` is set, in which case
//! they fail with the reason.
#![cfg(target_os = "linux")]

mod common;

use common::{s, Rig};
use midman_sandbox::{Backend, Policy};
use midman_tools::Status;
use std::net::TcpListener;

/// A rig on bubblewrap, or `None` (after saying why) where it cannot be made.
fn rig(name: &str, wall_ms: u64, output: usize) -> Option<Rig> {
    match Rig::with(
        name,
        Policy::new(&["bash", "sh"]),
        Backend::Bubblewrap,
        common::limits(wall_ms, output),
        100_000,
    ) {
        Ok(rig) => Some(rig),
        Err(reason) => {
            assert!(
                std::env::var_os("MIDMAN_REQUIRE_BWRAP").is_none(),
                "bubblewrap is required here but does not work: {reason}"
            );
            eprintln!("skipped: bubblewrap does not work here: {reason}");
            None
        }
    }
}

#[test]
fn the_file_tools_and_the_shell_see_the_same_directory_which_is_work_inside() {
    let Some(mut r) = rig("bw-share", 10_000, 1 << 20) else { return };
    r.call("write_file", &[("path", s("in/a.txt")), ("content", s("from the file tool\n"))]);
    let out = r.shell("pwd; cat in/a.txt; echo from the shell > out.txt");
    assert_eq!(out.exit_status, Some(0), "{}", out.text);
    assert!(out.text.contains("/work\nfrom the file tool"), "{}", out.text);
    let read = r.call("read_file", &[("path", s("out.txt"))]);
    assert!(read.text.contains("1\tfrom the shell"), "{}", read.text);
    let list = r.call("list_dir", &[]);
    assert!(
        list.text.contains("dir   in/") && list.text.contains("file  out.txt"),
        "{}",
        list.text
    );
    let edit = r.call(
        "replace_in_file",
        &[("path", s("out.txt")), ("old", s("shell")), ("new", s("sandbox"))],
    );
    assert!(edit.is_ok(), "{}", edit.text);
    assert_eq!(r.shell("cat out.txt").text, "exit status: 0\n--- stdout ---\nfrom the sandbox\n");
}

#[test]
fn the_shell_cannot_see_the_host_or_use_the_network() {
    std::env::set_var("MIDMAN_TOOLS_SECRET", "must-not-leak");
    let Some(mut r) = rig("bw-host", 10_000, 1 << 20) else { return };
    let host = common::root("bw-host-secret");
    std::fs::write(host.join("secret.txt"), "host-only").unwrap();
    let out = r.shell(&format!("cat {}/secret.txt", host.display()));
    assert_eq!(out.status, Status::Ok);
    assert_ne!(out.exit_status, Some(0));
    assert!(out.text.contains("No such file"), "{}", out.text);
    for dir in ["/home", "/root", "/etc", "/var"] {
        assert_ne!(r.shell(&format!("ls {dir}")).exit_status, Some(0), "{dir} is visible");
    }
    assert!(!r.shell("env").text.contains("must-not-leak"));
    // The network: a listener of the host cannot be reached.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let port = listener.local_addr().unwrap().port();
    let out = r.shell(&format!("exec 3<>/dev/tcp/127.0.0.1/{port}"));
    assert_ne!(out.exit_status, Some(0), "the shell reached a host listener: {}", out.text);
    assert!(listener.accept().is_err());
}

#[test]
fn a_link_made_by_the_shell_does_not_lead_the_file_tools_out() {
    let Some(mut r) = rig("bw-link", 10_000, 1 << 20) else { return };
    let host = common::root("bw-link-outside");
    std::fs::write(host.join("secret.txt"), "host-only").unwrap();
    // The path does not exist inside the sandbox, but a link to it can be made, and is there
    // afterwards for the tools to meet.
    let made = r.shell(&format!("ln -s {0} out; ln -s {0}/secret.txt secret-link", host.display()));
    assert_eq!(made.exit_status, Some(0), "{}", made.text);
    for (tool, args) in [
        ("read_file", vec![("path", s("secret-link"))]),
        ("read_file", vec![("path", s("out/secret.txt"))]),
        ("write_file", vec![("path", s("out/new.txt")), ("content", s("PWNED"))]),
        ("list_dir", vec![("path", s("out"))]),
        (
            "replace_in_file",
            vec![("path", s("secret-link")), ("old", s("host")), ("new", s("PWNED"))],
        ),
    ] {
        let out = r.call(tool, &args);
        assert_eq!(out.status, Status::Failed, "{tool}: {}", out.text);
        assert!(out.text.contains("passes through a link"), "{tool}: {}", out.text);
    }
    assert_eq!(std::fs::read(host.join("secret.txt")).unwrap(), b"host-only");
    assert!(!host.join("new.txt").exists());
}

#[test]
fn the_limits_hold_through_the_tools() {
    let Some(mut r) = rig("bw-limits", 800, 2000) else { return };
    assert_eq!(r.shell("sleep 30").status, Status::TimedOut);
    let out = r.shell("yes");
    assert_eq!(out.status, Status::Failed);
    assert!(out.text.contains("more than 2000 bytes to standard output"), "{}", out.text);
    assert_eq!(r.shell("exit 5").exit_status, Some(5));
    // A command that is ended by a signal inside bubblewrap comes back as 128 plus the signal,
    // and the result says what that means.
    let out = r.shell("kill -9 $$");
    assert!(out.text.contains("signal 9") || out.status == Status::Failed, "{}", out.text);
}
