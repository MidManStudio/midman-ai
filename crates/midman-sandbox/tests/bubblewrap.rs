// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "tests/bubblewrap.rs"
// ============================================================================
//! The bubblewrap backend, with real processes and the real kernel.
//!
//! These tests need `bwrap` and permission to make namespaces. Where that is missing they say
//! "skipped" on standard error and pass, unless the variable `MIDMAN_REQUIRE_BWRAP` is set, in
//! which case they fail with the reason. A run that is meant to prove the isolation sets it.
#![cfg(target_os = "linux")]

mod common;

use common::{entries, gone, limits, scratch_root, sh};
use midman_sandbox::{Backend, Finish, Limits, Network, Policy, Sandbox, Spec, Stream, Workspace};
use std::collections::BTreeSet;
use std::net::TcpListener;
use std::time::{Duration, Instant};

/// A bubblewrap sandbox, or `None` (after saying why) when this machine cannot make one.
fn bubblewrap(policy: Policy, limits: Limits) -> Option<Sandbox> {
    match Sandbox::new(policy, limits, Backend::Bubblewrap) {
        Ok(sandbox) => Some(sandbox),
        Err(error) => {
            assert!(
                std::env::var_os("MIDMAN_REQUIRE_BWRAP").is_none(),
                "bubblewrap is required here but does not work: {error}"
            );
            eprintln!("skipped: bubblewrap does not work here: {error}");
            None
        }
    }
}

fn lines(text: &str) -> Vec<String> {
    text.lines().map(str::to_string).collect()
}

#[test]
fn inside_the_sandbox_the_world_is_small() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(10_000)) else { return };
    let out = sandbox.run(&sh("pwd; echo HOME=$HOME; echo TMPDIR=$TMPDIR; ls /", &[])).unwrap();
    assert!(out.success(), "{out:?}");
    let got = lines(&out.stdout_text());
    assert_eq!(&got[..3], &["/work", "HOME=/work", "TMPDIR=/tmp"]);
    let root: BTreeSet<&str> = got[3..].iter().map(String::as_str).collect();
    let expected: BTreeSet<&str> =
        ["bin", "dev", "lib", "lib64", "proc", "sbin", "tmp", "usr", "work"].into_iter().collect();
    assert_eq!(root, expected, "the root of the sandbox holds more or less than it should");
}

#[test]
fn the_host_is_not_there() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "cat", "ls"]), limits(10_000)) else {
        return;
    };
    let dir = scratch_root("host-secret");
    let secret = dir.join("secret.txt");
    std::fs::write(&secret, "host-only").unwrap();
    let out = sandbox.run(&Spec::new("cat", &[secret.to_str().unwrap()])).unwrap();
    assert!(matches!(out.finish, Finish::Exited(c) if c != 0), "{out:?}");
    assert!(out.stdout.is_empty());
    assert!(out.stderr_text().contains("No such file"), "{}", out.stderr_text());
    for path in ["/home", "/root", "/etc", "/var", "/opt", "/mnt"] {
        let out = sandbox.run(&Spec::new("ls", &[path])).unwrap();
        assert!(matches!(out.finish, Finish::Exited(c) if c != 0), "{path} is visible: {out:?}");
    }
}

#[test]
fn usr_is_read_only_and_the_scratch_and_tmp_are_writable() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(10_000)) else { return };
    let script = "echo x > /usr/probe 2>/dev/null; echo $?; echo y > /work/out.txt; echo $?; echo z > /tmp/t; echo $?; echo w > /probe 2>/dev/null; echo $?";
    let out = sandbox.run(&sh(script, &[])).unwrap();
    let codes = lines(&out.stdout_text());
    assert_eq!(codes.len(), 4, "{out:?}");
    assert_ne!(codes[0], "0", "/usr was written");
    assert_eq!(codes[1], "0");
    assert_eq!(codes[2], "0");
    assert_ne!(codes[3], "0", "the root was written");
}

#[test]
fn the_private_tmp_has_the_size_it_was_given_and_the_root_has_no_room_at_all() {
    let limits = Limits { tmp_bytes: Some(1 << 20), file_bytes: None, ..limits(10_000) };
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "dd", "df"]), limits) else { return };
    // Writing 4 MiB into a tmpfs of 1 MiB must fail, and 512 KiB must fit.
    let script = "dd if=/dev/zero of=/tmp/big bs=1k count=4096 2>/dev/null; echo big=$?; rm -f /tmp/big; dd if=/dev/zero of=/tmp/ok bs=1k count=512 2>/dev/null; echo ok=$?; df -k /tmp | tail -1 | tr -s ' ' | cut -d' ' -f2";
    let out = sandbox.run(&sh(script, &[])).unwrap();
    let got = lines(&out.stdout_text());
    assert_eq!(got.len(), 3, "{out:?}");
    assert_ne!(got[0], "big=0", "a file larger than /tmp was written");
    assert_eq!(got[1], "ok=0");
    assert_eq!(got[2], "1024", "the size of /tmp is not what was asked");
}

#[test]
fn files_given_to_the_command_are_in_its_work_directory_and_nothing_stays_on_the_host() {
    let root = scratch_root("bw-files");
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "cat"]), limits(10_000)) else { return };
    let sandbox = sandbox.with_scratch_root(&root).unwrap();
    let mut spec = sh("cat a.txt dir/b.txt; echo made > made.txt; echo marker > /tmp/marker", &[]);
    spec.files = vec![("a.txt".into(), b"one\n".to_vec()), ("dir/b.txt".into(), b"two\n".to_vec())];
    let out = sandbox.run(&spec).unwrap();
    assert!(out.success(), "{out:?}");
    assert_eq!(out.stdout_text(), "one\ntwo\n");
    assert_eq!(entries(&root), 0, "the scratch directory was not removed");
    assert!(!std::path::Path::new("/tmp/marker").exists(), "the sandbox's /tmp is the host's");
}

#[test]
fn the_environment_is_exactly_the_one_given() {
    std::env::set_var("MIDMAN_TEST_SECRET_BW", "must-not-leak");
    let Some(sandbox) = bubblewrap(Policy::new(&["env"]), limits(10_000)) else { return };
    let mut spec = Spec::new("env", &[]);
    spec.env.insert("EXTRA".into(), "1".into());
    let out = sandbox.run(&spec).unwrap();
    assert!(out.success(), "{out:?}");
    let names: BTreeSet<String> =
        out.stdout_text().lines().filter_map(|l| l.split('=').next()).map(str::to_string).collect();
    assert_eq!(
        names,
        ["EXTRA", "HOME", "PATH", "PWD", "TMPDIR"].iter().map(|s| s.to_string()).collect()
    );
    assert!(!out.stdout_text().contains("must-not-leak"));
}

#[test]
fn the_network_is_gone_unless_the_policy_allows_it() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port().to_string();
    listener.set_nonblocking(true).unwrap();
    let connect = Spec::new("bash", &["-c", "exec 3<>/dev/tcp/127.0.0.1/$0", &port]);

    let Some(denied) = bubblewrap(Policy::new(&["bash", "sh"]), limits(10_000)) else { return };
    let out = denied.run(&connect).unwrap();
    assert!(
        matches!(out.finish, Finish::Exited(c) if c != 0),
        "a denied sandbox connected: {out:?}"
    );
    assert!(listener.accept().is_err(), "the listener of the host was reached");
    // Only the loopback interface exists, and it is a different one.
    let out = denied.run(&sh("tail -n +3 /proc/net/dev | wc -l", &[])).unwrap();
    assert_eq!(out.stdout_text().trim(), "1", "{out:?}");

    let mut allowed_policy = Policy::new(&["bash"]);
    allowed_policy.network = Network::Allowed;
    let allowed = bubblewrap(allowed_policy, limits(10_000)).unwrap();
    let out = allowed.run(&connect).unwrap();
    assert!(out.success(), "an allowed sandbox could not connect: {out:?}");
    let deadline = Instant::now() + Duration::from_secs(2);
    let mut accepted = false;
    while Instant::now() < deadline && !accepted {
        accepted = listener.accept().is_ok();
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(accepted, "the listener of the host saw no connection");
}

#[test]
fn the_command_has_a_process_namespace_of_its_own_and_no_capabilities() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "grep", "ls", "test"]), limits(10_000))
    else {
        return;
    };
    let out = sandbox.run(&sh("ls /proc | grep -c '^[0-9][0-9]*$'", &[])).unwrap();
    let count: usize = out.stdout_text().trim().parse().unwrap_or(usize::MAX);
    assert!(count <= 6, "the command sees {count} processes: {out:?}");
    let me = std::process::id().to_string();
    let out = sandbox.run(&sh("test -e \"/proc/$1\"", &[&me])).unwrap();
    assert!(matches!(out.finish, Finish::Exited(c) if c != 0), "a process of the host is visible");
    let out = sandbox.run(&sh("grep CapEff /proc/self/status", &[])).unwrap();
    assert!(out.stdout_text().trim_end().ends_with("0000000000000000"), "{out:?}");
}

#[test]
fn a_timeout_ends_every_process_in_the_namespace() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(500)) else { return };
    let started = Instant::now();
    let out = sandbox.run(&sh("sleep 31337 & sleep 31337 & wait", &[])).unwrap();
    assert_eq!(out.finish, Finish::TimedOut);
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(gone("31337"), "processes of the sandbox survived");
}

#[test]
fn a_job_left_in_the_background_dies_with_the_command() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(20_000)) else { return };
    let started = Instant::now();
    let out = sandbox.run(&sh("sleep 31339 > /dev/null 2>&1 & echo done", &[])).unwrap();
    assert_eq!(out.stdout_text(), "done\n");
    assert!(started.elapsed() < Duration::from_secs(5));
    assert!(gone("31339"));
}

#[test]
fn a_process_that_tries_to_leave_the_group_still_dies_with_the_namespace() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(20_000)) else { return };
    let started = Instant::now();
    let out = sandbox.run(&sh("echo hi; setsid sleep 31341 & sleep 0.3; echo bye", &[])).unwrap();
    assert_eq!(out.finish, Finish::Exited(0));
    assert_eq!(out.stdout_text(), "hi\nbye\n");
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    assert!(gone("31341"), "a process escaped the namespace");
    assert!(!out
        .events
        .iter()
        .any(|e| matches!(e.kind, midman_sandbox::EventKind::StreamStillOpen(_))));
}

#[test]
fn read_only_paths_are_shown_read_only_and_a_missing_one_is_skipped() {
    let dir = scratch_root("bw-ro");
    std::fs::write(dir.join("data.txt"), "visible").unwrap();
    let mut policy = Policy::new(&["sh", "cat"]);
    policy.read_only_paths = vec![dir.clone(), "/no/such/dir/for/the/test".into()];
    let Some(sandbox) = bubblewrap(policy, limits(10_000)) else { return };
    let path = dir.join("data.txt");
    let out = sandbox.run(&Spec::new("cat", &[path.to_str().unwrap()])).unwrap();
    assert_eq!(out.stdout_text(), "visible");
    let script = "echo x > \"$1/new.txt\" 2>/dev/null; echo $?";
    let out = sandbox.run(&sh(script, &[dir.to_str().unwrap()])).unwrap();
    assert_ne!(out.stdout_text().trim(), "0", "a read-only path was written");
    assert!(!dir.join("new.txt").exists());
}

#[test]
fn limits_output_caps_and_exit_codes_work_through_bubblewrap() {
    let limits = Limits { max_output_bytes: 10_000, file_bytes: Some(10_000), ..limits(20_000) };
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "yes"]), limits) else { return };
    assert_eq!(sandbox.run(&sh("exit 7", &[])).unwrap().finish, Finish::Exited(7));
    let out = sandbox.run(&Spec::new("yes", &[])).unwrap();
    assert_eq!(out.finish, Finish::OutputLimit(Stream::Stdout));
    assert_eq!(out.stdout.len(), 10_000);
    // bubblewrap reports a command that a signal ended as an exit status of 128 plus the
    // signal, or as the signal itself.
    let out = sandbox.run(&sh("exec head -c 100000 /dev/zero > big", &[])).unwrap();
    assert!(matches!(out.finish, Finish::Signaled(25) | Finish::Exited(153)), "{:?}", out.finish);
    let out = sandbox.run(&sh("exec head -c 9000 /dev/zero > small", &[])).unwrap();
    assert!(out.success());
}

#[test]
fn the_sandbox_cannot_read_the_host_through_the_scratch_directory_name() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(10_000)) else { return };
    let dir = scratch_root("bw-name");
    std::fs::write(dir.join("host.txt"), "host").unwrap();
    let mut spec = sh(
        "echo \"$1\" > /work/tried; cat \"$1\" 2>/dev/null; echo $?",
        &[dir.join("host.txt").to_str().unwrap()],
    );
    spec.files = Vec::new();
    let out = sandbox.run(&spec).unwrap();
    assert_ne!(out.stdout_text().trim(), "0");
    assert!(!out.stdout_text().contains("host"));
}

#[test]
fn a_bubblewrap_sandbox_that_cannot_work_is_refused() {
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(10_000)) else { return };
    let err =
        sandbox.clone().with_tools("/usr/bin/prlimit", "/no/such/bwrap").unwrap_err().to_string();
    assert!(err.contains("cannot start"), "{err}");
    let err = sandbox.with_tools("/usr/bin/prlimit", "/usr/bin/false").unwrap_err().to_string();
    assert!(err.contains("does not work here"), "{err}");
}

#[test]
fn the_process_that_was_started_is_waited_for_so_no_zombie_is_left() {
    let Some(sandbox) = bubblewrap(Policy::new(&["true", "sh"]), limits(500)) else { return };
    for spec in [Spec::new("true", &[]), sh("sleep 5", &[])] {
        let out = sandbox.run(&spec).unwrap();
        let pid = out
            .events
            .iter()
            .find_map(|e| {
                if let midman_sandbox::EventKind::Spawned(p) = e.kind {
                    Some(p)
                } else {
                    None
                }
            })
            .unwrap();
        assert!(
            !std::path::Path::new(&format!("/proc/{pid}")).exists(),
            "process {pid} is a zombie"
        );
    }
}

#[test]
fn a_workspace_is_work_inside_the_sandbox_and_keeps_what_commands_write() {
    let root = scratch_root("bw-ws");
    let Some(sandbox) = bubblewrap(Policy::new(&["sh", "cat"]), limits(10_000)) else { return };
    let sandbox = sandbox.with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    let first = sandbox
        .run_in(&sh("pwd; echo one > a.txt; mkdir sub; echo deep > sub/f", &[]), &ws)
        .unwrap();
    assert_eq!(first.stdout_text(), "/work\n");
    let second = sandbox.run_in(&Spec::new("cat", &["a.txt", "sub/f"]), &ws).unwrap();
    assert_eq!(second.stdout_text(), "one\ndeep\n");
    assert_eq!(ws.read_file("a.txt", 100).unwrap(), b"one\n");
    // The files of a spec arrive in /work.
    let mut spec = Spec::new("cat", &["given.txt"]);
    spec.files = vec![("given.txt".into(), b"given\n".to_vec())];
    assert_eq!(sandbox.run_in(&spec, &ws).unwrap().stdout_text(), "given\n");
    assert_eq!(entries(&root), 1);
}

#[test]
fn a_link_made_inside_the_sandbox_does_not_lead_the_supervisor_out() {
    let root = scratch_root("bw-ws-link");
    let outside = scratch_root("bw-ws-link-outside");
    std::fs::write(outside.join("secret.txt"), "host-only").unwrap();
    let Some(sandbox) = bubblewrap(Policy::new(&["sh"]), limits(10_000)) else { return };
    let sandbox = sandbox.with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    // The host path does not exist inside the sandbox, but a link to it can still be made, and
    // is there afterwards for the supervisor to meet.
    let script = format!("ln -s {0} out; ln -s {0}/secret.txt secret-link", outside.display());
    let out = sandbox.run_in(&sh(&script, &[]), &ws).unwrap();
    assert!(out.success(), "{out:?}");
    assert!(ws.read_file("secret-link", 100).is_err());
    assert!(ws.read_file("out/secret.txt", 100).is_err());
    assert!(ws.write_file("out/new.txt", b"x").is_err());
    assert!(!outside.join("new.txt").exists());
}
