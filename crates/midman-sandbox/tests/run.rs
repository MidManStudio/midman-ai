// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "tests/run.rs"
// ============================================================================
//! The plain backend, with real processes.
#![cfg(target_os = "linux")]

mod common;

use common::{
    entries, gone, is_dead, kinds, limits, pids_in, plain, processes_with, scratch_root, sh,
};
use midman_sandbox::{
    Backend, EventKind, Finish, Limits, Network, Policy, Sandbox, Spec, Stream, Workspace,
};
use std::collections::BTreeSet;
use std::time::{Duration, Instant};

#[test]
fn arguments_are_passed_as_they_are_and_nothing_interprets_them() {
    let root = scratch_root("args");
    let sandbox = plain(&["echo"], limits(10_000)).with_scratch_root(&root).unwrap();
    let args = ["a  b", "$(touch pwned)", "`id`", "; rm -rf /", "*", "--help", "-n"];
    let out = sandbox.run(&Spec::new("echo", &args)).unwrap();
    assert!(out.success(), "{out:?}");
    assert_eq!(out.stdout_text(), "a  b $(touch pwned) `id` ; rm -rf / * --help -n\n");
    assert_eq!(entries(&root), 0);
}

#[test]
fn exit_codes_and_the_two_streams_are_kept_apart() {
    let sandbox = plain(&["sh"], limits(10_000));
    let out = sandbox.run(&sh("echo out; echo err >&2; exit 3", &[])).unwrap();
    assert_eq!(out.finish, Finish::Exited(3));
    assert!(!out.success());
    assert_eq!((out.stdout_text().as_str(), out.stderr_text().as_str()), ("out\n", "err\n"));
    assert_eq!(sandbox.run(&sh("exit 0", &[])).unwrap().finish, Finish::Exited(0));
    assert_eq!(sandbox.run(&sh("exit 255", &[])).unwrap().finish, Finish::Exited(255));
}

#[test]
fn standard_input_reaches_the_command_even_when_it_is_large_or_ignored() {
    let sandbox = plain(&["cat", "true"], Limits { max_output_bytes: 4 << 20, ..limits(20_000) });
    let mut cat = Spec::new("cat", &[]);
    cat.stdin = b"hello".to_vec();
    assert_eq!(sandbox.run(&cat).unwrap().stdout_text(), "hello");
    cat.stdin = (0..(1usize << 20)).map(|i| (i % 251) as u8).collect();
    let out = sandbox.run(&cat).unwrap();
    assert_eq!(out.stdout, cat.stdin);
    // A command that never reads its input must not leave the supervisor stuck on the write.
    let mut ignoring = Spec::new("true", &[]);
    ignoring.stdin = vec![1u8; 4 << 20];
    let started = Instant::now();
    assert!(sandbox.run(&ignoring).unwrap().success());
    assert!(started.elapsed() < Duration::from_secs(10));
}

#[test]
fn the_command_sees_only_the_environment_it_is_given() {
    std::env::set_var("MIDMAN_TEST_SECRET", "must-not-leak");
    let sandbox = plain(&["env"], limits(10_000));
    let names = |out: &midman_sandbox::Outcome| -> BTreeSet<String> {
        out.stdout_text().lines().filter_map(|l| l.split('=').next()).map(str::to_string).collect()
    };
    let out = sandbox.run(&Spec::new("env", &[])).unwrap();
    assert!(out.success());
    assert_eq!(names(&out), ["HOME", "PATH", "TMPDIR"].iter().map(|s| s.to_string()).collect());
    assert!(!out.stdout_text().contains("must-not-leak"));

    let mut spec = Spec::new("env", &[]);
    spec.env.insert("EXTRA".into(), "1".into());
    spec.env.insert("PATH".into(), "/usr/bin:/bin".into());
    let out = sandbox.run(&spec).unwrap();
    assert!(out.stdout_text().lines().any(|l| l == "EXTRA=1"));
    assert!(out.stdout_text().lines().any(|l| l == "PATH=/usr/bin:/bin"));
    assert_eq!(names(&out).len(), 4);
}

#[test]
fn the_command_works_in_a_scratch_directory_that_is_removed_afterwards() {
    let root = scratch_root("cwd");
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let out = sandbox
        .run(&sh(
            "pwd; echo x > made.txt; mkdir sub; echo y > sub/f; echo $HOME; echo $TMPDIR",
            &[],
        ))
        .unwrap();
    assert!(out.success(), "{out:?}");
    let lines: Vec<String> = out.stdout_text().lines().map(str::to_string).collect();
    let created = out
        .events
        .iter()
        .find_map(
            |e| if let EventKind::ScratchCreated(p) = &e.kind { Some(p.clone()) } else { None },
        )
        .unwrap();
    let real_root = std::fs::canonicalize(&root).unwrap();
    assert!(created.starts_with(real_root.to_str().unwrap()), "{created}");
    assert!(created.contains("midman-sandbox-"));
    assert_eq!(lines, vec![created.clone(), created.clone(), created]);
    assert_eq!(entries(&root), 0, "the scratch directory was not removed");
}

#[test]
fn the_events_of_an_ordinary_run_are_in_order_with_rising_times() {
    let sandbox = plain(&["true"], limits(10_000));
    let out = sandbox.run(&Spec::new("true", &[])).unwrap();
    assert_eq!(
        kinds(&out),
        vec!["ScratchCreated", "Spawned", "GroupKilled", "Ended", "ScratchRemoved"]
    );
    assert!(out.events.iter().any(|e| e.kind == EventKind::Ended(Finish::Exited(0))));
    assert!(out.events.windows(2).all(|w| w[0].at <= w[1].at));
    assert!(out.wall >= out.events.last().unwrap().at);
    let pid = out
        .events
        .iter()
        .find_map(|e| if let EventKind::Spawned(p) = e.kind { Some(p) } else { None })
        .unwrap();
    assert!(is_dead(pid));
    assert!(
        !std::path::Path::new(&format!("/proc/{pid}")).exists(),
        "the process was not waited for: it is a zombie"
    );
}

#[test]
fn files_are_there_when_the_command_starts() {
    let sandbox = plain(&["cat"], limits(10_000));
    let mut spec = Spec::new("cat", &["a.txt", "dir/b.txt"]);
    spec.files = vec![("a.txt".into(), b"one\n".to_vec()), ("dir/b.txt".into(), b"two\n".to_vec())];
    assert_eq!(sandbox.run(&spec).unwrap().stdout_text(), "one\ntwo\n");
}

#[test]
fn a_refused_command_starts_nothing_and_leaves_nothing() {
    let root = scratch_root("denied");
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let marker = std::env::temp_dir().join(format!("midman-it-marker-{}", std::process::id()));
    let _ = std::fs::remove_file(&marker);

    // A program that is not listed.
    let mut spec = Spec::new("touch", &[marker.to_str().unwrap()]);
    let out = sandbox.run(&spec).unwrap();
    assert!(
        matches!(&out.finish, Finish::Denied(r) if r.contains("`touch` is not allowed")),
        "{out:?}"
    );
    assert_eq!(kinds(&out), vec!["Denied"]);
    assert!(out.stdout.is_empty() && !marker.exists());

    // A listed program with a file that would leave the scratch directory.
    spec = sh("touch \"$1\"", &[marker.to_str().unwrap()]);
    spec.files = vec![("../escape.txt".into(), b"x".to_vec())];
    let out = sandbox.run(&spec).unwrap();
    assert!(matches!(out.finish, Finish::Denied(_)));
    assert!(!root.join("../escape.txt").exists() && !marker.exists());

    // A NUL byte and a bad variable name.
    let mut nul = Spec::new("sh", &[]);
    nul.args = vec!["a\0b".to_string()];
    assert!(matches!(sandbox.run(&nul).unwrap().finish, Finish::Denied(_)));
    let mut bad_env = Spec::new("sh", &[]);
    bad_env.env.insert("A=B".into(), "x".into());
    assert!(matches!(sandbox.run(&bad_env).unwrap().finish, Finish::Denied(_)));
    assert_eq!(entries(&root), 0);
}

#[test]
fn the_wall_clock_limit_kills_the_command_and_everything_it_started() {
    let dir = scratch_root("timeout-pids");
    let pidfile = dir.join("pids");
    let sandbox = plain(&["sh"], limits(400));
    let started = Instant::now();
    let out = sandbox
        .run(&sh(
            "sleep 30 & echo $! >> \"$1\"; echo $$ >> \"$1\"; wait",
            &[pidfile.to_str().unwrap()],
        ))
        .unwrap();
    assert_eq!(out.finish, Finish::TimedOut);
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    assert!(out.wall >= Duration::from_millis(400));
    assert_eq!(
        kinds(&out),
        vec!["ScratchCreated", "Spawned", "TimedOut", "GroupKilled", "Ended", "ScratchRemoved"]
    );
    let pids = pids_in(&pidfile);
    assert_eq!(pids.len(), 2, "{pids:?}");
    for pid in pids {
        assert!(is_dead(pid), "process {pid} is still running");
    }
}

#[test]
fn the_timeout_comes_on_time_and_not_late() {
    let sandbox = plain(&["sleep"], limits(1000));
    let out = sandbox.run(&Spec::new("sleep", &["30"])).unwrap();
    assert_eq!(out.finish, Finish::TimedOut);
    assert!(out.wall >= Duration::from_millis(1000), "too early: {:?}", out.wall);
    assert!(out.wall < Duration::from_millis(1900), "too late: {:?}", out.wall);
}

#[test]
fn a_job_left_running_in_the_background_is_killed_and_does_not_hold_up_the_result() {
    let dir = scratch_root("straggler");
    let pidfile = dir.join("pids");
    let sandbox = plain(&["sh"], limits(20_000));
    let started = Instant::now();
    // The background sleep keeps the output pipes open, so a supervisor that waited for the
    // end of the output would wait for 31337 seconds.
    let out = sandbox
        .run(&sh("sleep 31337 & echo $! > \"$1\"; echo done", &[pidfile.to_str().unwrap()]))
        .unwrap();
    assert_eq!(out.finish, Finish::Exited(0));
    assert_eq!(out.stdout_text(), "done\n");
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    assert!(gone("31337"));
    let pids = pids_in(&pidfile);
    assert_eq!(pids.len(), 1);
    assert!(is_dead(pids[0]));
}

/// Ends processes by id, for tests that start one on purpose that the sandbox cannot reach.
fn kill_by_hand(pids: &[u32]) {
    for pid in pids {
        let _ = std::process::Command::new("/bin/sh")
            .args(["-c", "kill -s KILL $0"])
            .arg(pid.to_string())
            .status();
    }
}

/// Runs a spec on another thread and gives up waiting after `seconds`, so that a supervisor that
/// does not return fails the test instead of stopping the whole run.
fn run_with_watchdog(sandbox: Sandbox, spec: Spec, seconds: u64) -> midman_sandbox::Outcome {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(sandbox.run(&spec));
    });
    rx.recv_timeout(Duration::from_secs(seconds))
        .expect("the call did not return: a process outside the group held the output open")
        .unwrap()
}

#[test]
fn a_process_that_leaves_the_group_cannot_hold_up_the_result() {
    let sandbox = plain(&["sh"], limits(20_000));
    let started = Instant::now();
    // `setsid` gives the sleep a session and a group of its own, so the kill of the command's
    // group does not reach it, and it holds the output pipes it inherited for 31340 seconds.
    let out = run_with_watchdog(
        sandbox,
        sh("echo hi; setsid sleep 31340 & sleep 0.3; echo bye", &[]),
        15,
    );
    assert_eq!(out.finish, Finish::Exited(0));
    assert_eq!(out.stdout_text(), "hi\nbye\n");
    assert!(started.elapsed() < Duration::from_secs(5), "took {:?}", started.elapsed());
    assert!(
        out.events.iter().any(|e| e.kind == EventKind::StreamStillOpen(Stream::Stdout)),
        "{:?}",
        kinds(&out)
    );
    assert!(out.events.iter().any(|e| e.kind == EventKind::StreamStillOpen(Stream::Stderr)));
    kill_by_hand(&processes_with("31340"));
}

#[test]
fn a_timeout_also_returns_on_time_when_a_process_has_left_the_group() {
    let sandbox = plain(&["sh"], limits(400));
    let started = Instant::now();
    let out = run_with_watchdog(sandbox, sh("echo before; setsid sleep 31343 & sleep 30", &[]), 15);
    assert_eq!(out.finish, Finish::TimedOut);
    assert_eq!(out.stdout_text(), "before\n");
    assert!(started.elapsed() < Duration::from_secs(3), "took {:?}", started.elapsed());
    kill_by_hand(&processes_with("31343"));
}

#[test]
fn nothing_is_reported_open_when_every_process_is_in_the_group() {
    let sandbox = plain(&["sh"], limits(10_000));
    let out = sandbox.run(&sh("sleep 31344 & echo hi", &[])).unwrap();
    assert_eq!(out.finish, Finish::Exited(0));
    assert!(
        !out.events.iter().any(|e| matches!(e.kind, EventKind::StreamStillOpen(_))),
        "{:?}",
        kinds(&out)
    );
}

#[test]
fn a_command_that_started_many_children_leaves_none() {
    let sandbox = plain(&["sh"], limits(500));
    let out = sandbox.run(&sh("for i in 1 2 3 4 5 6; do sleep 31338 & done; wait", &[])).unwrap();
    assert_eq!(out.finish, Finish::TimedOut);
    assert!(gone("31338"));
}

#[test]
fn a_flood_on_either_stream_is_cut_at_the_limit_and_the_command_killed() {
    let sandbox = plain(&["yes", "sh"], Limits { max_output_bytes: 10_000, ..limits(20_000) });
    let started = Instant::now();
    let out = sandbox.run(&Spec::new("yes", &[])).unwrap();
    assert_eq!(out.finish, Finish::OutputLimit(Stream::Stdout));
    assert_eq!(out.stdout.len(), 10_000);
    assert!(out.events.iter().any(|e| e.kind == EventKind::OutputLimit(Stream::Stdout)));
    assert!(started.elapsed() < Duration::from_secs(5));
    let out = sandbox.run(&sh("exec yes >&2", &[])).unwrap();
    assert_eq!(out.finish, Finish::OutputLimit(Stream::Stderr));
    assert_eq!((out.stderr.len(), out.stdout.len()), (10_000, 0));
    let pid = out
        .events
        .iter()
        .find_map(|e| if let EventKind::Spawned(p) = e.kind { Some(p) } else { None })
        .unwrap();
    assert!(is_dead(pid), "the command is still running");
}

#[test]
fn output_over_the_limit_is_always_reported_even_when_the_command_ends_at_once() {
    // The command ends the moment it has written, so the supervisor can see it end before its
    // reader has counted the bytes. Repeated, so that either order of events is met.
    let sandbox = plain(&["head"], Limits { max_output_bytes: 100, ..limits(10_000) });
    for round in 0..40 {
        let out = sandbox.run(&Spec::new("head", &["-c", "5000", "/dev/zero"])).unwrap();
        assert_eq!(out.finish, Finish::OutputLimit(Stream::Stdout), "round {round}: {out:?}");
        assert_eq!(out.stdout.len(), 100);
        assert!(out.events.iter().any(|e| e.kind == EventKind::OutputLimit(Stream::Stdout)));
    }
}

#[test]
fn exactly_the_limit_is_fine_and_one_byte_more_is_not() {
    let at = plain(&["head"], Limits { max_output_bytes: 1000, ..limits(10_000) });
    let out = at.run(&Spec::new("head", &["-c", "1000", "/dev/zero"])).unwrap();
    assert!(out.success(), "{:?}", out.finish);
    assert_eq!(out.stdout.len(), 1000);
    let over = plain(&["head"], Limits { max_output_bytes: 999, ..limits(10_000) });
    let out = over.run(&Spec::new("head", &["-c", "1000", "/dev/zero"])).unwrap();
    assert_eq!(out.finish, Finish::OutputLimit(Stream::Stdout));
    assert_eq!(out.stdout.len(), 999);
}

#[test]
fn the_cpu_limit_ends_a_busy_loop() {
    let sandbox = plain(&["sh"], Limits { cpu_seconds: Some(1), ..limits(30_000) });
    let started = Instant::now();
    let out = sandbox.run(&sh("while :; do :; done", &[])).unwrap();
    // SIGXCPU (24) at the soft limit, SIGKILL (9) at the hard one; both are set to 1 second.
    assert!(matches!(out.finish, Finish::Signaled(24 | 9)), "{:?}", out.finish);
    assert!(started.elapsed() < Duration::from_secs(15), "took {:?}", started.elapsed());
}

#[test]
fn the_file_size_limit_stops_a_command_that_writes_too_much() {
    let sandbox = plain(&["sh"], Limits { file_bytes: Some(10_000), ..limits(10_000) });
    let out = sandbox.run(&sh("exec head -c 100000 /dev/zero > big", &[])).unwrap();
    assert_eq!(out.finish, Finish::Signaled(25), "{out:?}"); // SIGXFSZ
    let fits = sandbox.run(&sh("exec head -c 9000 /dev/zero > small", &[])).unwrap();
    assert!(fits.success());
}

#[test]
fn the_memory_limit_stops_a_command_that_wants_too_much() {
    let hungry = "x=$(dd if=/dev/zero bs=1M count=100 2>/dev/null | tr '\\0' a); echo done";
    let free = plain(&["sh"], limits(30_000));
    let out = free.run(&sh(hungry, &[])).unwrap();
    assert!(out.success() && out.stdout_text() == "done\n", "without a limit: {out:?}");
    let capped = plain(&["sh"], Limits { memory_bytes: Some(96 << 20), ..limits(30_000) });
    let out = capped.run(&sh(hungry, &[])).unwrap();
    assert!(!out.success(), "with 96 MiB it should have failed: {out:?}");
    assert!(!out.stdout_text().contains("done"));
}

#[test]
fn a_program_that_does_not_exist_is_a_failed_command_that_says_so() {
    let sandbox = plain(&["no-such-program-xyz"], limits(10_000));
    let out = sandbox.run(&Spec::new("no-such-program-xyz", &[])).unwrap();
    assert!(matches!(out.finish, Finish::Exited(c) if c != 0), "{out:?}");
    assert!(out.stderr_text().contains("no-such-program-xyz"), "{}", out.stderr_text());
}

#[test]
fn bytes_that_are_not_text_come_back_exactly() {
    let sandbox = plain(&["printf"], limits(10_000));
    let out = sandbox.run(&Spec::new("printf", &["\\377\\376abc"])).unwrap();
    assert_eq!(out.stdout, vec![0xFF, 0xFE, b'a', b'b', b'c']);
    assert_eq!(out.stdout_text(), "\u{FFFD}\u{FFFD}abc");
}

#[test]
fn many_commands_at_once_do_not_share_anything() {
    let root = scratch_root("parallel");
    let sandbox = plain(&["sh"], limits(20_000)).with_scratch_root(&root).unwrap();
    let results: Vec<(String, String)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..12)
            .map(|i| {
                let sandbox = &sandbox;
                scope.spawn(move || {
                    let out = sandbox
                        .run(&sh("echo \"$1\" > mine; sleep 0.1; cat mine; pwd", &[&i.to_string()]))
                        .unwrap();
                    assert!(out.success(), "{out:?}");
                    let text = out.stdout_text();
                    let mut lines = text.lines();
                    (lines.next().unwrap().to_string(), lines.next().unwrap().to_string())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (i, (content, _)) in results.iter().enumerate() {
        assert_eq!(content, &i.to_string());
    }
    let dirs: BTreeSet<&String> = results.iter().map(|(_, d)| d).collect();
    assert_eq!(dirs.len(), 12, "two commands shared a scratch directory");
    assert_eq!(entries(&root), 0);
}

#[test]
fn a_sandbox_that_cannot_do_what_was_asked_is_refused_when_it_is_made() {
    let allowed = Policy { network: Network::Allowed, ..Policy::new(&["sh"]) };
    // Zero time.
    assert!(Sandbox::new(
        allowed.clone(),
        Limits { wall_time: Duration::ZERO, ..Limits::default() },
        Backend::Plain
    )
    .is_err());
    // The plain backend cannot deny the network, and says so.
    let denied = Policy::new(&["sh"]);
    let err = Sandbox::new(denied, Limits::default(), Backend::Plain).unwrap_err().to_string();
    assert!(err.contains("cannot deny the network"), "{err}");
    let base = Sandbox::new(allowed, Limits::default(), Backend::Plain).unwrap();
    // A helper program that is not there, and one that fails.
    let err =
        base.clone().with_tools("/no/such/prlimit", "/usr/bin/bwrap").unwrap_err().to_string();
    assert!(err.contains("cannot start"), "{err}");
    let err = base.clone().with_tools("/usr/bin/false", "/usr/bin/bwrap").unwrap_err().to_string();
    assert!(err.contains("does not work here"), "{err}");
    // A scratch root that is not there.
    assert!(base.with_scratch_root("/no/such/root/for/scratch").is_err());
}

#[test]
fn the_sandbox_reports_what_it_was_made_with() {
    let sandbox = plain(&["sh", "cat"], limits(1234));
    assert_eq!(sandbox.backend(), Backend::Plain);
    assert_eq!(sandbox.limits().wall_time, Duration::from_millis(1234));
    assert_eq!(sandbox.policy().allowed_programs, vec!["sh", "cat"]);
}

#[test]
fn a_workspace_keeps_what_commands_write_and_is_not_removed() {
    let root = scratch_root("ws-keep");
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    let first = sandbox.run_in(&sh("echo one > a.txt; pwd", &[]), &ws).unwrap();
    assert!(first.success(), "{first:?}");
    assert_eq!(
        first.stdout_text().trim(),
        ws.path().to_str().unwrap(),
        "the command works in the workspace"
    );
    let second = sandbox
        .run_in(&sh("cat a.txt; echo two >> a.txt; mkdir -p d; echo deep > d/f", &[]), &ws)
        .unwrap();
    assert_eq!(second.stdout_text(), "one\n");
    // What the commands wrote is there for the caller, and the workspace is still there.
    assert_eq!(ws.read_file("a.txt", 100).unwrap(), b"one\ntwo\n");
    assert_eq!(ws.read_file("d/f", 100).unwrap(), b"deep\n");
    assert_eq!(kinds(&second), vec!["WorkspaceUsed", "Spawned", "GroupKilled", "Ended"]);
    assert_eq!(
        entries(&root),
        1,
        "only the workspace is in the root: no scratch directory was made or left"
    );
    drop(ws);
    assert_eq!(entries(&root), 0, "dropping the workspace removes it");
}

#[test]
fn the_files_of_a_spec_go_into_the_workspace_and_stay() {
    let root = scratch_root("ws-files");
    let sandbox = plain(&["cat"], limits(10_000)).with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    let mut spec = Spec::new("cat", &["in/a.txt"]);
    spec.files = vec![("in/a.txt".into(), b"from the spec\n".to_vec())];
    assert_eq!(sandbox.run_in(&spec, &ws).unwrap().stdout_text(), "from the spec\n");
    assert_eq!(ws.read_file("in/a.txt", 100).unwrap(), b"from the spec\n");
    // A later command with no files still sees it.
    assert_eq!(
        sandbox.run_in(&Spec::new("cat", &["in/a.txt"]), &ws).unwrap().stdout_text(),
        "from the spec\n"
    );
}

#[test]
fn two_workspaces_share_nothing() {
    let root = scratch_root("ws-two");
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let (a, b) = (Workspace::create(&root).unwrap(), Workspace::create(&root).unwrap());
    sandbox.run_in(&sh("echo in-a > f", &[]), &a).unwrap();
    let out = sandbox.run_in(&sh("ls", &[]), &b).unwrap();
    assert_eq!(out.stdout_text(), "");
    assert_ne!(a.path(), b.path());
}

#[test]
fn a_link_left_by_a_command_is_not_followed_by_the_supervisor() {
    let root = scratch_root("ws-link");
    let outside = scratch_root("ws-link-outside");
    std::fs::write(outside.join("secret.txt"), "host-only").unwrap();
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    // The plain backend cannot stop the command from making the links; that is the point.
    let out = sandbox
        .run_in(
            &sh(
                "ln -s \"$1\" out; ln -s \"$1/secret.txt\" secret-link",
                &[outside.to_str().unwrap()],
            ),
            &ws,
        )
        .unwrap();
    assert!(out.success(), "{out:?}");
    // The caller cannot be led through them, to read or to write.
    assert!(ws.read_file("secret-link", 100).is_err());
    assert!(ws.read_file("out/secret.txt", 100).is_err());
    assert!(ws.write_file("out/new.txt", b"x").is_err());
    assert!(ws.list("out", 10).is_err());
    // Nor can the files of the next command.
    let mut next = Spec::new("sh", &["-c", "true"]);
    next.files = vec![("out/planted.txt".into(), b"x".to_vec())];
    let err = sandbox.run_in(&next, &ws).unwrap_err().to_string();
    assert!(err.contains("passes through a link"), "{err}");
    assert!(!outside.join("planted.txt").exists() && !outside.join("new.txt").exists());
    assert_eq!(std::fs::read(outside.join("secret.txt")).unwrap(), b"host-only");
}

#[test]
fn a_refused_command_in_a_workspace_changes_nothing() {
    let root = scratch_root("ws-denied");
    let sandbox = plain(&["sh"], limits(10_000)).with_scratch_root(&root).unwrap();
    let ws = Workspace::create(&root).unwrap();
    let mut spec = Spec::new("rm", &["-rf", "."]);
    spec.files = vec![("planted.txt".into(), b"x".to_vec())];
    let out = sandbox.run_in(&spec, &ws).unwrap();
    assert!(matches!(out.finish, Finish::Denied(_)));
    assert_eq!(kinds(&out), vec!["Denied"]);
    assert_eq!(ws.list(".", 10).unwrap().0.len(), 0, "a file of a refused command was written");
}
