// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "run.rs"
// ============================================================================
//! Running one command under supervision.

use crate::audit::{Event, EventKind, Finish, Stream};
use crate::command::{bwrap_command, effective_env, plain_command, Tools};
use crate::limits::Limits;
use crate::policy::{check, Backend, Network, Policy};
use crate::scratch::Scratch;
use crate::workspace::Workspace;
use midman_foundation::{Error, Result};
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How often the supervisor looks at the process.
const POLL: Duration = Duration::from_millis(2);

/// How long the supervisor waits for the output streams to close once the process and its group
/// are gone. They close at once unless something outside the group (a process that made a
/// session of its own) still holds them; then the supervisor stops waiting and says so.
const PIPE_GRACE: Duration = Duration::from_millis(500);

/// A command to run.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Spec {
    /// The program, exactly as the policy lists it. It is looked up in the command's `PATH`
    /// unless it contains a slash.
    pub program: String,
    /// The arguments. They are passed as they are: nothing interprets them, not even a shell.
    pub args: Vec<String>,
    /// Environment variables to add to the three defaults (`PATH`, `HOME`, `TMPDIR`).
    pub env: BTreeMap<String, String>,
    /// What the command reads from standard input.
    pub stdin: Vec<u8>,
    /// Files to create in the scratch directory before the command starts: a relative path and
    /// its contents.
    pub files: Vec<(String, Vec<u8>)>,
}

impl Spec {
    /// A command with no input, no files and no extra environment.
    pub fn new(program: &str, args: &[&str]) -> Spec {
        Spec {
            program: program.to_string(),
            args: args.iter().map(|a| (*a).to_string()).collect(),
            ..Spec::default()
        }
    }
}

/// What a command did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Outcome {
    /// How it ended.
    pub finish: Finish,
    /// What it wrote to standard output, at most `max_output_bytes` of it.
    pub stdout: Vec<u8>,
    /// What it wrote to standard error, at most `max_output_bytes` of it.
    pub stderr: Vec<u8>,
    /// How long the call took, from the start to the removal of the scratch directory.
    pub wall: Duration,
    /// What the supervisor did, in order.
    pub events: Vec<Event>,
}

impl Outcome {
    /// Whether the command ended by itself with exit status 0.
    pub fn success(&self) -> bool {
        self.finish == Finish::Exited(0)
    }

    /// Standard output as text, bytes that are not UTF-8 replaced.
    pub fn stdout_text(&self) -> String {
        String::from_utf8_lossy(&self.stdout).into_owned()
    }

    /// Standard error as text, bytes that are not UTF-8 replaced.
    pub fn stderr_text(&self) -> String {
        String::from_utf8_lossy(&self.stderr).into_owned()
    }
}

/// A policy, limits and a backend, ready to run commands. It holds no state of a run, so one
/// sandbox can run any number of commands, at the same time too.
#[derive(Debug, Clone)]
pub struct Sandbox {
    policy: Policy,
    limits: Limits,
    backend: Backend,
    scratch_root: PathBuf,
    tools: Tools,
}

/// The events of one call, stamped with the time since it began.
struct Log {
    started: Instant,
    events: Vec<Event>,
}

impl Log {
    fn push(&mut self, kind: EventKind) {
        self.events.push(Event { at: self.started.elapsed(), kind });
    }
}

fn io_error(what: &str, e: &std::io::Error) -> Error {
    Error::Io(format!("{what}: {e}"))
}

impl Sandbox {
    /// Makes a sandbox and checks that it works here: it runs `/usr/bin/true` through the
    /// whole mechanism (the limits, and bubblewrap for that backend) and refuses the sandbox,
    /// with what the tool said, if that fails. A sandbox that cannot do what it was asked is an
    /// error here, not a command that quietly runs without it.
    ///
    /// Scratch directories are made in the system's temporary directory.
    ///
    /// # Errors
    ///
    /// Returns an error if the wall-clock limit is zero, if the network is to be denied with
    /// the plain backend (it cannot), or if the probe fails.
    pub fn new(policy: Policy, limits: Limits, backend: Backend) -> Result<Sandbox> {
        if limits.wall_time.is_zero() {
            return Err(Error::invalid(
                "sandbox: the wall-clock limit is zero, so nothing could run",
            ));
        }
        if backend == Backend::Plain && policy.network == Network::Denied {
            return Err(Error::invalid(
                "sandbox: the plain backend cannot deny the network; use Backend::Bubblewrap, or set Network::Allowed to say that the command may use it",
            ));
        }
        let scratch_root = std::fs::canonicalize(std::env::temp_dir())
            .map_err(|e| io_error("the temporary directory", &e))?;
        let sandbox = Sandbox { policy, limits, backend, scratch_root, tools: Tools::default() };
        sandbox.probe()?;
        Ok(sandbox)
    }

    /// Uses this directory for scratch directories, and checks again that it works.
    ///
    /// # Errors
    ///
    /// Returns an error if the directory cannot be resolved or the probe fails.
    pub fn with_scratch_root(mut self, root: impl Into<PathBuf>) -> Result<Sandbox> {
        self.scratch_root =
            std::fs::canonicalize(root.into()).map_err(|e| io_error("the scratch root", &e))?;
        self.probe()?;
        Ok(self)
    }

    /// Uses these paths for `prlimit` and `bwrap`, and checks again that it works.
    ///
    /// # Errors
    ///
    /// Returns an error if the probe fails.
    pub fn with_tools(mut self, prlimit: &str, bwrap: &str) -> Result<Sandbox> {
        self.tools = Tools { prlimit: prlimit.to_string(), bwrap: bwrap.to_string() };
        self.probe()?;
        Ok(self)
    }

    /// The backend in use.
    pub fn backend(&self) -> Backend {
        self.backend
    }

    /// The limits in force.
    pub fn limits(&self) -> &Limits {
        &self.limits
    }

    /// The policy in force.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// The program and arguments of the process to start, and the environment for it.
    fn command_line(
        &self,
        spec: &Spec,
        scratch: &std::path::Path,
    ) -> (String, Vec<String>, BTreeMap<String, String>) {
        let env = effective_env(spec, self.backend, scratch);
        let (program, args) = match self.backend {
            Backend::Plain => plain_command(&self.tools, &self.limits, spec),
            Backend::Bubblewrap => {
                bwrap_command(&self.tools, &self.policy, &self.limits, spec, scratch, &env)
            }
        };
        (program, args, env)
    }

    /// The process to start, not yet started: environment cleared, the working directory set
    /// for the plain backend, in a process group of its own.
    fn build(&self, spec: &Spec, scratch: &std::path::Path) -> Command {
        let (program, args, env) = self.command_line(spec, scratch);
        let mut command = Command::new(program);
        command.args(args).env_clear().process_group(0);
        if self.backend == Backend::Plain {
            command.envs(&env).current_dir(scratch);
        }
        command
    }

    fn probe(&self) -> Result<()> {
        let mut scratch =
            Scratch::create(&self.scratch_root).map_err(|e| io_error("the scratch root", &e))?;
        let spec = Spec::new("/usr/bin/true", &[]);
        let mut command = self.build(&spec, scratch.path());
        command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped());
        let result = command.output();
        let _ = scratch.remove();
        let output = result
            .map_err(|e| Error::Io(format!("sandbox: cannot start the helper program: {e}")))?;
        if output.status.success() {
            return Ok(());
        }
        let said = String::from_utf8_lossy(&output.stderr);
        Err(Error::Io(format!(
            "sandbox: the {:?} backend does not work here ({}): {}",
            self.backend,
            output.status,
            said.trim()
        )))
    }

    /// Runs a command in a scratch directory of its own and says what happened.
    ///
    /// A command the policy refuses is not an error but an [`Outcome`] with
    /// [`Finish::Denied`], so that code that runs many commands handles it like any other
    /// result; nothing is created or started for it.
    ///
    /// # Errors
    ///
    /// Returns an error if the scratch directory or its files cannot be created or the process
    /// cannot be started: things that say the machine is not as expected, not what the command
    /// did.
    pub fn run(&self, spec: &Spec) -> Result<Outcome> {
        self.execute(spec, None)
    }

    /// Runs a command in a [`Workspace`], which was made before and stays afterwards, so that
    /// what one command writes is there for the next and for the caller to read. In every other
    /// respect it is [`Sandbox::run`]: the files of the spec are written into the workspace
    /// first (by the checked operations of `Workspace`, which do not follow links) and the
    /// command's working directory is the workspace (`/work` inside bubblewrap).
    ///
    /// Run one command at a time in a workspace, and do not use its file operations while one
    /// runs.
    ///
    /// # Errors
    ///
    /// As [`Sandbox::run`], and if a file of the spec cannot be written into the workspace (a
    /// path that passes through a link that an earlier command made, for one).
    pub fn run_in(&self, spec: &Spec, workspace: &Workspace) -> Result<Outcome> {
        self.execute(spec, Some(workspace))
    }

    fn execute(&self, spec: &Spec, workspace: Option<&Workspace>) -> Result<Outcome> {
        let mut log = Log { started: Instant::now(), events: Vec::new() };
        if let Err(reason) = check(&self.policy, spec) {
            log.push(EventKind::Denied(reason.clone()));
            return Ok(Outcome {
                finish: Finish::Denied(reason),
                stdout: Vec::new(),
                stderr: Vec::new(),
                wall: log.started.elapsed(),
                events: log.events,
            });
        }

        // A directory made for this command and removed after it, or the caller's workspace.
        let mut fresh: Option<Scratch> = None;
        let dir: PathBuf = match workspace {
            Some(ws) => {
                log.push(EventKind::WorkspaceUsed(ws.path().display().to_string()));
                for (relative, data) in &spec.files {
                    ws.write_file(relative, data)?;
                }
                ws.path().to_path_buf()
            }
            None => {
                let scratch = Scratch::create(&self.scratch_root)
                    .map_err(|e| io_error("creating the scratch directory", &e))?;
                log.push(EventKind::ScratchCreated(scratch.path().display().to_string()));
                scratch
                    .write_files(&spec.files)
                    .map_err(|e| io_error("writing the files of the command", &e))?;
                let path = scratch.path().to_path_buf();
                fresh = Some(scratch);
                path
            }
        };

        let mut command = self.build(spec, &dir);
        command.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child =
            command.spawn().map_err(|e| Error::Io(format!("starting the command: {e}")))?;
        log.push(EventKind::Spawned(child.id()));

        let (finish, stdout, stderr) = self.supervise(&mut child, spec, &mut log);

        log.push(EventKind::Ended(finish.clone()));
        if let Some(mut scratch) = fresh {
            match scratch.remove() {
                Ok(()) => log.push(EventKind::ScratchRemoved),
                Err(e) => return Err(io_error("removing the scratch directory", &e)),
            }
        }
        Ok(Outcome { finish, stdout, stderr, wall: log.started.elapsed(), events: log.events })
    }

    /// Feeds the input, collects the output, and ends the process when it is done, too long or
    /// too loud. Always kills the process group at the end, then reaps the process.
    ///
    /// The threads that feed and read are not joined: a process outside the group can keep a
    /// pipe open for as long as it likes, and the call must still end on time. They write into
    /// a shared [`Capture`] and the supervisor takes what is there once the streams have closed
    /// or [`PIPE_GRACE`] has passed.
    fn supervise(
        &self,
        child: &mut Child,
        spec: &Spec,
        log: &mut Log,
    ) -> (Finish, Vec<u8>, Vec<u8>) {
        let pid = child.id();
        let cap = self.limits.max_output_bytes;
        let out = Arc::new(Capture::default());
        let err = Arc::new(Capture::default());
        if let Some(mut pipe) = child.stdin.take() {
            let data = spec.stdin.clone();
            // A command that does not read its input closes the pipe; the error is its
            // choice and not ours.
            std::thread::spawn(move || {
                let _ = pipe.write_all(&data);
            });
        }
        for (pipe, capture) in
            [(child.stdout.take().map(Pipe::Out), &out), (child.stderr.take().map(Pipe::Err), &err)]
        {
            let capture = Arc::clone(capture);
            match pipe {
                Some(Pipe::Out(source)) => {
                    std::thread::spawn(move || drain(source, cap, &capture));
                }
                Some(Pipe::Err(source)) => {
                    std::thread::spawn(move || drain(source, cap, &capture));
                }
                None => capture.done.store(true, Ordering::Release),
            }
        }
        let deadline = Instant::now() + self.limits.wall_time;

        let mut forced: Option<Finish> = None;
        loop {
            if out.over.load(Ordering::Acquire) {
                log.push(EventKind::OutputLimit(Stream::Stdout));
                forced = Some(Finish::OutputLimit(Stream::Stdout));
                break;
            }
            if err.over.load(Ordering::Acquire) {
                log.push(EventKind::OutputLimit(Stream::Stderr));
                forced = Some(Finish::OutputLimit(Stream::Stderr));
                break;
            }
            if has_ended(pid, child) {
                break;
            }
            if Instant::now() >= deadline {
                log.push(EventKind::TimedOut);
                forced = Some(Finish::TimedOut);
                break;
            }
            std::thread::sleep(POLL);
        }
        // The process may have ended with its group still running (a background job), or it is
        // to be ended. Either way the group goes, while the process still holds its process id
        // (see `has_ended`), so the id cannot belong to anything else.
        match kill_group(pid) {
            Ok(()) => log.push(EventKind::GroupKilled),
            Err(said) => {
                log.push(EventKind::KillFailed(said));
                let _ = child.kill();
            }
        }
        let status = child.wait();

        let closing = Instant::now() + PIPE_GRACE;
        while !(out.done.load(Ordering::Acquire) && err.done.load(Ordering::Acquire))
            && Instant::now() < closing
        {
            std::thread::sleep(POLL);
        }
        for (capture, stream) in [(&out, Stream::Stdout), (&err, Stream::Stderr)] {
            if !capture.done.load(Ordering::Acquire) {
                log.push(EventKind::StreamStillOpen(stream));
            }
        }
        // A command that wrote too much and ended at once can be seen to end before its reader
        // has seen how much it wrote. What was kept is cut at the limit, so that is told too:
        // output is never cut without saying so.
        let over_out = out.over.load(Ordering::Acquire);
        let over_err = err.over.load(Ordering::Acquire);
        if let Some(stream) = late_output_limit(forced.is_some(), over_out, over_err) {
            log.push(EventKind::OutputLimit(stream));
        }
        let finish = conclude(forced, over_out, over_err, status.ok());
        (finish, out.take(), err.take())
    }
}

/// A pipe of the process, of either stream, so that one loop can start both readers.
enum Pipe {
    Out(std::process::ChildStdout),
    Err(std::process::ChildStderr),
}

/// What the reader of one stream has collected, and how it stands.
#[derive(Debug, Default)]
struct Capture {
    data: Mutex<Vec<u8>>,
    /// Set when more than the cap was written to the stream.
    over: AtomicBool,
    /// Set when the stream has ended (the reader reached its end, or it failed).
    done: AtomicBool,
}

impl Capture {
    /// What has been read so far, leaving the capture empty.
    fn take(&self) -> Vec<u8> {
        std::mem::take(&mut *self.data.lock().unwrap_or_else(PoisonError::into_inner))
    }
}

/// The stream to record as over the limit now that the streams have closed, if there is one:
/// only when the supervisor did not end the run itself (it has then already recorded what it
/// saw), and standard output first.
fn late_output_limit(supervisor_ended_it: bool, over_out: bool, over_err: bool) -> Option<Stream> {
    if supervisor_ended_it {
        None
    } else if over_out {
        Some(Stream::Stdout)
    } else if over_err {
        Some(Stream::Stderr)
    } else {
        None
    }
}

/// How a run ended. What made the supervisor end it (the time, or output over the limit seen
/// while it ran) comes first. After that, output that is found to be over the limit once the
/// streams have closed counts, standard output before standard error, because the command may
/// have ended before the supervisor saw it write too much and what was kept is cut at the limit.
/// Only then is the exit status or signal the answer.
fn conclude(
    forced: Option<Finish>,
    over_out: bool,
    over_err: bool,
    status: Option<ExitStatus>,
) -> Finish {
    if let Some(finish) = forced {
        return finish;
    }
    if over_out {
        return Finish::OutputLimit(Stream::Stdout);
    }
    if over_err {
        return Finish::OutputLimit(Stream::Stderr);
    }
    classify(status)
}

/// How an ended process is told apart: by its exit code, or by the signal that ended it.
fn classify(status: Option<ExitStatus>) -> Finish {
    match status {
        Some(s) => match (s.code(), s.signal()) {
            (Some(code), _) => Finish::Exited(code),
            (None, Some(signal)) => Finish::Signaled(signal),
            (None, None) => Finish::Exited(-1),
        },
        None => Finish::Exited(-1),
    }
}

/// Reads a stream to its end into `capture`, keeping at most `cap` bytes. Past the cap it sets
/// `over` once and goes on reading and dropping, so the process is never stuck on a full pipe
/// while the supervisor decides to end it. Exactly `cap` bytes is not over. Sets `done` when the
/// stream has ended.
fn drain<R: Read>(mut source: R, cap: usize, capture: &Capture) {
    let mut buffer = [0u8; 8192];
    loop {
        match source.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => {
                let mut kept = capture.data.lock().unwrap_or_else(PoisonError::into_inner);
                let room = cap - kept.len();
                if n > room {
                    kept.extend_from_slice(&buffer[..room]);
                    capture.over.store(true, Ordering::Release);
                } else {
                    kept.extend_from_slice(&buffer[..n]);
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => break,
        }
    }
    capture.done.store(true, Ordering::Release);
}

/// What `/proc/<pid>/stat` says about a process.
#[derive(Debug, PartialEq, Eq)]
enum Probe {
    Running,
    Ended,
    Unknown,
}

/// The state letter of a `/proc/<pid>/stat` line: the first character after the last `)` and a
/// space (the name in the line may itself contain parentheses and spaces).
fn state_of(stat: &str) -> Option<char> {
    let after = &stat[stat.rfind(')')? + 1..];
    after.trim_start().chars().next()
}

fn probe(pid: u32) -> Probe {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => match state_of(&stat) {
            Some('Z' | 'X') => Probe::Ended,
            Some(_) => Probe::Running,
            None => Probe::Unknown,
        },
        Err(_) => Probe::Unknown,
    }
}

/// Whether the process has ended, without letting go of its process id. A process that has
/// ended but has not been waited for is a zombie and still owns its id, so the group can be
/// killed by that id with no chance that it belongs to another process by then. Where `/proc`
/// cannot be read the answer comes from `try_wait` instead, which does let the id go.
fn has_ended(pid: u32, child: &mut Child) -> bool {
    match probe(pid) {
        Probe::Ended => true,
        Probe::Running => false,
        Probe::Unknown => !matches!(child.try_wait(), Ok(None)),
    }
}

/// Kills every process in the group of `pid` (the process was started as the leader of its
/// own group). Uses the shell's `kill`, since the standard library can only kill one process.
/// The form is `kill -s KILL -- -PID`: `dash`, the shell of Debian and Ubuntu, refuses
/// `kill -KILL -- -PID` ("Illegal number").
///
/// # Errors
///
/// Returns what the shell said if the kill failed. Nothing is hidden: a failed kill that went
/// unnoticed would leave processes running.
fn kill_group(pid: u32) -> std::result::Result<(), String> {
    let output = Command::new("/bin/sh")
        .args(["-c", "kill -s KILL -- \"-$0\""])
        .arg(pid.to_string())
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("cannot start /bin/sh: {e}"))?;
    if output.status.success() {
        Ok(())
    } else {
        let said = String::from_utf8_lossy(&output.stderr);
        Err(format!("{}: {}", output.status, said.trim()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    /// A shell that has nothing to do with the output of the test run: with the standard streams
    /// of the test it would hold them open for as long as it lives, and a harness that reads them
    /// to the end (`cargo test | grep`) would wait for that.
    fn quiet(args: &[&str]) -> Command {
        let mut command = Command::new("/bin/sh");
        command
            .args(args)
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        command
    }

    fn drained(data: Vec<u8>, cap: usize) -> (Vec<u8>, bool, bool, u64) {
        let capture = Capture::default();
        let mut source = Cursor::new(data);
        drain(&mut source, cap, &capture);
        let over = capture.over.load(Ordering::Acquire);
        let done = capture.done.load(Ordering::Acquire);
        (capture.take(), over, done, source.position())
    }

    #[test]
    fn drain_keeps_everything_up_to_the_cap_and_says_nothing() {
        let (kept, over, done, _) = drained(vec![7u8; 100], 100);
        assert_eq!(kept.len(), 100);
        assert!(!over, "exactly the cap is not over");
        assert!(done);
        let (kept, over, done, _) = drained(Vec::new(), 10);
        assert!(kept.is_empty() && !over && done);
    }

    #[test]
    fn drain_one_byte_past_the_cap_sets_the_flag_and_keeps_the_cap() {
        let data: Vec<u8> = (0..101u8).collect();
        let (kept, over, _, _) = drained(data.clone(), 100);
        assert!(over);
        assert_eq!(kept, data[..100].to_vec());
    }

    #[test]
    fn drain_reads_on_after_the_cap_so_the_writer_is_never_stuck() {
        // More than several buffers past the cap: the whole stream is read to its end.
        let (kept, over, done, position) = drained(vec![1u8; 100_000], 10);
        assert_eq!(kept.len(), 10);
        assert_eq!(position, 100_000);
        assert!(over && done);
    }

    #[test]
    fn drain_with_a_zero_cap_flags_any_output() {
        let (kept, over, _, _) = drained(vec![1u8], 0);
        assert!(kept.is_empty() && over);
    }

    #[test]
    fn drain_adds_up_across_reads_and_stays_within_the_cap() {
        // A reader that gives 3 bytes at a time, with a cap of 10: the cap holds across reads.
        struct Slow(Vec<u8>);
        impl Read for Slow {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let n = self.0.len().min(3).min(buf.len());
                buf[..n].copy_from_slice(&self.0[..n]);
                self.0.drain(..n);
                Ok(n)
            }
        }
        let capture = Capture::default();
        drain(Slow((0..25u8).collect()), 10, &capture);
        assert!(capture.over.load(Ordering::Acquire));
        assert_eq!(capture.take(), (0..10u8).collect::<Vec<u8>>());
    }

    #[test]
    fn a_failing_stream_ends_the_reader_and_marks_it_done() {
        struct Broken;
        impl Read for Broken {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                Err(std::io::Error::other("broken"))
            }
        }
        let capture = Capture::default();
        drain(Broken, 10, &capture);
        assert!(capture.done.load(Ordering::Acquire) && !capture.over.load(Ordering::Acquire));
    }

    #[test]
    fn the_state_is_read_after_the_last_closing_parenthesis() {
        assert_eq!(state_of("123 (sh) S 1 123"), Some('S'));
        assert_eq!(state_of("123 (a) b) c (d) Z 1 2"), Some('Z'));
        assert_eq!(state_of("123 (weird name (x)) X 1"), Some('X'));
        assert_eq!(state_of("no parenthesis"), None);
        assert_eq!(state_of("1 (x)"), None);
    }

    #[test]
    fn a_process_of_the_test_is_running_and_a_missing_one_is_unknown() {
        assert_eq!(probe(std::process::id()), Probe::Running);
        assert_eq!(probe(u32::MAX), Probe::Unknown);
    }

    #[test]
    fn without_proc_the_end_of_a_process_is_found_by_waiting_for_it() {
        // A process id that /proc knows nothing about sends has_ended to try_wait.
        let mut running = quiet(&["-c", "exec sleep 41338"]).spawn().unwrap();
        assert!(!has_ended(u32::MAX, &mut running));
        running.kill().unwrap();
        running.wait().unwrap();
        let mut done = quiet(&["-c", "exit 0"]).spawn().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !has_ended(u32::MAX, &mut done) {
            assert!(Instant::now() < deadline, "the process never ended");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn a_running_process_is_not_ended_and_a_zombie_is() {
        let mut child = quiet(&["-c", "exec sleep 41339"]).spawn().unwrap();
        let pid = child.id();
        assert!(!has_ended(pid, &mut child));
        child.kill().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        // Killed but not waited for: a zombie, which still owns its process id.
        while !has_ended(pid, &mut child) {
            assert!(Instant::now() < deadline, "the process never became a zombie");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(probe(pid), Probe::Ended);
        child.wait().unwrap();
        assert_eq!(probe(pid), Probe::Unknown, "after the wait the process is gone from /proc");
    }

    #[test]
    fn killing_a_group_that_does_not_exist_says_so() {
        // Past the largest process id Linux uses (4,194,304), so no such group.
        let said = kill_group(4_194_305).unwrap_err();
        assert!(!said.is_empty(), "the error must say something");
    }

    #[test]
    fn killing_a_real_group_works() {
        use std::os::unix::process::CommandExt as _;
        let mut child = quiet(&["-c", "sleep 41337 & wait"]).process_group(0).spawn().unwrap();
        let pid = child.id();
        kill_group(pid).unwrap();
        let status = child.wait().unwrap();
        assert_eq!(status.signal(), Some(9));
    }

    #[test]
    fn the_verdict_puts_what_the_supervisor_did_first_then_late_output_then_the_status() {
        use std::os::unix::process::ExitStatusExt as _;
        let exited = Some(ExitStatus::from_raw(0));
        // What the supervisor did wins over everything.
        assert_eq!(conclude(Some(Finish::TimedOut), true, true, exited), Finish::TimedOut);
        let flood = Finish::OutputLimit(Stream::Stderr);
        assert_eq!(conclude(Some(flood.clone()), true, false, exited), flood);
        // A command that ended by itself but wrote too much is told so, whichever stream.
        assert_eq!(conclude(None, true, false, exited), Finish::OutputLimit(Stream::Stdout));
        assert_eq!(conclude(None, false, true, exited), Finish::OutputLimit(Stream::Stderr));
        assert_eq!(conclude(None, true, true, exited), Finish::OutputLimit(Stream::Stdout));
        // Output that was cut hides the exit status: it is not the answer then.
        assert_eq!(
            conclude(None, true, false, Some(ExitStatus::from_raw(3 << 8))),
            Finish::OutputLimit(Stream::Stdout)
        );
        // Nothing over the limit: the status is.
        assert_eq!(
            conclude(None, false, false, Some(ExitStatus::from_raw(3 << 8))),
            Finish::Exited(3)
        );
        assert_eq!(
            conclude(None, false, false, Some(ExitStatus::from_raw(9))),
            Finish::Signaled(9)
        );
    }

    #[test]
    fn late_output_is_recorded_once_and_only_when_the_supervisor_did_not_end_the_run() {
        assert_eq!(late_output_limit(false, true, false), Some(Stream::Stdout));
        assert_eq!(late_output_limit(false, false, true), Some(Stream::Stderr));
        assert_eq!(late_output_limit(false, true, true), Some(Stream::Stdout));
        assert_eq!(late_output_limit(false, false, false), None);
        // The supervisor ended it (it recorded what it saw when it did): nothing more to record.
        assert_eq!(late_output_limit(true, true, true), None);
        assert_eq!(late_output_limit(true, false, true), None);
    }

    #[test]
    fn exit_codes_and_signals_are_told_apart() {
        use std::os::unix::process::ExitStatusExt as _;
        assert_eq!(classify(Some(ExitStatus::from_raw(0))), Finish::Exited(0));
        assert_eq!(classify(Some(ExitStatus::from_raw(3 << 8))), Finish::Exited(3));
        assert_eq!(classify(Some(ExitStatus::from_raw(9))), Finish::Signaled(9));
        assert_eq!(classify(Some(ExitStatus::from_raw(25))), Finish::Signaled(25));
        assert_eq!(classify(None), Finish::Exited(-1));
    }
}
