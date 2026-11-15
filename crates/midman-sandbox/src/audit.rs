// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-sandbox.md, section "audit.rs"
// ============================================================================
//! The record of what the supervisor did with one command.

use std::time::Duration;

/// Which output stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stream {
    /// Standard output.
    Stdout,
    /// Standard error.
    Stderr,
}

/// How a command ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finish {
    /// The command ended by itself with this exit status.
    Exited(i32),
    /// The command was ended by this signal that it did not receive from the supervisor (an
    /// exceeded CPU or file limit, a crash).
    Signaled(i32),
    /// The wall-clock limit was reached and the supervisor killed it.
    TimedOut,
    /// It wrote more than the output limit on a stream and the supervisor killed it.
    OutputLimit(Stream),
    /// The policy refused it and nothing was started; the reason is here.
    Denied(String),
}

/// One thing that happened, and when (since the call to `run` began).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// Time since the call began.
    pub at: Duration,
    /// What happened.
    pub kind: EventKind,
}

/// What happened.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventKind {
    /// The policy refused the command.
    Denied(String),
    /// The scratch directory was created at this path (as the supervisor sees it).
    ScratchCreated(String),
    /// The command runs in this workspace (as the supervisor sees its path), which was made
    /// before and is not removed.
    WorkspaceUsed(String),
    /// The process was started with this process id.
    Spawned(u32),
    /// A stream passed the output limit.
    OutputLimit(Stream),
    /// The wall-clock limit was reached.
    TimedOut,
    /// The process group was killed (always done at the end, to end anything the command
    /// started and left running).
    GroupKilled,
    /// The kill of the process group failed, with what the shell said. The direct child is
    /// killed instead, but anything else the command started may still be running.
    KillFailed(String),
    /// Something outside the process group (a process that made a session of its own) still
    /// held this stream open after the process and its group were gone, so the supervisor
    /// stopped waiting and returned what it had read. Only the plain backend can show this:
    /// the namespace of the other backend ends every process in it.
    StreamStillOpen(Stream),
    /// The command had ended, as described.
    Ended(Finish),
    /// The scratch directory and everything in it were removed.
    ScratchRemoved,
}
