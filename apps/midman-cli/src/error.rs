// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "error.rs"
// ============================================================================
//! What can go wrong in a command, and the exit code each kind has.

use std::fmt;

/// The kind of a failure; it decides the exit code.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The thing asked failed (the model could not be loaded, or could not write): exit 1.
    Failed,
    /// The command was used wrongly (a bad flag, a missing one): exit 2.
    Usage,
    /// The environment is wrong (a file is missing or unreadable): exit 3.
    Environment,
}

impl Kind {
    /// The exit code of this kind.
    pub fn code(self) -> u8 {
        match self {
            Kind::Failed => 1,
            Kind::Usage => 2,
            Kind::Environment => 3,
        }
    }

    /// The name used in JSON reports.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Failed => "failed",
            Kind::Usage => "usage",
            Kind::Environment => "environment",
        }
    }
}

/// A failure with its kind and what to tell the person.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    /// The kind of failure.
    pub kind: Kind,
    /// What went wrong.
    pub message: String,
}

impl CliError {
    /// A usage error.
    pub fn usage(message: impl Into<String>) -> CliError {
        CliError { kind: Kind::Usage, message: message.into() }
    }

    /// A failure of the thing asked.
    pub fn failed(message: impl Into<String>) -> CliError {
        CliError { kind: Kind::Failed, message: message.into() }
    }

    /// An environment problem.
    pub fn environment(message: impl Into<String>) -> CliError {
        CliError { kind: Kind::Environment, message: message.into() }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}
