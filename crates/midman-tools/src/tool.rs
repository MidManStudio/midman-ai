// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tool.rs"
// ============================================================================
//! What a tool is, what it is given and what it returns.

use crate::schema::{valid_name, Args, Schema};
use midman_foundation::{Error, Result};
use midman_sandbox::{Sandbox, Workspace};

/// A tool's name, what it does and what it takes.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    name: String,
    description: String,
    schema: Schema,
}

impl ToolSpec {
    /// A spec. The name is what a call uses: lower case letters, digits and `_`, not starting
    /// with a digit, at most 64 bytes.
    ///
    /// # Errors
    ///
    /// Returns an error if the name is not valid.
    pub fn new(name: &str, description: &str, schema: Schema) -> Result<ToolSpec> {
        if !valid_name(name) {
            return Err(Error::invalid(format!(
                "tool name `{name}` is not valid: lower case letters, digits and _, not starting with a digit, at most 64 bytes"
            )));
        }
        Ok(ToolSpec { name: name.to_string(), description: description.to_string(), schema })
    }

    /// The name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// What the tool does, for the model.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// What it takes.
    pub fn schema(&self) -> &Schema {
        &self.schema
    }
}

/// What a tool works with: the sandbox that runs commands and the workspace they and the file
/// tools share.
#[derive(Debug, Clone, Copy)]
pub struct Env<'a> {
    /// Runs commands under a policy and limits.
    pub sandbox: &'a Sandbox,
    /// The directory the commands work in and the file tools read and write.
    pub workspace: &'a Workspace,
}

/// How a call ended, coarsely: enough for a program to count and a model to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// The tool did what was asked. For `shell` it means the command ran to its end by itself,
    /// whatever its exit status was; the status is in the text and in `exit_status`.
    Ok,
    /// The tool could not do it (a file that is not there, a command that was killed, a text
    /// that was not found).
    Failed,
    /// The arguments were not valid, or the call was not a call.
    InvalidArguments,
    /// There is no tool of that name.
    UnknownTool,
    /// The policy refused it.
    Denied,
    /// It ran past its time limit and was stopped.
    TimedOut,
}

/// What a tool returns: a status and the text a model is shown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResult {
    /// How it ended.
    pub status: Status,
    /// What the model is shown.
    pub text: String,
    /// For a command that ran to its end: its exit status. `None` for everything else.
    pub exit_status: Option<i32>,
}

impl ToolResult {
    fn with(status: Status, text: impl Into<String>) -> ToolResult {
        ToolResult { status, text: text.into(), exit_status: None }
    }

    /// A call that did what was asked.
    pub fn ok(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::Ok, text)
    }

    /// A call that could not do what was asked.
    pub fn failed(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::Failed, text)
    }

    /// A call with arguments that are not valid.
    pub fn invalid(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::InvalidArguments, text)
    }

    /// A call to a tool that does not exist.
    pub fn unknown(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::UnknownTool, text)
    }

    /// A call the policy refused.
    pub fn denied(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::Denied, text)
    }

    /// A call that ran too long.
    pub fn timed_out(text: impl Into<String>) -> ToolResult {
        ToolResult::with(Status::TimedOut, text)
    }

    /// Whether the status is [`Status::Ok`].
    pub fn is_ok(&self) -> bool {
        self.status == Status::Ok
    }
}

/// A tool. A call gives it arguments that have passed its schema.
pub trait Tool {
    /// The name, description and schema.
    fn spec(&self) -> &ToolSpec;

    /// Does the work. The arguments have been checked against `spec().schema()`, so a required
    /// parameter is there and has its kind. It must not panic for any valid arguments; if it
    /// does, the registry reports that the tool crashed and the agent goes on.
    fn call(&self, args: &Args, env: &Env<'_>) -> ToolResult;
}
