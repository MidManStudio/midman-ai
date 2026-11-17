// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "lib.rs"
// ============================================================================
//! midman-tools: the tools an agent may call.
//!
//! - [`json`] reads and writes JSON strictly: a model's call arrives as text.
//! - [`Schema`] says what a tool's arguments may be and checks them, reporting every problem at
//!   once, so that one reply can put them all right.
//! - [`Tool`] is what a tool is; [`Registry`] holds the tools, takes a call as text, checks it,
//!   runs the tool (a tool that panics does not take the agent down), cuts a long result in the
//!   middle and keeps a record of every call.
//! - The built-in tools are `shell`, `read_file`, `write_file`, `list_dir`,
//!   `replace_in_file` and `apply_patch` ([`register_builtin`]). They work in a `midman-sandbox` workspace, so
//!   what a command writes is there for the next call and for the file tools, and no tool
//!   follows a link that a command left behind.
//! - [`terminal`] writes a session of commands, outputs and exit statuses as training text,
//!   with the tokenizer's `<|command|>`, `<|output|>` and `<|exit_status|>` tokens.
//!
//! ```
//! use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox, Workspace};
//! use midman_tools::{register_builtin, Env, Registry, Status};
//!
//! let mut policy = Policy::new(&["bash"]);
//! policy.network = Network::Allowed; // the plain backend cannot deny it
//! let sandbox = Sandbox::new(policy, Limits::default(), Backend::Plain).unwrap();
//! let workspace = Workspace::create(std::env::temp_dir()).unwrap();
//! let env = Env { sandbox: &sandbox, workspace: &workspace };
//!
//! let mut registry = Registry::new(10_000);
//! register_builtin(&mut registry).unwrap();
//!
//! let call = r#"{"tool": "write_file", "arguments": {"path": "hello.sh", "content": "echo hello\n"}}"#;
//! assert_eq!(registry.dispatch_text(&env, call).status, Status::Ok);
//! let result = registry.dispatch_text(&env, r#"{"tool": "shell", "arguments": {"command": "bash hello.sh"}}"#);
//! assert_eq!(result.exit_status, Some(0));
//! assert!(result.text.contains("hello"));
//! ```

pub mod builtin;
pub mod json;
pub mod patch;
pub mod registry;
pub mod scaffold;
pub mod schema;
pub mod terminal;
pub mod tool;

pub use builtin::{register_builtin, ListDir, ReadFile, ReplaceInFile, ShellTool, WriteFile};
pub use json::Value;
pub use patch::ApplyPatch;
pub use registry::{truncate_middle, CallRecord, Registry};
pub use scaffold::{ScaffoldConfig, ScaffoldTool};
pub use schema::{Args, Kind, Param, Problem, Schema};
pub use tool::{Env, Status, Tool, ToolResult, ToolSpec};
