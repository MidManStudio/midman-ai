// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/common/mod.rs"
// ============================================================================
//! A registry, a sandbox and a workspace, ready to call tools through.
#![allow(dead_code)]

use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox, Workspace};
use midman_tools::json::to_json;
use midman_tools::{register_builtin, Env, Registry, ToolResult, Value};
use std::path::PathBuf;
use std::time::Duration;

/// Everything a call needs.
pub struct Rig {
    pub sandbox: Sandbox,
    pub workspace: Workspace,
    pub registry: Registry,
}

/// An empty directory of the test's own for the workspace, so a test can see that nothing else
/// is made there.
pub fn root(name: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!("midman-tools-it-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root).unwrap();
    root
}

/// Limits with a short wall-clock limit and a small output limit.
pub fn limits(wall_ms: u64, output: usize) -> Limits {
    Limits {
        wall_time: Duration::from_millis(wall_ms),
        max_output_bytes: output,
        ..Limits::default()
    }
}

impl Rig {
    /// The plain backend (which cannot deny the network), allowing `bash` and `sh`.
    pub fn plain(name: &str, wall_ms: u64, output: usize, result_bytes: usize) -> Rig {
        let mut policy = Policy::new(&["bash", "sh"]);
        policy.network = Network::Allowed;
        Rig::with(name, policy, Backend::Plain, limits(wall_ms, output), result_bytes)
            .expect("the plain backend works here")
    }

    /// A rig with this policy and backend, or why it could not be made.
    pub fn with(
        name: &str,
        policy: Policy,
        backend: Backend,
        limits: Limits,
        result_bytes: usize,
    ) -> Result<Rig, String> {
        let root = root(name);
        let sandbox = Sandbox::new(policy, limits, backend)
            .and_then(|s| s.with_scratch_root(&root))
            .map_err(|e| e.to_string())?;
        let workspace = Workspace::create(&root).map_err(|e| e.to_string())?;
        let mut registry = Registry::new(result_bytes);
        register_builtin(&mut registry).unwrap();
        Ok(Rig { sandbox, workspace, registry })
    }

    /// Calls a tool with arguments given as pairs.
    pub fn call(&mut self, tool: &str, arguments: &[(&str, Value)]) -> ToolResult {
        let call = Value::Object(vec![
            ("tool".to_string(), Value::String(tool.to_string())),
            (
                "arguments".to_string(),
                Value::Object(
                    arguments.iter().map(|(k, v)| ((*k).to_string(), v.clone())).collect(),
                ),
            ),
        ]);
        let env = Env { sandbox: &self.sandbox, workspace: &self.workspace };
        self.registry.dispatch_text(&env, &to_json(&call))
    }

    /// Calls `shell` with a command.
    pub fn shell(&mut self, command: &str) -> ToolResult {
        self.call("shell", &[("command", s(command))])
    }
}

/// A string value.
pub fn s(text: &str) -> Value {
    Value::String(text.to_string())
}

/// An integer value.
pub fn n(number: i64) -> Value {
    Value::Int(number)
}
