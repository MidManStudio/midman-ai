// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-agent.md, section "lib.rs"
// ============================================================================
//! midman-agent: the loop that lets a model use the tools.
//!
//! A [`Model`] is given a prompt (the tools, the task and what has happened so far) and writes
//! a reply. A reply with a call in it (a JSON object with a `"tool"`) is run through the
//! tools of `midman-tools`, in a sandbox, and the result goes into the next prompt; a reply
//! with no call is the answer. [`run_episode`] runs that loop under a budget and records every
//! step, and the [`Check`]s of a [`Task`] then give the episode a score from what is in the
//! workspace afterwards (a command that exits 0, a file with the right text), which is a reward
//! that needs no judge.
//!
//! The crate has no model of its own. A [`ScriptedModel`] plays recorded replies, for tests and
//! for replaying an episode; a model that is the trained network goes behind the same trait.

pub mod agent;
pub mod model;
pub mod task;

pub use agent::{extract_call, render_prompt, run_episode, Config, Episode, Outcome, Step};
pub use model::{Model, ScriptedModel};
pub use task::{run_checks, Check, CheckResult, Score, Task};
