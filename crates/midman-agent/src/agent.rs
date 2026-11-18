// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-agent.md, section "agent.rs"
// ============================================================================
//! The loop: prompt, reply, call, result, until an answer or a limit.

use crate::model::Model;
use crate::task::{run_checks, Score, Task};
use midman_tools::{CallRecord, Env, Registry, Status, ToolResult};
use std::fmt::Write as _;
use std::time::{Duration, Instant};

/// The limits of an episode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// The most replies the model may write.
    pub max_turns: usize,
    /// The longest an episode may run, checked before each reply.
    pub wall_time: Duration,
    /// How many calls in a row that are not calls (not valid JSON, no such tool, wrong
    /// arguments) end the episode.
    pub max_unreadable: usize,
    /// The longest prompt, in bytes; the oldest steps are left out of a longer one.
    pub max_prompt_bytes: usize,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            max_turns: 20,
            wall_time: Duration::from_secs(600),
            max_unreadable: 3,
            max_prompt_bytes: 64 * 1024,
        }
    }
}

/// One reply of the model and what came of it.
#[derive(Debug, Clone, PartialEq)]
pub struct Step {
    /// What the model wrote.
    pub reply: String,
    /// The call found in it, if there was one.
    pub call: Option<String>,
    /// What the tools said, if there was a call.
    pub result: Option<ToolResult>,
}

/// How an episode ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// The model wrote a reply with no call in it: this is the answer.
    Answered(String),
    /// It used all its turns.
    TurnLimit,
    /// It ran out of time.
    WallLimit,
    /// Too many calls in a row were not calls.
    Unreadable,
    /// The model could not write a reply; this is why.
    ModelFailed(String),
}

/// The record of an episode.
#[derive(Debug, Clone, PartialEq)]
pub struct Episode {
    /// The name of the task.
    pub task: String,
    /// What happened, in order.
    pub steps: Vec<Step>,
    /// How it ended.
    pub outcome: Outcome,
    /// The checks of the task, run after the episode ended however it ended; `None` if the task
    /// has no checks.
    pub score: Option<Score>,
    /// What the registry recorded of the calls of this episode.
    pub calls: Vec<CallRecord>,
    /// How long it took, checks included.
    pub elapsed: Duration,
}

/// The end of the JSON object that starts at the start of `s`: the position after its closing
/// brace, or `None` if it never closes. Braces inside strings do not count.
fn object_end(s: &str) -> Option<usize> {
    let (mut depth, mut in_string, mut escaped) = (0usize, false, false);
    for (at, byte) in s.bytes().enumerate() {
        if in_string {
            match (escaped, byte) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => in_string = false,
                _ => {}
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(at + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// The call in a reply: the first `{...}` that has `"tool"` in it. An object that does not close
/// is returned up to the end of the reply, so the tools can say what is wrong with it. A reply
/// with braces but no `"tool"` (a piece of code, say) has no call.
pub fn extract_call(reply: &str) -> Option<&str> {
    let mut from = 0;
    while let Some(found) = reply[from..].find('{') {
        let start = from + found;
        let end = object_end(&reply[start..]).map_or(reply.len(), |n| start + n);
        let candidate = &reply[start..end];
        if candidate.contains("\"tool\"") {
            return Some(candidate);
        }
        from = start + 1;
    }
    None
}

fn history(steps: &[Step], left_out: usize) -> String {
    let mut out = String::new();
    if left_out > 0 {
        let _ = writeln!(out, "(the first {left_out} steps are left out)\n");
    }
    for step in &steps[left_out..] {
        let _ = write!(out, "### Assistant\n{}\n\n", step.reply.trim_end());
        if let Some(result) = &step.result {
            let _ = write!(out, "### Result\n{}\n\n", result.text.trim_end());
        }
    }
    out
}

/// The prompt for the next reply: the tools, the task, the steps so far and the cue for the
/// reply. If it is longer than `max_bytes`, the oldest steps are left out, a whole step at a
/// time, and the prompt says how many (the tools and the task always stay).
pub fn render_prompt(tools: &str, task: &str, steps: &[Step], max_bytes: usize) -> String {
    let head = format!("{tools}### Task\n{task}\n\n");
    let mut left_out = 0;
    loop {
        let prompt = format!("{head}{}### Assistant\n", history(steps, left_out));
        if prompt.len() <= max_bytes || left_out == steps.len() {
            return prompt;
        }
        left_out += 1;
    }
}

/// Runs one episode: asks the model, runs its calls, until it answers or a limit is reached,
/// then runs the checks of the task. Calls that are not valid (`InvalidArguments`,
/// `UnknownTool`) are answered with the tool's message so the model can correct them; any
/// other result, a failure included, is a call that was made.
pub fn run_episode(
    model: &mut dyn Model,
    registry: &mut Registry,
    env: &Env<'_>,
    task: &Task,
    config: &Config,
) -> Episode {
    let started = Instant::now();
    let first_record = registry.records().len();
    let tools = registry.prompt_text();
    let mut steps: Vec<Step> = Vec::new();
    let mut unreadable = 0usize;
    let outcome = loop {
        if steps.len() >= config.max_turns {
            break Outcome::TurnLimit;
        }
        if started.elapsed() >= config.wall_time {
            break Outcome::WallLimit;
        }
        let prompt = render_prompt(&tools, &task.prompt, &steps, config.max_prompt_bytes);
        let reply = match model.reply(&prompt) {
            Ok(reply) => reply,
            Err(e) => break Outcome::ModelFailed(e.to_string()),
        };
        let Some(call) = extract_call(&reply).map(str::to_string) else {
            let answer = reply.trim().to_string();
            steps.push(Step { reply, call: None, result: None });
            break Outcome::Answered(answer);
        };
        let result = registry.dispatch_text(env, &call);
        if matches!(result.status, Status::InvalidArguments | Status::UnknownTool) {
            unreadable += 1;
        } else {
            unreadable = 0;
        }
        steps.push(Step { reply, call: Some(call), result: Some(result) });
        if unreadable >= config.max_unreadable {
            break Outcome::Unreadable;
        }
    };
    let score = if task.checks.is_empty() { None } else { Some(run_checks(&task.checks, env)) };
    Episode {
        task: task.name.clone(),
        steps,
        outcome,
        score,
        calls: registry.records()[first_record..].to_vec(),
        elapsed: started.elapsed(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_call_is_the_first_object_with_a_tool_in_it() {
        let call = r#"{"tool": "shell", "arguments": {"command": "ls"}}"#;
        let cases: Vec<(String, Option<&str>)> = vec![
            (call.to_string(), Some(call)),
            (format!("I will look.\n{call}\nDone."), Some(call)),
            (format!("```json\n{call}\n```"), Some(call)),
            (format!("fn main() {{}}\nthen {call}"), Some(call)),
            (format!("{{\"note\": 1}} {call}"), Some(call)),
            ("the answer is 42".to_string(), None),
            ("fn f(tool: &str) { tool; }".to_string(), None),
            ("struct S { tool: u8 }".to_string(), None),
            ("fn main() { let x = 1; }".to_string(), None),
            (r#"{"name": "a"}"#.to_string(), None),
            (String::new(), None),
            (format!("{call} {call}"), Some(call)),
        ];
        for (reply, wanted) in cases {
            assert_eq!(extract_call(&reply), wanted, "{reply:?}");
        }
    }

    #[test]
    fn braces_and_quotes_inside_strings_do_not_end_an_object() {
        let call = r#"{"tool": "write_file", "arguments": {"path": "a", "content": "fn f() { \"x\" }\n}"}}"#;
        assert_eq!(extract_call(&format!("ok {call} more }}")), Some(call));
        // An escaped backslash before the closing quote.
        let tricky = r#"{"tool": "t", "arguments": {"a": "back\\"}}"#;
        assert_eq!(extract_call(&format!("{tricky} tail")), Some(tricky));
    }

    #[test]
    fn an_object_that_does_not_close_is_returned_to_the_end() {
        let reply = r#"I try: {"tool": "shell", "arguments": {"command": "ls""#;
        assert_eq!(extract_call(reply), Some(r#"{"tool": "shell", "arguments": {"command": "ls""#));
        assert_eq!(object_end("{\"a\": 1"), None);
        assert_eq!(object_end("{}x"), Some(2));
        assert_eq!(object_end("{\"}\": {}}"), Some(9));
    }

    fn step(reply: &str, result: Option<&str>) -> Step {
        Step {
            reply: reply.to_string(),
            call: result.map(|_| "{}".to_string()),
            result: result.map(ToolResult::ok),
        }
    }

    #[test]
    fn the_prompt_is_the_tools_the_task_the_steps_and_the_cue() {
        let steps = [step("first  ", Some("result one\n")), step("final answer", None)];
        let p = render_prompt("TOOLS\n", "do it", &steps, 10_000);
        assert_eq!(
            p,
            "TOOLS\n### Task\ndo it\n\n### Assistant\nfirst\n\n### Result\nresult one\n\n### Assistant\nfinal answer\n\n### Assistant\n"
        );
        assert_eq!(render_prompt("T\n", "x", &[], 100), "T\n### Task\nx\n\n### Assistant\n");
    }

    #[test]
    fn a_prompt_that_is_too_long_loses_its_oldest_steps_one_whole_step_at_a_time() {
        let steps: Vec<Step> =
            (1..=4).map(|n| step(&format!("reply {n}"), Some(&format!("result {n}")))).collect();
        let full = render_prompt("T\n", "x", &steps, usize::MAX);
        assert!(full.contains("reply 1") && !full.contains("left out"));
        let limit = full.len() - 1;
        let p = render_prompt("T\n", "x", &steps, limit);
        assert!(
            p.contains("(the first 1 steps are left out)")
                && !p.contains("reply 1")
                && p.contains("reply 2"),
            "{p}"
        );
        assert!(p.len() <= limit);
        // Nothing fits: the tools, the task and the cue stay and every step goes.
        let p = render_prompt("T\n", "x", &steps, 5);
        assert!(
            p.starts_with("T\n### Task\nx\n\n(the first 4 steps are left out)")
                && p.ends_with("### Assistant\n"),
            "{p}"
        );
        assert!(!p.contains("reply"));
    }

    #[test]
    fn the_default_limits_are_the_ones_documented() {
        let c = Config::default();
        assert_eq!((c.max_turns, c.max_unreadable, c.max_prompt_bytes), (20, 3, 65_536));
        assert_eq!(c.wall_time, Duration::from_secs(600));
    }

    #[test]
    fn an_escaped_quote_does_not_end_a_string_so_braces_after_it_do_not_count() {
        let call = r#"{"tool": "t", "arguments": {"a": "say \"{\" now"}}"#;
        assert_eq!(extract_call(&format!("{call} and {{ more")), Some(call));
        assert_eq!(object_end(r#"{"a": "\"{"} x"#), Some(12));
    }

    #[test]
    fn a_prompt_exactly_as_long_as_the_limit_is_not_cut() {
        let steps: Vec<Step> = (1..=3).map(|n| step(&format!("reply {n}"), Some("r"))).collect();
        let full = render_prompt("T\n", "x", &steps, usize::MAX);
        assert_eq!(render_prompt("T\n", "x", &steps, full.len()), full);
        assert_ne!(render_prompt("T\n", "x", &steps, full.len() - 1), full);
    }
}
