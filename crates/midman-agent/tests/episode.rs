// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-agent.md, section "tests/episode.rs"
// ============================================================================
//! Episodes with scripted models, through the real tools, a real sandbox and a real workspace.
#![cfg(target_os = "linux")]

use midman_agent::{run_checks, run_episode, Check, Config, Episode, Outcome, ScriptedModel, Task};
use midman_sandbox::{Backend, Limits, Network, Policy, Sandbox, Workspace};
use midman_tools::{register_builtin, Env, Registry, Status};
use std::path::PathBuf;
use std::time::Duration;

struct Rig {
    sandbox: Sandbox,
    workspace: Workspace,
    registry: Registry,
}

impl Rig {
    fn new(name: &str) -> Rig {
        let root: PathBuf =
            std::env::temp_dir().join(format!("midman-agent-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(root.join("scratch")).unwrap();
        let mut policy = Policy::new(&["bash", "sh"]);
        policy.network = Network::Allowed;
        let limits = Limits { wall_time: Duration::from_secs(20), ..Limits::default() };
        let sandbox = Sandbox::new(policy, limits, Backend::Plain)
            .and_then(|s| s.with_scratch_root(root.join("scratch")))
            .expect("the plain backend works here");
        let workspace = Workspace::create(&root).unwrap();
        let mut registry = Registry::new(8 * 1024);
        register_builtin(&mut registry).unwrap();
        Rig { sandbox, workspace, registry }
    }

    fn run(&mut self, model: &mut ScriptedModel, task: &Task, config: &Config) -> Episode {
        let env = Env { sandbox: &self.sandbox, workspace: &self.workspace };
        run_episode(model, &mut self.registry, &env, task, config)
    }

    fn file(&self, path: &str) -> Option<String> {
        self.workspace
            .read_file(path, 1 << 20)
            .ok()
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    }
}

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

/// The text of a call: `{"tool": ..., "arguments": {...}}` with string arguments.
fn call(tool: &str, args: &[(&str, &str)]) -> String {
    let args: Vec<String> = args.iter().map(|(k, v)| format!("\"{k}\": \"{}\"", esc(v))).collect();
    format!("{{\"tool\": \"{tool}\", \"arguments\": {{{}}}}}", args.join(", "))
}

fn task(checks: Vec<Check>) -> Task {
    Task { name: "t".to_string(), prompt: "Do the thing.".to_string(), checks }
}

const BROKEN: &str = "#!/bin/sh\ntotal=0\nfor n in 1 2 3 4; do\n  total=$((total + n))\ndone\n# print the total\necho \"total: $totl\"\n";

const FIX: &str = "--- a/sum.sh\n+++ b/sum.sh\n@@ -5,3 +5,3 @@\n done\n # print the total\n-echo \"total: $totl\"\n+echo \"total: $total\"\n";

#[test]
fn an_agent_fixes_a_script_with_the_real_tools_and_the_checks_give_the_reward() {
    let mut rig = Rig::new("fix");
    let replies = [
        call("write_file", &[("path", "sum.sh"), ("content", BROKEN)]),
        call("shell", &[("command", "sh sum.sh")]),
        call("apply_patch", &[("patch", FIX)]),
        call("shell", &[("command", "sh sum.sh")]),
        "The script printed an empty total because of a typo; it now prints 10.".to_string(),
    ];
    let refs: Vec<&str> = replies.iter().map(String::as_str).collect();
    let mut model = ScriptedModel::new(&refs);
    let t = task(vec![
        Check::Shell("sh sum.sh | grep -q 'total: 10'".to_string()),
        Check::FileContains { path: "sum.sh".to_string(), text: "$total\"".to_string() },
        Check::Missing("sum.sh.orig".to_string()),
    ]);
    let ep = rig.run(&mut model, &t, &Config::default());
    assert_eq!(
        ep.outcome,
        Outcome::Answered(
            "The script printed an empty total because of a typo; it now prints 10.".to_string()
        )
    );
    assert_eq!(ep.steps.len(), 5);
    let tools: Vec<(&str, Status)> = ep.calls.iter().map(|c| (c.tool.as_str(), c.status)).collect();
    assert_eq!(
        tools,
        [
            ("write_file", Status::Ok),
            ("shell", Status::Ok),
            ("apply_patch", Status::Ok),
            ("shell", Status::Ok)
        ]
    );
    let score = ep.score.as_ref().expect("the task has checks");
    assert!(score.all_passed(), "{score:?}");
    assert!((score.reward() - 1.0).abs() < 1e-12);
    assert_eq!(rig.file("sum.sh").unwrap().lines().last(), Some("echo \"total: $total\""));
    // The model saw its own results: the second prompt has the file tool's result, the fifth
    // has the output of the fixed script.
    let prompts = model.prompts();
    assert_eq!(prompts.len(), 5);
    assert!(
        prompts[0].contains("### Task\nDo the thing.") && prompts[0].contains("### apply_patch")
    );
    assert!(prompts[1].contains("### Result\ncreated sum.sh"), "{}", prompts[1]);
    assert!(prompts[4].contains("total: 10"), "{}", prompts[4]);
    assert!(prompts[4].ends_with("### Assistant\n"));
    assert!(!prompts[0].contains("### Result"));
}

#[test]
fn the_score_is_taken_after_a_failure_too_and_says_what_failed() {
    let mut rig = Rig::new("score");
    let mut model = ScriptedModel::new(&["I give up."]);
    rig.workspace.write_file("exists.txt", b"hello\n").unwrap();
    let t = task(vec![
        Check::Shell("exit 3".to_string()),
        Check::Shell("echo fine".to_string()),
        Check::FileEquals { path: "exists.txt".to_string(), content: "hello\n".to_string() },
        Check::FileEquals { path: "exists.txt".to_string(), content: "other\n".to_string() },
        Check::FileEquals { path: "absent.txt".to_string(), content: String::new() },
        Check::FileContains { path: "exists.txt".to_string(), text: "bye".to_string() },
        Check::Missing("exists.txt".to_string()),
        Check::Missing("absent.txt".to_string()),
    ]);
    let ep = rig.run(&mut model, &t, &Config::default());
    let score = ep.score.unwrap();
    let passed: Vec<bool> = score.results.iter().map(|r| r.passed).collect();
    assert_eq!(passed, [false, true, true, false, false, false, false, true]);
    assert_eq!((score.passed(), score.total()), (3, 8));
    assert!((score.reward() - 0.375).abs() < 1e-12);
    assert!(score.results[0].detail.starts_with("exit status 3"), "{}", score.results[0].detail);
    assert_eq!(score.results[3].detail, "it has 6 bytes of other text");
    assert!(score.results[4].detail.contains("absent.txt"), "{}", score.results[4].detail);
    assert_eq!(score.results[5].detail, "the text is not in it");
    assert!(score.results[6].detail.contains("File"), "{}", score.results[6].detail);
    assert_eq!(score.results[1].detail, "");
    assert_eq!(score.results[0].description, "`exit 3` exits with status 0");
    // The same checks run by themselves give the same score.
    let env = Env { sandbox: &rig.sandbox, workspace: &rig.workspace };
    assert_eq!(run_checks(&t.checks, &env), score);
}

#[test]
fn a_task_without_checks_has_no_score() {
    let mut rig = Rig::new("nochecks");
    let ep = rig.run(&mut ScriptedModel::new(&["  done \n"]), &task(vec![]), &Config::default());
    assert_eq!(ep.score, None);
    assert_eq!(ep.outcome, Outcome::Answered("done".to_string()));
    assert_eq!(ep.task, "t");
    assert!(ep.calls.is_empty());
}

#[test]
fn calls_that_are_not_calls_are_answered_with_the_message_and_three_in_a_row_end_the_episode() {
    let mut rig = Rig::new("unreadable");
    let replies = [
        r#"{"tool": "nope", "arguments": {}}"#,
        r#"{"tool": "shell", "arguments": {}}"#,
        r#"let me try {"tool": "read_file", "arguments": {"path": "#,
        "never reached",
    ];
    let mut model = ScriptedModel::new(&replies);
    let ep = rig.run(&mut model, &task(vec![Check::Missing("x".to_string())]), &Config::default());
    assert_eq!(ep.outcome, Outcome::Unreadable);
    assert_eq!(ep.steps.len(), 3);
    assert_eq!(model.remaining(), 1);
    let statuses: Vec<Status> =
        ep.steps.iter().map(|s| s.result.as_ref().unwrap().status).collect();
    assert_eq!(statuses, [Status::UnknownTool, Status::InvalidArguments, Status::InvalidArguments]);
    let p = &model.prompts()[1];
    assert!(p.contains("There is no tool called `nope`. The tools are:"), "{p}");
    let p = &model.prompts()[2];
    assert!(p.contains("command"), "the message for a missing argument names it: {p}");
    assert!(ep.score.unwrap().all_passed(), "the checks run after any ending");
}

#[test]
fn a_valid_call_resets_the_count_and_a_failed_call_is_not_unreadable() {
    let mut rig = Rig::new("streak");
    let bad = r#"{"tool": "nope"}"#;
    let good = call("list_dir", &[("path", ".")]);
    let replies = [bad, bad, good.as_str(), bad, bad, "all done"];
    let ep = rig.run(&mut ScriptedModel::new(&replies), &task(vec![]), &Config::default());
    assert_eq!(ep.outcome, Outcome::Answered("all done".to_string()));
    assert_eq!(ep.steps.len(), 6);
    // A tool that fails (no such file) is a call that was made, however often.
    let read = call("read_file", &[("path", "missing.txt")]);
    let many: Vec<&str> = vec![read.as_str(); 6];
    let config = Config { max_turns: 5, ..Config::default() };
    let ep = rig.run(&mut ScriptedModel::new(&many), &task(vec![]), &config);
    assert_eq!(ep.outcome, Outcome::TurnLimit);
    assert!(ep.steps.iter().all(|s| s.result.as_ref().unwrap().status == Status::Failed));
}

#[test]
fn the_limits_end_an_episode_before_the_model_is_asked_again() {
    let mut rig = Rig::new("limits");
    let list = call("list_dir", &[("path", ".")]);
    let replies: Vec<&str> = vec![list.as_str(); 10];
    let mut model = ScriptedModel::new(&replies);
    let ep = rig.run(&mut model, &task(vec![]), &Config { max_turns: 4, ..Config::default() });
    assert_eq!((ep.outcome, ep.steps.len(), model.prompts().len()), (Outcome::TurnLimit, 4, 4));
    let mut model = ScriptedModel::new(&replies);
    let ep = rig.run(
        &mut model,
        &task(vec![]),
        &Config { wall_time: Duration::ZERO, ..Config::default() },
    );
    assert_eq!((ep.outcome, ep.steps.len(), model.prompts().len()), (Outcome::WallLimit, 0, 0));
    let mut model = ScriptedModel::new(&[]);
    let ep = rig.run(&mut model, &task(vec![]), &Config::default());
    match ep.outcome {
        Outcome::ModelFailed(why) => {
            assert!(why.contains("the script has no more replies"), "{why}")
        }
        other => panic!("{other:?}"),
    }
    let mut model = ScriptedModel::new(&replies);
    let ep = rig.run(&mut model, &task(vec![]), &Config { max_turns: 0, ..Config::default() });
    assert_eq!((ep.outcome, model.prompts().len()), (Outcome::TurnLimit, 0));
}

#[test]
fn an_answer_with_braces_but_no_call_is_an_answer() {
    let mut rig = Rig::new("braces");
    let mut model =
        ScriptedModel::new(&["Here it is:\n```rust\nfn main() { println!(\"{}\", 1); }\n```"]);
    let ep = rig.run(&mut model, &task(vec![]), &Config::default());
    assert!(
        matches!(ep.outcome, Outcome::Answered(ref a) if a.contains("fn main()")),
        "{:?}",
        ep.outcome
    );
    assert!(ep.steps[0].call.is_none() && ep.steps[0].result.is_none());
}

#[test]
fn a_long_history_is_cut_from_the_front_and_the_prompt_says_so() {
    let mut rig = Rig::new("cut");
    let list = call("list_dir", &[("path", ".")]);
    let mut replies = vec![list.as_str(); 6];
    replies.push("done");
    let mut model = ScriptedModel::new(&replies);
    let config = Config { max_prompt_bytes: rig_prompt_floor(&mut rig) + 300, ..Config::default() };
    let ep = rig.run(&mut model, &task(vec![]), &config);
    assert_eq!(ep.outcome, Outcome::Answered("done".to_string()));
    let last = model.prompts().last().unwrap();
    assert!(last.len() <= config.max_prompt_bytes, "{} > {}", last.len(), config.max_prompt_bytes);
    assert!(last.contains("steps are left out"), "{}", &last[last.len().saturating_sub(400)..]);
    assert!(last.contains("### Task\nDo the thing."));
    assert!(model.prompts()[0].len() <= config.max_prompt_bytes);
}

/// The size of the prompt with no steps: the tools and the task.
fn rig_prompt_floor(rig: &mut Rig) -> usize {
    let mut model = ScriptedModel::new(&["x"]);
    rig.run(&mut model, &task(vec![]), &Config::default());
    model.prompts()[0].len()
}

#[test]
fn each_episode_records_only_its_own_calls() {
    let mut rig = Rig::new("records");
    let list = call("list_dir", &[("path", ".")]);
    let first =
        rig.run(&mut ScriptedModel::new(&[list.as_str(), "a"]), &task(vec![]), &Config::default());
    let second = rig.run(
        &mut ScriptedModel::new(&[list.as_str(), list.as_str(), "b"]),
        &task(vec![]),
        &Config::default(),
    );
    assert_eq!((first.calls.len(), second.calls.len()), (1, 2));
    assert_eq!(rig.registry.records().len(), 3);
}
