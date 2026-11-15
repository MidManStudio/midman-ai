// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tools.md, section "tests/terminal.rs"
// ============================================================================
//! The terminal-session text against the tokenizer that will read it.
#![cfg(target_os = "linux")]

mod common;

use common::Rig;
use midman_tokenizer::{default_special_tokens, SpecialMode, Tokenizer};
use midman_tools::terminal::{render_session, Turn, COMMAND, EXIT_STATUS, OUTPUT};

fn tokenizer() -> Tokenizer {
    Tokenizer::new(Default::default(), Vec::new(), default_special_tokens()).unwrap()
}

#[test]
fn the_tokens_are_exactly_the_tokenizers() {
    assert_eq!(COMMAND, midman_tokenizer::COMMAND);
    assert_eq!(OUTPUT, midman_tokenizer::OUTPUT);
    assert_eq!(EXIT_STATUS, midman_tokenizer::EXIT_STATUS);
}

#[test]
fn a_rendered_session_encodes_with_one_special_token_for_each_marker_in_order() {
    let t = tokenizer();
    let turns = vec![
        Turn { command: "ls -l".into(), output: "total 0\n".into(), exit_status: 0 },
        Turn {
            command: "cat missing".into(),
            output: "cat: missing: No such file\n".into(),
            exit_status: 1,
        },
    ];
    let ids = t.encode(&render_session(&turns), SpecialMode::Recognize);
    let (c, o, e) = (
        t.special_id(COMMAND).unwrap(),
        t.special_id(OUTPUT).unwrap(),
        t.special_id(EXIT_STATUS).unwrap(),
    );
    let markers: Vec<u32> = ids.iter().copied().filter(|id| [c, o, e].contains(id)).collect();
    assert_eq!(
        markers,
        vec![c, o, e, c, o, e],
        "each marker is one token, in the order of the session"
    );
    // Read as plain text, as the training data is, the markers are text and not special.
    let plain = t.encode(&render_session(&turns), SpecialMode::AsText);
    assert!(![c, o, e].iter().any(|id| plain.contains(id)));
    // The text of the session comes back from the ids.
    assert_eq!(t.decode(&ids).unwrap(), render_session(&turns));
}

#[test]
fn a_session_made_by_the_sandbox_is_a_turn_per_command() {
    let r = Rig::plain("terminal", 800, 1 << 20, 100_000);
    let env = midman_tools::Env { sandbox: &r.sandbox, workspace: &r.workspace };
    let mut turns = Vec::new();
    for command in ["echo hi", "echo oops >&2; exit 4", "sleep 30", "kill -9 $$"] {
        let spec = midman_sandbox::Spec::new("bash", &["-c", command]);
        let outcome = env.sandbox.run_in(&spec, env.workspace).unwrap();
        turns.push(Turn::from_outcome(command, &outcome));
    }
    let seen: Vec<(i32, &str)> = turns.iter().map(|t| (t.exit_status, t.output.as_str())).collect();
    assert_eq!(seen, vec![(0, "hi\n"), (4, "oops\n"), (124, ""), (137, "")]);
    assert_eq!(turns[0].render(), "<|command|>echo hi<|output|>hi\n<|exit_status|>0");
    let refused =
        env.sandbox.run_in(&midman_sandbox::Spec::new("rm", &["-rf", "x"]), env.workspace).unwrap();
    assert_eq!(Turn::from_outcome("rm -rf x", &refused).exit_status, -1);
}
