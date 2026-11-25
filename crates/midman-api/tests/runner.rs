// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-api.md, section "tests/runner.rs"
// ============================================================================
//! The runner with a small random model (the Smoke shape) and a bytes-only vocabulary.

mod common;

use common::{model_bytes, tokenizer_text};
use midman_api::Runner;
use midman_runtime::{Finish, LoadedModel, Request};

fn loaded() -> LoadedModel {
    LoadedModel::from_bytes(&model_bytes(1), &tokenizer_text(), None).unwrap()
}

fn request(prompt: &str, max_new: usize) -> Request {
    Request { prompt: prompt.to_string(), max_new, ..Request::default() }
}

fn write_all(runner: &mut Runner, size: usize) -> String {
    let mut text = String::new();
    loop {
        let step = runner.step(size).unwrap();
        text.push_str(&step.text);
        if step.finish.is_some() {
            return text;
        }
    }
}

#[test]
fn a_runner_writes_what_the_model_writes() {
    let model = loaded();
    let req = Request { seed: 3, ..request("fn main", 30) };
    let want = model.generate(&req, |_| true).unwrap();
    let mut runner = Runner::new(loaded());
    runner.start(&req).unwrap();
    assert_eq!(write_all(&mut runner, 4), want.text);
    let report = runner.report().unwrap();
    assert_eq!(report.finish, Some(want.finish));
    assert_eq!(report.new_tokens, want.new_tokens);
    assert_eq!(report.prompt_tokens, want.prompt_tokens);
    assert_eq!(report.dropped_tokens, want.dropped_tokens);
    assert_eq!(runner.info(), model.info());
}

#[test]
fn nothing_can_be_done_before_a_text_is_started() {
    let mut runner = Runner::new(loaded());
    for message in [
        runner.step(1).unwrap_err().to_string(),
        runner.stop().unwrap_err().to_string(),
        runner.report().unwrap_err().to_string(),
    ] {
        assert!(message.contains("start a text first"), "{message}");
    }
}

#[test]
fn starting_again_replaces_the_text_and_a_bad_start_leaves_none() {
    let mut runner = Runner::new(loaded());
    runner.start(&request("one", 10)).unwrap();
    runner.step(2).unwrap();
    let second = Request { seed: 8, ..request("two", 12) };
    runner.start(&second).unwrap();
    assert_eq!(runner.report().unwrap().new_tokens, 0, "a fresh text");
    let want = loaded().generate(&second, |_| true).unwrap();
    assert_eq!(write_all(&mut runner, 5), want.text);
    // A request that is refused leaves no text being written, not the old one.
    assert!(runner.start(&request("x", 0)).is_err());
    assert!(runner.step(1).is_err());
}

#[test]
fn a_stopped_text_is_over_and_many_restarts_and_drops_are_safe() {
    // The writer points into the model: start and drop in every order, many times.
    for round in 0..40 {
        let mut runner = Runner::new(loaded());
        for k in 0..3 {
            runner.start(&request("fn", 20)).unwrap();
            runner.step(1 + (round + k) % 3).unwrap();
        }
        if round % 2 == 0 {
            let stopped = runner.stop().unwrap();
            assert_eq!(stopped.finish, Some(Finish::Stopped));
            assert_eq!(runner.report().unwrap().finish, Some(Finish::Stopped));
        }
        // Dropped here with a writer in it (or not).
    }
}
