// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "chat.rs"
// ============================================================================
//! Conversations for the in-house corpus, so that the model learns to be talked to.
//!
//! The format of a turn is plain text, two lines of markers no other file of the corpus has:
//!
//! ```text
//! <|user|>
//! Write a function that returns the sum of a and b.
//! <|assistant|>
//! Sure.
//! ...
//! ```
//!
//! A file is one conversation (the data pipeline ends it with the end-of-text token). Two kinds
//! are written: requests for the functions the families make, asked and followed up in several
//! ways, and a little small talk. The chat page writes the same markers around what a person
//! types (`web/chat/turns.js`).

use crate::requests::{ask_comment, example_comment};
use crate::synth::{example_of, is_verb_sentence, Func, Gen};

/// The line before what the person says.
pub const USER: &str = "<|user|>\n";
/// The line before the answer.
pub const ASSISTANT: &str = "<|assistant|>\n";

/// The share of the conversations, in percent, that are small talk; the rest ask for code.
pub(crate) const SMALL_TALK_PERCENT: usize = 12;

/// Ways to ask for a function; `{}` is what it does, as in "returns the sum of a and b".
const ASKS: [(&str, &str); 6] = [
    ("Write a function that ", "."),
    ("Can you write a function that ", "?"),
    ("How do I write a function that ", "?"),
    ("I need a function that ", "."),
    ("Please write a Rust function that ", "."),
    ("Give me a function that ", "."),
];

/// What the answer may say before the code.
const OPENERS: [&str; 5] =
    ["", "Sure.\n", "Here it is:\n", "Here is a function that does that:\n", "Of course.\n"];

/// Thanks and what is said back.
const THANKS: [&str; 4] = ["Thanks!", "Thank you.", "thanks", "Great, thank you!"];
const WELCOMES: [&str; 3] = ["You're welcome.", "Happy to help.", "Any time."];

/// Small talk: what may be said, and what may be answered.
const SMALL_TALK: [(&[&str], &[&str]); 9] = [
    (
        &["Hi", "Hello", "Hey", "Hi there", "hello", "hi"],
        &["Hello! How can I help you?", "Hi! What would you like to do?", "Hey there. What can I help with?"],
    ),
    (
        &["Good morning", "Good evening", "Good afternoon"],
        &["Hello! How can I help you today?", "Good to see you. What can I do for you?"],
    ),
    (
        &["Who are you?", "What are you?", "What is your name?", "Tell me about yourself."],
        &[
            "I am MidMan, a small AI model that is still learning.",
            "My name is MidMan. I am a small model, trained from scratch in Rust.",
        ],
    ),
    (
        &["What can you do?", "How can you help me?", "What are you good at?"],
        &[
            "I can try to write short Rust functions and chat a little. I am small, so I often get things wrong.",
            "You can ask me for a small Rust function. Please check what I write.",
        ],
    ),
    (
        &["How are you?", "How are you doing?", "how are you"],
        &["I am doing well, thank you. How can I help?", "Very well, thanks. What would you like to do?"],
    ),
    (
        &["Are you a human?", "Are you a real person?", "Am I talking to a person?"],
        &["No, I am an AI model.", "No. I am a computer program that writes text."],
    ),
    (
        &["Can you help me?", "I need help.", "I have a question."],
        &["Sure. Tell me what you need.", "Of course. What is the problem?"],
    ),
    (&["Thanks", "Thank you"], &["You're welcome.", "Happy to help."]),
    (&["Bye", "Goodbye", "See you later"], &["Goodbye!", "See you later.", "Bye! Good luck."]),
];

fn pick<'a>(gen: &mut Gen, from: &[&'a str]) -> &'a str {
    from[gen.below(from.len())]
}

/// One exchange: what the person says and the answer.
pub fn turn(user: &str, assistant: &str) -> String {
    format!("{USER}{user}\n{ASSISTANT}{assistant}\n")
}

/// A conversation of one to three exchanges of small talk. (The shard builder drops a file that
/// is a copy of another, and several exchanges in a file make copies rarer.)
pub(crate) fn small_talk(gen: &mut Gen) -> String {
    let mut out = String::new();
    let exchanges = 1 + gen.below(3);
    for _ in 0..exchanges {
        let (said, answers) = SMALL_TALK[gen.below(SMALL_TALK.len())];
        out.push_str(&turn(pick(gen, said), pick(gen, answers)));
    }
    out
}

/// A function's source without the comment above it.
fn code(f: &Func) -> String {
    let text = f.render(true, "//");
    text.lines().skip_while(|line| line.starts_with("//")).map(|line| format!("{line}\n")).collect()
}

/// A conversation that asks for what a family made: the functions of `made` (the last is the one
/// asked for, the ones before it are what it calls), sometimes followed by a question about it
/// or by thanks. `None` if its comment is not a sentence a request can be made from.
pub(crate) fn about(gen: &mut Gen, made: &[Func]) -> Option<String> {
    let f = made.last()?;
    let comment = f.comment.split('\n').next().unwrap_or("");
    if !is_verb_sentence(comment) {
        return None;
    }
    let asked = ask_comment(comment);
    // What it does: "returns the sum of a and b", without the full stop.
    let does = asked.strip_prefix("Write a function that ")?.trim_end_matches('.');
    let (before, after) = ASKS[gen.below(ASKS.len())];
    let source: Vec<String> = made.iter().map(code).collect();
    let answer = format!("{}```rust\n{}```", pick(gen, &OPENERS), source.join("\n"));
    let mut out = turn(&format!("{before}{does}{after}"), &answer);
    match gen.below(10) {
        0 => out.push_str(&turn("What does it do?", &format!("It {does}."))),
        1 => {
            if let Some((call, want)) = example_of(&f.name, &f.tests) {
                let question = pick(gen, &["Can you give an example?", "Show me an example."]);
                out.push_str(&turn(question, &example_comment(&call, &want)));
            }
        }
        2 => out.push_str(&turn(pick(gen, &THANKS), pick(gen, &WELCOMES))),
        _ => {}
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn function(comment: &str) -> Func {
        Func {
            family: "t",
            comment: comment.to_string(),
            name: "add".to_string(),
            params: "a: i32, b: i32".to_string(),
            ret: "i32".to_string(),
            body: "a + b".to_string(),
            tests: vec!["assert_eq!(add(2, 3), 5);".to_string()],
        }
    }

    /// The exchanges of a conversation, or a panic if it is not in the format.
    fn exchanges(text: &str) -> Vec<(String, String)> {
        let rest = text.strip_prefix(USER).expect("it starts with the person");
        rest.split(USER)
            .map(|part| {
                let (said, answer) = part.split_once(ASSISTANT).expect("every turn is answered");
                assert!(said.ends_with('\n') && answer.ends_with('\n'), "{text}");
                assert!(!said.trim().is_empty() && !answer.trim().is_empty(), "{text}");
                (said.trim_end().to_string(), answer.trim_end().to_string())
            })
            .collect()
    }

    #[test]
    fn a_turn_is_the_two_markers_each_with_its_line() {
        assert_eq!(turn("hi", "hello"), "<|user|>\nhi\n<|assistant|>\nhello\n");
    }

    #[test]
    fn small_talk_is_one_to_three_exchanges_from_the_lists() {
        let mut gen = Gen::new(3);
        let mut lengths = [0usize; 4];
        for _ in 0..400 {
            let talk = exchanges(&small_talk(&mut gen));
            lengths[talk.len()] += 1;
            for (said, answer) in talk {
                let (_, answers) =
                    SMALL_TALK.iter().find(|(s, _)| s.contains(&said.as_str())).unwrap();
                // "Thank you" is said in two places; any list that has the words may answer.
                assert!(
                    answers.contains(&answer.as_str())
                        || SMALL_TALK.iter().any(
                            |(s, a)| s.contains(&said.as_str()) && a.contains(&answer.as_str())
                        ),
                    "{said} / {answer}"
                );
            }
        }
        assert!(lengths[1..].iter().all(|&n| n > 80), "{lengths:?}");
    }

    #[test]
    fn a_request_asks_for_what_the_comment_says_and_answers_with_the_code_without_it() {
        let mut gen = Gen::new(1);
        let made = [function("Returns the sum of a and b.")];
        let (mut followed, mut seen) = ([false; 3], std::collections::BTreeSet::new());
        for _ in 0..300 {
            let chat = exchanges(&about(&mut gen, &made).unwrap());
            let (said, answer) = &chat[0];
            assert!(said.contains("returns the sum of a and b"), "{said}");
            assert!(said.ends_with('.') || said.ends_with('?'), "{said}");
            seen.insert(said.clone());
            let code = "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```";
            assert!(answer.ends_with(code), "{answer}");
            assert!(!answer.contains("//"), "{answer}");
            match chat.get(1) {
                Some((q, a)) if q == "What does it do?" => {
                    assert_eq!(a, "It returns the sum of a and b.");
                    followed[0] = true;
                }
                Some((q, a)) if q.contains("example") => {
                    assert_eq!(a, "For example, add(2, 3) returns 5.");
                    followed[1] = true;
                }
                Some((q, _)) => {
                    assert!(THANKS.contains(&q.as_str()), "{q}");
                    followed[2] = true;
                }
                None => {}
            }
        }
        assert_eq!(followed, [true; 3]);
        assert_eq!(seen.len(), ASKS.len(), "every way of asking is used");
    }

    #[test]
    fn a_helper_comes_before_the_function_that_calls_it_and_only_the_last_is_asked_for() {
        let mut gen = Gen::new(1);
        let mut helper = function("Returns a helper's answer.");
        helper.name = "helper".to_string();
        let chat = about(&mut gen, &[helper, function("Counts the words.")]).unwrap();
        let (said, answer) = &exchanges(&chat)[0];
        assert!(said.contains("counts the words") && !said.contains("helper"), "{said}");
        let (first, second) = (answer.find("fn helper").unwrap(), answer.find("fn add").unwrap());
        assert!(first < second, "{answer}");
    }

    #[test]
    fn a_comment_that_is_no_request_and_no_functions_make_no_conversation() {
        let mut gen = Gen::new(1);
        assert_eq!(about(&mut gen, &[function("The sum of a and b.")]), None);
        assert_eq!(about(&mut gen, &[]), None);
    }
}
