// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-runtime.md, section "tests/runtime.rs"
// ============================================================================
//! The runtime with a small random model (the Smoke shape) and a bytes-only vocabulary.

use midman_checkpoint::parameters_to_file;
use midman_foundation::Rng;
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_runtime::{Finish, LoadedModel, Request};
use midman_tokenizer::{
    default_special_tokens, PreTokenizerConfig, SpecialMode, Tokenizer, FIM_MIDDLE, FIM_PREFIX,
    FIM_SUFFIX,
};
use std::collections::BTreeMap;

fn tokenizer() -> Tokenizer {
    Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens()).unwrap()
}

fn weights_bytes(tokenizer: &Tokenizer, seed: u64) -> Vec<u8> {
    let config = Preset::Smoke.config(tokenizer.vocab_size());
    let model = MidManModel::new(&config, &mut Rng::seed_from_u64(seed)).unwrap();
    parameters_to_file(&model.parameters(), &BTreeMap::new()).unwrap().to_bytes().unwrap()
}

fn loaded() -> (LoadedModel, Tokenizer) {
    let tokenizer = tokenizer();
    let bytes = weights_bytes(&tokenizer, 1);
    (LoadedModel::from_bytes(&bytes, &tokenizer.to_text(), None).unwrap(), tokenizer)
}

fn request(prompt: &str, max_new: usize) -> Request {
    Request { prompt: prompt.to_string(), max_new, ..Request::default() }
}

#[test]
fn info_says_what_the_model_is() {
    let (model, tokenizer) = loaded();
    let info = model.info();
    assert_eq!(info.preset, Preset::Smoke);
    assert_eq!(info.vocab_size, tokenizer.vocab_size());
    assert_eq!(info.window, Preset::Smoke.config(tokenizer.vocab_size()).max_seq_len);
    assert_eq!(info.parameters, 117_056 - 256 * 64 + tokenizer.vocab_size() * 64);
    assert!(info.fim);
}

#[test]
fn a_tokenizer_without_fill_tokens_says_so_and_refuses_a_fill() {
    let tokenizer = Tokenizer::new(
        PreTokenizerConfig::default(),
        Vec::new(),
        vec!["<|endoftext|>".to_string()],
    )
    .unwrap();
    let bytes = weights_bytes(&tokenizer, 1);
    let model = LoadedModel::from_bytes(&bytes, &tokenizer.to_text(), None).unwrap();
    assert!(!model.info().fim);
    let fill = Request { suffix: Some("}".to_string()), ..request("fn f() {", 4) };
    let message = model.generate(&fill, |_| true).unwrap_err().to_string();
    assert!(message.contains("fim_prefix"), "{message}");
}

#[test]
fn the_same_request_writes_the_same_text_and_the_pieces_add_up() {
    let (model, _) = loaded();
    let req = request("fn main() {", 24);
    let mut pieces = String::new();
    let first = model
        .generate(&req, |p| {
            pieces.push_str(p);
            true
        })
        .unwrap();
    let second = model.generate(&req, |_| true).unwrap();
    assert_eq!(first, second);
    assert_eq!(pieces, first.text);
    assert!(first.new_tokens <= 24);
    assert_eq!(first.prompt_tokens, "fn main() {".len());
    assert_eq!(first.dropped_tokens, 0);
    let other = model.generate(&Request { seed: 2, ..req }, |_| true).unwrap();
    assert_ne!(other.text, first.text);
}

#[test]
fn the_callback_can_stop_the_writing() {
    let (model, _) = loaded();
    let mut calls = 0;
    let out = model
        .generate(&Request { temperature: 1.5, ..request("x", 50) }, |_| {
            calls += 1;
            calls < 3
        })
        .unwrap();
    assert_eq!(calls, 3);
    assert_eq!(out.finish, Finish::Stopped);
}

#[test]
fn a_zero_limit_and_bad_sampler_settings_are_errors() {
    let (model, _) = loaded();
    assert!(model.generate(&request("x", 0), |_| true).is_err());
    let bad = Request { temperature: -1.0, ..request("x", 4) };
    assert!(model.generate(&bad, |_| true).is_err());
}

#[test]
fn an_empty_prompt_starts_from_end_of_text() {
    let (model, tokenizer) = loaded();
    let (ids, dropped) = model.prompt_tokens(&request("", 4)).unwrap();
    assert_eq!(ids, vec![tokenizer.special_id("<|endoftext|>").unwrap()]);
    assert_eq!(dropped, 0);
    assert!(model.generate(&request("", 4), |_| true).is_ok());
}

#[test]
fn special_token_text_is_text_unless_asked_for() {
    let (model, tokenizer) = loaded();
    let text = "<|command|>ls";
    let (plain, _) = model.prompt_tokens(&request(text, 4)).unwrap();
    assert_eq!(plain, tokenizer.encode(text, SpecialMode::AsText));
    let special = Request { special: true, ..request(text, 4) };
    let (ids, _) = model.prompt_tokens(&special).unwrap();
    assert_eq!(ids, tokenizer.encode(text, SpecialMode::Recognize));
    assert_eq!(ids[0], tokenizer.special_id("<|command|>").unwrap());
    assert_ne!(plain, ids);
}

#[test]
fn a_long_prompt_loses_its_oldest_tokens_and_keeps_room_for_the_new_text() {
    let (model, _) = loaded();
    let window = model.info().window;
    let text: String = (0..300u32).map(|i| char::from(b'a' + (i % 26) as u8)).collect();
    let max_new = 8;
    let (ids, dropped) = model.prompt_tokens(&request(&text, max_new)).unwrap();
    assert_eq!(ids.len(), window - max_new);
    assert_eq!(dropped, 300 - (window - max_new));
    // What is kept is the end of the text.
    let tail: Vec<u32> = text.bytes().skip(dropped).map(u32::from).collect();
    assert_eq!(ids, tail);
    // The room is never more than half the window, whatever max_new says.
    let (ids, _) = model.prompt_tokens(&request(&text, 1000)).unwrap();
    assert_eq!(ids.len(), window - window / 2);
    let out = model.generate(&request(&text, max_new), |_| true).unwrap();
    assert_eq!(out.prompt_tokens + out.dropped_tokens, 300);
}

#[test]
fn a_fill_is_prefix_suffix_middle_with_the_parts_as_plain_text() {
    let (model, tokenizer) = loaded();
    let id = |name: &str| tokenizer.special_id(name).unwrap();
    let fill = Request { suffix: Some("}".to_string()), ..request("fn f() {", 4) };
    let (ids, dropped) = model.prompt_tokens(&fill).unwrap();
    let mut want = vec![id(FIM_PREFIX)];
    want.extend("fn f() {".bytes().map(u32::from));
    want.push(id(FIM_SUFFIX));
    want.push(u32::from(b'}'));
    want.push(id(FIM_MIDDLE));
    assert_eq!(ids, want);
    assert_eq!(dropped, 0);
    // Special-token text in a part never becomes the token.
    let sneaky = Request {
        special: true,
        suffix: Some("<|endoftext|>".to_string()),
        ..request("<|command|>", 4)
    };
    let (ids, _) = model.prompt_tokens(&sneaky).unwrap();
    assert_eq!(ids.iter().filter(|t| **t == id("<|command|>")).count(), 0);
    assert_eq!(ids.iter().filter(|t| **t == id("<|endoftext|>")).count(), 0);
    assert!(model.generate(&fill, |_| true).is_ok());
}

#[test]
fn a_long_fill_cuts_the_prefix_from_the_front_and_the_suffix_from_the_end() {
    let (model, tokenizer) = loaded();
    let window = model.info().window;
    let max_new = 8;
    let prefix: String = (0..200).map(|i| char::from(b'a' + (i % 20) as u8)).collect();
    let suffix: String = (0..200).map(|i| char::from(b'A' + (i % 20) as u8)).collect();
    let fill = Request { suffix: Some(suffix.clone()), ..request(&prefix, max_new) };
    let (ids, dropped) = model.prompt_tokens(&fill).unwrap();
    let available = window - max_new - 3;
    assert_eq!(ids.len(), available + 3);
    assert_eq!(dropped, 400 - available);
    let pre = tokenizer.special_id(FIM_PREFIX).unwrap();
    let suf = tokenizer.special_id(FIM_SUFFIX).unwrap();
    let at = ids.iter().position(|t| *t == suf).unwrap();
    assert_eq!(ids[0], pre);
    // A quarter of the room goes to the suffix, and it keeps its start.
    let suffix_ids = &ids[at + 1..ids.len() - 1];
    assert_eq!(suffix_ids.len(), available / 4);
    let want_suffix: Vec<u32> = suffix.bytes().take(suffix_ids.len()).map(u32::from).collect();
    assert_eq!(suffix_ids, want_suffix.as_slice());
    // The prefix keeps its end.
    let prefix_ids = &ids[1..at];
    let want_prefix: Vec<u32> =
        prefix.bytes().skip(200 - prefix_ids.len()).map(u32::from).collect();
    assert_eq!(prefix_ids, want_prefix.as_slice());
    // A short prefix leaves its room to the suffix.
    let short = Request { suffix: Some(suffix), ..request("ab", max_new) };
    let (ids, _) = model.prompt_tokens(&short).unwrap();
    assert_eq!(ids.len(), available + 3);
}

#[test]
fn special_tokens_are_never_written_unless_kept() {
    let (model, _) = loaded();
    let base = Request { temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 120) };
    let mut kept_somewhere = false;
    for seed in 1..=12 {
        let plain = model.generate(&Request { seed, ..base.clone() }, |_| true).unwrap();
        assert!(!plain.text.contains("<|"), "seed {seed}: {}", plain.text);
        let kept = model
            .generate(&Request { seed, keep_special: true, ..base.clone() }, |_| true)
            .unwrap();
        kept_somewhere |= kept.text.contains("<|");
    }
    assert!(kept_somewhere, "no special token was written in 12 runs with keep_special");
}

#[test]
fn bad_inputs_are_errors_with_a_reason() {
    let tokenizer = tokenizer();
    let bytes = weights_bytes(&tokenizer, 1);
    let text = tokenizer.to_text();
    assert!(LoadedModel::from_bytes(b"not a checkpoint", &text, None).is_err());
    assert!(LoadedModel::from_bytes(&bytes, "not a tokenizer", None).is_err());
    // A tokenizer of another size is not the model's.
    let other = Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), Vec::new()).unwrap();
    let message = LoadedModel::from_bytes(&bytes, &other.to_text(), None).unwrap_err().to_string();
    assert!(message.contains("not from the same run"), "{message}");
    // The wrong preset is named, with a hint at the right one.
    let message =
        LoadedModel::from_bytes(&bytes, &text, Some(Preset::Tiny)).unwrap_err().to_string();
    assert!(message.contains("Smoke"), "{message}");
}

#[test]
fn the_callback_never_gets_an_empty_piece() {
    let (model, _) = loaded();
    for seed in 1..=6 {
        let req = Request { seed, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 100) };
        let mut pieces = 0;
        model
            .generate(&req, |piece| {
                assert!(!piece.is_empty(), "seed {seed}: an empty piece");
                pieces += 1;
                true
            })
            .unwrap();
        assert!(pieces > 0);
    }
}

#[test]
fn the_model_can_end_the_text_fill_the_window_or_reach_the_limit() {
    let (model, _) = loaded();
    let window = model.info().window;
    let (mut ended, mut maxed, mut full) = (false, false, false);
    for seed in 1..=60 {
        let hot = Request { seed, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 100) };
        let out = model.generate(&hot, |_| true).unwrap();
        match out.finish {
            Finish::EndOfText => {
                ended = true;
                assert!(out.new_tokens < 100);
            }
            Finish::MaxTokens => {
                maxed = true;
                assert_eq!(out.new_tokens, 100);
            }
            other => panic!("seed {seed}: {other:?}"),
        }
    }
    // A prompt that fills the window leaves room for fewer tokens than were asked for.
    let long = "y".repeat(300);
    for seed in 1..=20 {
        let hot = Request { seed, temperature: 1.5, top_k: 0, top_p: 1.0, ..request(&long, 100) };
        let out = model.generate(&hot, |_| true).unwrap();
        if out.finish == Finish::ContextFull {
            full = true;
            assert_eq!(out.prompt_tokens, window - window / 2);
            assert_eq!(out.prompt_tokens + out.new_tokens, window + 1);
        }
    }
    assert!(ended, "the model never ended the text in 60 runs");
    assert!(maxed, "no run reached the limit");
    assert!(full, "no run filled the window");
}

#[test]
fn fill_support_needs_all_three_tokens() {
    let special = vec!["<|endoftext|>".to_string(), FIM_PREFIX.to_string()];
    let tokenizer = Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), special).unwrap();
    let bytes = weights_bytes(&tokenizer, 1);
    let model = LoadedModel::from_bytes(&bytes, &tokenizer.to_text(), None).unwrap();
    assert!(!model.info().fim);
    let fill = Request { suffix: Some("}".to_string()), ..request("fn f() {", 4) };
    assert!(model.generate(&fill, |_| true).is_err());
}

#[test]
fn finish_reasons_have_stable_names_and_sentences() {
    for (finish, name, sentence) in [
        (Finish::MaxTokens, "max_tokens", "the limit of new tokens"),
        (Finish::EndOfText, "end_of_text", "the model ended the text"),
        (Finish::ContextFull, "context_full", "the model's window is full"),
        (Finish::Stopped, "stopped", "stopped"),
    ] {
        assert_eq!(finish.as_str(), name);
        assert_eq!(finish.describe(), sentence);
    }
}

/// Writes `request` a few tokens at a time.
fn stepped<'m>(
    model: &'m LoadedModel,
    request: &Request,
    size: usize,
) -> (String, midman_runtime::Writer<'m>) {
    let mut writer = model.start(request).unwrap();
    let mut text = String::new();
    while writer.finish().is_none() {
        text.push_str(&writer.step(size).unwrap().text);
    }
    (text, writer)
}

#[test]
fn steps_write_exactly_what_generate_writes() {
    let (model, _) = loaded();
    let cases = [
        request("fn main() {", 40),
        Request { seed: 9, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 100) },
        Request { suffix: Some("}".to_string()), ..request("fn f() {", 30) },
        request(&"z".repeat(300), 100),
    ];
    for req in cases {
        let whole = model.generate(&req, |_| true).unwrap();
        for size in [1, 2, 7, 1000] {
            let (text, writer) = stepped(&model, &req, size);
            assert_eq!(text, whole.text, "size {size}");
            assert_eq!(writer.finish(), Some(whole.finish), "size {size}");
            assert_eq!(writer.new_tokens(), whole.new_tokens);
            assert_eq!(writer.prompt_tokens(), whole.prompt_tokens);
            assert_eq!(writer.dropped_tokens(), whole.dropped_tokens);
        }
    }
}

#[test]
fn a_step_writes_at_most_the_tokens_asked_for_and_the_limit() {
    let (model, _) = loaded();
    let req = Request { seed: 4, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 10) };
    let mut writer = model.start(&req).unwrap();
    let first = writer.step(3).unwrap();
    assert!(writer.new_tokens() <= 3 && first.finish.is_none() || writer.finish().is_some());
    while writer.finish().is_none() {
        let before = writer.new_tokens();
        writer.step(4).unwrap();
        assert!(writer.new_tokens() - before <= 4);
    }
    assert!(writer.new_tokens() <= 10);
}

#[test]
fn a_step_of_zero_is_an_error_and_a_step_after_the_end_writes_nothing() {
    let (model, _) = loaded();
    let mut writer = model.start(&request("x", 3)).unwrap();
    assert!(writer.step(0).unwrap_err().to_string().contains("at least 1"));
    assert_eq!(writer.new_tokens(), 0);
    while writer.finish().is_none() {
        writer.step(100).unwrap();
    }
    let done = writer.finish();
    let after = writer.step(5).unwrap();
    assert_eq!((after.text.as_str(), after.finish), ("", done));
    assert_eq!(writer.step(5).unwrap(), after);
}

#[test]
fn stop_ends_the_writing_where_it_is() {
    let (model, _) = loaded();
    let req = Request { seed: 2, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", 100) };
    let mut writer = model.start(&req).unwrap();
    writer.step(5).unwrap();
    let written = writer.new_tokens();
    let stopped = writer.stop();
    assert_eq!(stopped.finish, Some(Finish::Stopped));
    assert_eq!(writer.finish(), Some(Finish::Stopped));
    assert_eq!(writer.new_tokens(), written);
    // Stopping twice, or stepping after, writes nothing more.
    assert_eq!(writer.stop().text, "");
    let after = writer.step(5).unwrap();
    assert_eq!((after.text.as_str(), after.finish), ("", Some(Finish::Stopped)));
    // Stopping before the first step is fine and writes nothing.
    let mut fresh = model.start(&request("x", 5)).unwrap();
    let nothing = fresh.stop();
    assert_eq!((nothing.text.as_str(), fresh.new_tokens()), ("", 0));
    // Stopping a writing that had already ended changes nothing.
    let mut ended = model.start(&request("x", 2)).unwrap();
    while ended.finish().is_none() {
        ended.step(10).unwrap();
    }
    let was = ended.finish();
    assert_eq!(ended.stop().finish, was);
}

#[test]
fn a_text_that_ends_in_half_a_character_is_flushed_as_stop_flushes_it() {
    // Tokens are bytes here, so a text can end after the first bytes of a character. The end
    // of the text writes the half character as the replacement character, exactly as an
    // explicit stop does: the same tokens, ended two ways, must give the same text.
    let (model, _) = loaded();
    let mut halves = 0;
    for seed in 1..=30 {
        for n in [5usize, 9, 14] {
            let hot = Request { seed, temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", n) };
            let (ended, _) = stepped(&model, &hot, n);
            let longer = Request { max_new: n + 5, ..hot.clone() };
            let mut writer = model.start(&longer).unwrap();
            let mut stopped = writer.step(n).unwrap().text;
            if writer.finish().is_none() {
                stopped.push_str(&writer.stop().text);
            }
            assert_eq!(ended, stopped, "seed {seed}, {n} tokens");
            halves += usize::from(ended.ends_with('\u{FFFD}'));
        }
    }
    assert!(halves > 0, "no text ended in half a character in 90 tries");
}

#[test]
fn no_end_keeps_the_model_from_ending_the_text() {
    let (model, _) = loaded();
    let n = model.info().window / 2;
    // A random model at a high temperature ends the text now and then: take a seed that does.
    let base = Request { temperature: 1.5, top_k: 0, top_p: 1.0, ..request("x", n) };
    let seed = (1..400u64)
        .find(|&seed| {
            model.generate(&Request { seed, ..base.clone() }, |_| true).unwrap().finish
                == Finish::EndOfText
        })
        .expect("some seed ends the text within the window");
    // The same request with the end token banned goes on to the limit, and never writes it.
    let held = Request { seed, no_end: true, ..base.clone() };
    let output = model.generate(&held, |_| true).unwrap();
    assert_eq!((output.finish, output.new_tokens), (Finish::MaxTokens, n));
    // Over many seeds it never ends the text.
    for seed in 1..60u64 {
        let output = model.generate(&Request { seed, ..held.clone() }, |_| true).unwrap();
        assert_ne!(output.finish, Finish::EndOfText, "seed {seed}");
    }
    // With the flag off, as by default, the request is the request it was.
    assert!(!Request::default().no_end);
    let plain = model.generate(&Request { seed, ..base.clone() }, |_| true).unwrap();
    assert_eq!(plain.finish, Finish::EndOfText);
    // The callback can still stop it.
    let mut pieces = 0;
    let stopped = model
        .generate(&held, |_| {
            pieces += 1;
            pieces < 3
        })
        .unwrap();
    assert_eq!(stopped.finish, Finish::Stopped);
}

/// The text of a request written one token at a time, as the chat page does.
fn written(model: &LoadedModel, request: &Request) -> String {
    let mut writer = model.start(request).unwrap();
    let mut text = String::new();
    while writer.finish().is_none() {
        text.push_str(&writer.step(1).unwrap().text);
    }
    text
}

#[test]
fn a_prompt_that_ends_in_one_space_or_tab_gives_the_model_the_text_without_it() {
    let (model, tokenizer) = loaded();
    let ids = |text: &str| model.prompt_tokens(&request(text, 4)).unwrap().0;
    let plain = |text: &str| tokenizer.encode(text, SpecialMode::AsText);
    // One space or one tab is held back, and only one of a run.
    assert_eq!(ids("ab "), plain("ab"));
    assert_eq!(ids("ab\t"), plain("ab"));
    assert_eq!(ids("ab   "), plain("ab  "));
    assert_eq!(ids("fn f() {\n    "), plain("fn f() {\n   "));
    assert_eq!(ids("  "), plain(" "));
    // Nothing else: a newline, a space inside, a character that only looks like one, a text that
    // would be left empty (a prompt of one space or one tab is given as it is).
    for text in ["ab\n", "a b", "ab\u{a0}", "ab\r", " ", "\t", "ab é"] {
        let want = if text == "ab é" { plain("ab é") } else { plain(text) };
        assert_eq!(ids(text), want, "{text:?}");
    }
    assert_eq!(ids("ab é"), plain("ab é"));
    // A prompt cut to fit the window is cut after the space is held back (the count dropped
    // is of the tokens that were made).
    let window = model.info().window;
    let long = format!("{} ", "a".repeat(window));
    let (kept, dropped) = model.prompt_tokens(&request(&long, 4)).unwrap();
    let room = 4.min(window / 2).max(1);
    assert_eq!(kept.len(), window - room);
    assert_eq!(dropped, window - (window - room));
    // A prompt that recognizes special tokens holds back its last space too.
    let special = Request { special: true, ..request("<|command|> ", 4) };
    let (ids, _) = model.prompt_tokens(&special).unwrap();
    assert_eq!(ids, tokenizer.encode("<|command|>", SpecialMode::Recognize));
    // A fill is not touched: the prefix keeps its space.
    let fill = Request { suffix: Some("}".to_string()), ..request("fn f() { ", 4) };
    let (ids, _) = model.prompt_tokens(&fill).unwrap();
    let prefix = tokenizer.encode("fn f() { ", SpecialMode::AsText);
    assert_eq!(ids.len(), prefix.len() + 1 + 1 + 1 + 1);
    assert_eq!(&ids[1..1 + prefix.len()], &prefix[..]);
}

#[test]
fn the_text_after_a_prompt_that_ends_in_a_space_is_the_text_after_the_prompt_without_it_less_that_space(
) {
    let (model, _) = loaded();
    let mut started_with = [0usize; 2];
    for (which, (held, plain, with)) in
        [(' ', "ab", "ab "), ('\t', "ab", "ab\t")].into_iter().enumerate()
    {
        // Seeds until three of them start with the space (or tab), so that the strip is seen
        // happening and not only the texts that start with something else.
        for seed in 0..20_000u64 {
            if started_with[which] >= 3 {
                break;
            }
            let base =
                Request { temperature: 4.0, top_k: 0, top_p: 1.0, seed, ..request(plain, 3) };
            let held_request = Request { prompt: with.to_string(), ..base.clone() };
            let without = written(&model, &base);
            let healed = written(&model, &held_request);
            // The model is given the same tokens and so writes the same; the prompt has the space
            // already, so the text that starts with it loses it once.
            let want = without.strip_prefix(held).unwrap_or(&without);
            assert_eq!(healed, want, "seed {seed} for {with:?}");
            if without.starts_with(held) {
                started_with[which] += 1;
            }
            // generate and the writer give the same.
            let mut pieces = String::new();
            let output = model
                .generate(&held_request, |p| {
                    pieces.push_str(p);
                    true
                })
                .unwrap();
            assert_eq!(
                (pieces.as_str(), output.text.as_str()),
                (healed.as_str(), healed.as_str()),
                "seed {seed}"
            );
            assert_eq!(output.prompt_tokens, plain.len());
        }
    }
    // The comparison would be blind if the model never started with the space (or tab).
    assert!(started_with[0] >= 3 && started_with[1] >= 3, "{started_with:?}");
}

#[test]
fn stopping_before_any_text_does_not_lose_the_space_of_a_later_text() {
    let (model, _) = loaded();
    let req = Request { prompt: "ab ".to_string(), ..request("ab ", 4) };
    let mut writer = model.start(&req).unwrap();
    let step = writer.stop();
    assert_eq!(step.text, "");
    assert_eq!(writer.finish(), Some(Finish::Stopped));
}

#[test]
fn a_fill_keeps_a_space_the_model_starts_with() {
    let (model, _) = loaded();
    // A fill is not healed: its prefix keeps its space, the model gets it, and a new text that
    // starts with a space keeps that too. Seeds until one does.
    let found = (0..20_000u64).any(|seed| {
        let fill = Request {
            suffix: Some("}".to_string()),
            temperature: 4.0,
            top_k: 0,
            top_p: 1.0,
            seed,
            ..request("fn f() { ", 2)
        };
        written(&model, &fill).starts_with(' ')
    });
    assert!(found, "no seed started a fill with a space");
}
