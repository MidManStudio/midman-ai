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
