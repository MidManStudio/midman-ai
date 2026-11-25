// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "tests/generate.rs"
// ============================================================================
//! Sessions: greedy generation against the training model, stops, limits and continuation.

mod common;

use common::{config, engine_of, model, tokens};
use midman_inference::{FinishReason, GenerateOptions, SamplerConfig, Session};
use midman_model::MidManModel;

/// Greedy generation the slow way: the training model over the whole text for every token.
fn slow_greedy(model: &MidManModel, prompt: &[u32], new: usize) -> Vec<u32> {
    let mut seq: Vec<usize> = prompt.iter().map(|&i| i as usize).collect();
    let vocab = model.config().vocab_size;
    let mut out = Vec::new();
    for _ in 0..new {
        let logits = model.forward(&seq, 1, seq.len()).unwrap().to_vec();
        let row = &logits[(seq.len() - 1) * vocab..];
        let mut best = 0;
        for (i, &v) in row.iter().enumerate() {
            if v > row[best] {
                best = i;
            }
        }
        out.push(best as u32);
        seq.push(best);
    }
    out
}

fn options(max_new_tokens: usize) -> GenerateOptions {
    GenerateOptions { max_new_tokens, stop_tokens: Vec::new() }
}

#[test]
fn greedy_generation_with_the_cache_equals_the_training_model_run_over_and_over() {
    for (n_heads, n_kv_heads, tied) in [(4, 2, true), (2, 1, false)] {
        let cfg = config(n_heads, n_kv_heads, tied);
        let m = model(&cfg, 0.3, 31);
        let engine = engine_of(&m);
        let prompt = tokens(4, cfg.vocab_size, 1);
        let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
        let got = session.generate(&prompt, &options(10), |_| true).unwrap();
        assert_eq!(got.finish, FinishReason::MaxTokens);
        assert_eq!(got.tokens, slow_greedy(&m, &prompt, 10), "{n_heads} heads, {n_kv_heads} kv");
    }
}

#[test]
fn the_callback_sees_every_token_as_it_is_chosen() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 32));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let mut seen = Vec::new();
    let got = session
        .generate(&[1, 2, 3], &options(6), |t| {
            seen.push(t);
            true
        })
        .unwrap();
    assert_eq!(seen, got.tokens);
    assert_eq!(got.tokens.len(), 6);
}

#[test]
fn the_callback_can_stop_it() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 33));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let mut calls = 0;
    let got = session
        .generate(&[1, 2, 3], &options(50), |_| {
            calls += 1;
            calls < 3
        })
        .unwrap();
    assert_eq!((got.finish, got.tokens.len(), calls), (FinishReason::Stopped, 3, 3));
}

#[test]
fn a_stop_token_ends_it_and_is_not_in_the_output() {
    let cfg = config(4, 2, true);
    let m = model(&cfg, 0.3, 34);
    let engine = engine_of(&m);
    let prompt = [5, 6, 7];
    let free = slow_greedy(&m, &prompt, 6);
    // Stopping at the third token it would have produced.
    let stop = free[2];
    let first_use = free.iter().position(|&t| t == stop).unwrap();
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = session
        .generate(&prompt, &GenerateOptions { max_new_tokens: 20, stop_tokens: vec![stop] }, |_| {
            true
        })
        .unwrap();
    assert_eq!(got.finish, FinishReason::StopToken(stop));
    assert_eq!(got.tokens, free[..first_use].to_vec());
    // The stop token is not in the history.
    assert_eq!(session.history().len(), prompt.len() + first_use);
    // A stop token as the very first choice gives no tokens.
    let mut at_once = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = at_once
        .generate(
            &prompt,
            &GenerateOptions { max_new_tokens: 20, stop_tokens: vec![free[0]] },
            |_| true,
        )
        .unwrap();
    assert_eq!((got.finish, got.tokens.len()), (FinishReason::StopToken(free[0]), 0));
}

#[test]
fn zero_new_tokens_feeds_the_prompt_and_stops() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 35));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = session.generate(&[1, 2, 3], &options(0), |_| panic!("no token expected")).unwrap();
    assert_eq!((got.finish, got.tokens.len()), (FinishReason::MaxTokens, 0));
    assert_eq!((session.cache().len(), session.history().len()), (3, 3));
}

#[test]
fn a_full_cache_ends_the_generation_after_the_last_token_that_fits() {
    let cfg = config(4, 2, true); // 16 positions
    let engine = engine_of(&model(&cfg, 0.3, 36));
    let prompt = tokens(13, cfg.vocab_size, 2);
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = session.generate(&prompt, &options(100), |_| true).unwrap();
    // 13 prompt tokens + 3 fed tokens fill the cache; the 4th token is chosen from the last
    // logits but cannot be fed.
    assert_eq!(got.finish, FinishReason::ContextFull);
    assert_eq!(got.tokens.len(), 4);
    assert_eq!(session.cache().len(), 16);
    assert_eq!(session.history().len(), 13 + 4);
    // A prompt of exactly the capacity leaves no room: one token is chosen and that is all.
    let mut full = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = full.generate(&tokens(16, cfg.vocab_size, 3), &options(100), |_| true).unwrap();
    assert_eq!((got.finish, got.tokens.len()), (FinishReason::ContextFull, 1));
}

#[test]
fn continuing_a_session_equals_one_long_prompt() {
    let cfg = config(4, 2, false);
    let m = model(&cfg, 0.3, 37);
    let engine = engine_of(&m);
    let (a, b) = (tokens(3, cfg.vocab_size, 4), tokens(2, cfg.vocab_size, 5));

    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let first = session.generate(&a, &options(3), |_| true).unwrap();
    // The last token of the first call was chosen but not yet fed.
    assert_eq!(session.cache().len(), 3 + 2);
    assert_eq!(session.history().len(), 3 + 3);
    let second = session.generate(&b, &options(4), |_| true).unwrap();

    let mut joined: Vec<u32> = a.clone();
    joined.extend(&first.tokens);
    joined.extend(&b);
    let mut fresh = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let expected = fresh.generate(&joined, &options(4), |_| true).unwrap();
    assert_eq!(second.tokens, expected.tokens);
    assert_eq!(session.cache().len(), fresh.cache().len());
    assert_eq!(first.tokens, slow_greedy(&m, &a, 3));
}

#[test]
fn a_call_that_produces_nothing_does_not_leave_a_token_waiting() {
    // A, then B with no new tokens, then C: the token waiting after A must be fed once, with B.
    let cfg = config(4, 2, false);
    let engine = engine_of(&model(&cfg, 0.3, 44));
    let (a, b, c) =
        (tokens(3, cfg.vocab_size, 7), tokens(2, cfg.vocab_size, 8), tokens(2, cfg.vocab_size, 9));

    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let first = session.generate(&a, &options(2), |_| true).unwrap();
    session.generate(&b, &options(0), |_| true).unwrap();
    let last = session.generate(&c, &options(3), |_| true).unwrap();

    let mut joined = a.clone();
    joined.extend(&first.tokens);
    joined.extend(&b);
    joined.extend(&c);
    let mut fresh = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let expected = fresh.generate(&joined, &options(3), |_| true).unwrap();
    assert_eq!(last.tokens, expected.tokens);
    assert_eq!(session.cache().len(), fresh.cache().len());
}

#[test]
fn reset_forgets_the_conversation() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 38));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let first = session.generate(&[1, 2, 3], &options(5), |_| true).unwrap();
    session.reset();
    assert!(session.cache().is_empty() && session.history().is_empty());
    let again = session.generate(&[1, 2, 3], &options(5), |_| true).unwrap();
    assert_eq!(first, again);
}

#[test]
fn sampling_is_repeatable_by_seed_and_the_seed_matters() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 39));
    let run = |seed: u64| {
        let mut s =
            Session::new(&engine, SamplerConfig { seed, top_k: 8, ..SamplerConfig::default() })
                .unwrap();
        s.generate(&[1, 2, 3], &options(12), |_| true).unwrap().tokens
    };
    assert_eq!(run(5), run(5));
    assert_ne!(run(5), run(6));
}

#[test]
fn what_a_session_chose_is_what_the_engine_says_after_the_text_so_far() {
    // The session feeds the prompt and then single tokens. The bare engine, fed the same text
    // in one piece, must say the same thing about the next token.
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 40));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let got = session.generate(&[1, 2, 3], &options(5), |_| true).unwrap();
    let mut text = vec![1, 2, 3];
    text.extend(&got.tokens[..4]); // the fifth was chosen, not fed
    let mut cache = engine.new_cache();
    let logits = engine.forward(&mut cache, &text).unwrap();
    assert_eq!(cache.len(), session.cache().len());
    let mut best = 0;
    for (i, &v) in logits.iter().enumerate() {
        if v > logits[best] {
            best = i;
        }
    }
    assert_eq!(best as u32, got.tokens[4]);
}

#[test]
fn bad_calls_are_refused_and_change_nothing() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 41));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    session.generate(&[1, 2], &options(2), |_| true).unwrap();
    let (cache_len, history_len) = (session.cache().len(), session.history().len());

    assert!(session.generate(&[], &options(2), |_| true).is_err());
    assert!(session.generate(&[cfg.vocab_size as u32], &options(2), |_| true).is_err());
    let too_long =
        session.generate(&tokens(20, cfg.vocab_size, 6), &options(2), |_| true).unwrap_err();
    assert!(too_long.to_string().contains("do not fit"), "{too_long}");
    assert_eq!((session.cache().len(), session.history().len()), (cache_len, history_len));
    // And the session still works.
    assert_eq!(session.generate(&[3], &options(2), |_| true).unwrap().tokens.len(), 2);
}

#[test]
fn bad_sampler_settings_are_refused_when_the_session_starts() {
    let engine = engine_of(&model(&config(4, 2, true), 0.3, 42));
    let bad = SamplerConfig { top_p: 0.0, ..SamplerConfig::default() };
    assert!(Session::new(&engine, bad).is_err());
}

#[test]
fn banned_tokens_never_appear_in_a_generation() {
    let cfg = config(4, 2, true);
    let m = model(&cfg, 0.3, 43);
    let engine = engine_of(&m);
    let favourite = slow_greedy(&m, &[1, 2, 3], 1)[0];
    let mut session =
        Session::new(&engine, SamplerConfig { banned: vec![favourite], ..SamplerConfig::greedy() })
            .unwrap();
    let got = session.generate(&[1, 2, 3], &options(12), |_| true).unwrap();
    assert!(!got.tokens.contains(&favourite));
}

#[test]
fn resuming_in_steps_writes_what_one_long_generation_writes() {
    let cfg = config(4, 2, false);
    let engine = engine_of(&model(&cfg, 0.3, 61));
    let prompt = tokens(4, cfg.vocab_size, 11);
    // Greedy and sampled: the sampler keeps its place in its random sequence across steps.
    for sampler in [
        SamplerConfig::greedy(),
        SamplerConfig {
            temperature: 1.2,
            top_k: 0,
            top_p: 1.0,
            seed: 5,
            ..SamplerConfig::greedy()
        },
    ] {
        let mut whole = Session::new(&engine, sampler.clone()).unwrap();
        let expected = whole.generate(&prompt, &options(12), |_| true).unwrap();
        assert_eq!(expected.tokens.len(), 12);

        let mut stepped = Session::new(&engine, sampler).unwrap();
        let mut got = stepped.generate(&prompt, &options(3), |_| true).unwrap().tokens;
        for size in [1, 4, 1, 3] {
            let step = stepped.resume(&options(size), |_| true).unwrap();
            assert_eq!(step.finish, FinishReason::MaxTokens);
            assert_eq!(step.tokens.len(), size);
            got.extend(step.tokens);
        }
        assert_eq!(got, expected.tokens);
        assert_eq!(stepped.history(), whole.history());
        assert_eq!(stepped.cache().len(), whole.cache().len());
    }
}

#[test]
fn resume_sees_every_token_and_can_be_stopped_and_resumed_again() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 62));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    session.generate(&[1, 2], &options(2), |_| true).unwrap();
    let mut seen = Vec::new();
    let stopped = session
        .resume(&options(10), |t| {
            seen.push(t);
            seen.len() < 3
        })
        .unwrap();
    assert_eq!(stopped.finish, FinishReason::Stopped);
    assert_eq!(seen, stopped.tokens);
    assert_eq!(seen.len(), 3);
    // A stopped call leaves its last token waiting, so it can go on.
    assert!(session.resume(&options(2), |_| true).is_ok());
}

#[test]
fn resume_with_no_token_waiting_is_an_error_that_changes_nothing() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 63));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    // Nothing produced yet.
    assert!(session
        .resume(&options(3), |_| true)
        .unwrap_err()
        .to_string()
        .contains("no token is waiting"));
    // A call that produced nothing leaves nothing waiting.
    session.generate(&[1, 2, 3], &options(0), |_| true).unwrap();
    assert!(session.resume(&options(3), |_| true).is_err());
    assert_eq!((session.history().len(), session.cache().len()), (3, 3));
    // A call that ended on a stop token leaves nothing waiting either.
    let mut probe = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let first = probe.generate(&[1, 2, 3], &options(1), |_| true).unwrap().tokens[0];
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let ended = session
        .generate(
            &[1, 2, 3],
            &GenerateOptions { max_new_tokens: 5, stop_tokens: vec![first] },
            |_| true,
        )
        .unwrap();
    assert_eq!(ended.finish, FinishReason::StopToken(first));
    assert!(session.resume(&options(3), |_| true).is_err());
}

#[test]
fn resume_on_a_full_cache_is_an_error_that_changes_nothing() {
    let cfg = config(4, 2, true);
    let engine = engine_of(&model(&cfg, 0.3, 64));
    let mut session = Session::new(&engine, SamplerConfig::greedy()).unwrap();
    let prompt = tokens(cfg.max_seq_len - 2, cfg.vocab_size, 12);
    let done = session.generate(&prompt, &options(50), |_| true).unwrap();
    assert_eq!(done.finish, FinishReason::ContextFull);
    let (history, cache) = (session.history().to_vec(), session.cache().len());
    assert!(session.resume(&options(5), |_| true).is_err());
    assert_eq!((session.history().to_vec(), session.cache().len()), (history, cache));
}
