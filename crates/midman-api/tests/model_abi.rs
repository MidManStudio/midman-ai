// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-api.md, section "tests/model_abi.rs"
// ============================================================================
//! The functions for trained models through the C ABI, called the way a caller outside Rust
//! calls them: raw pointers in, results read back through the exported buffers.

// Calling the exported functions needs `unsafe`; it lives in the small helpers below, each
// with its safety argument.
#![allow(unsafe_code)]

mod common;

use common::{model_bytes, tokenizer_text};
use midman_api::ffi::*;
use midman_runtime::{LoadedModel, Request};

/// The settings array: max_new, temperature, top_k, top_p, repetition_penalty,
/// repetition_window, seed, special, keep_special, has_suffix.
const SETTINGS: [f64; 10] = [24.0, 0.8, 40.0, 0.95, 1.0, 64.0, 1.0, 0.0, 0.0, 0.0];

fn text() -> String {
    // SAFETY: the library keeps these bytes valid until its next call.
    let bytes =
        unsafe { std::slice::from_raw_parts(midman_text_ptr(), midman_text_len() as usize) };
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn error() -> String {
    // SAFETY: as in `text`.
    let bytes =
        unsafe { std::slice::from_raw_parts(midman_error_ptr(), midman_error_len() as usize) };
    String::from_utf8(bytes.to_vec()).unwrap()
}

fn load(weights: &[u8], tokenizer: &str, preset: i32) -> u32 {
    // SAFETY: both slices are alive and readable for the lengths given.
    unsafe {
        midman_model_load(
            weights.as_ptr(),
            weights.len() as u32,
            tokenizer.as_ptr(),
            tokenizer.len() as u32,
            preset,
        )
    }
}

fn tiny_model() -> u32 {
    let handle = load(&model_bytes(1), &tokenizer_text(), -1);
    assert!(handle > 0, "{}", error());
    handle
}

fn start(handle: u32, settings: &[f64; 10], prompt: &str, suffix: &str) -> i32 {
    // SAFETY: the array and both strings are alive and readable for the lengths given.
    unsafe {
        midman_write_start(
            handle,
            settings.as_ptr(),
            prompt.as_ptr(),
            prompt.len() as u32,
            suffix.as_ptr(),
            suffix.len() as u32,
        )
    }
}

/// Steps until the text ends; returns the text.
fn write_all(handle: u32, size: u32) -> String {
    let mut out = String::new();
    loop {
        let status = midman_write_step(handle, size);
        assert!(status == STATUS_OK || status == STATUS_FINISHED, "{status}: {}", error());
        out.push_str(&text());
        if status == STATUS_FINISHED {
            return out;
        }
    }
}

fn want(request: &Request) -> String {
    LoadedModel::from_bytes(&model_bytes(1), &tokenizer_text(), None)
        .unwrap()
        .generate(request, |_| true)
        .unwrap()
        .text
}

#[test]
fn describe_lists_the_request_fields_and_the_limits() {
    assert_eq!(midman_describe(), STATUS_OK);
    let json = text();
    assert!(
        json.contains(r#""request_fields":["max_new","temperature","top_k","top_p","repetition_penalty","repetition_window","seed","special","keep_special","has_suffix"]"#),
        "{json}"
    );
    assert!(json.contains(r#""max_weights_bytes":536870912"#), "{json}");
    assert!(json.contains(r#""max_text_bytes":1048576"#), "{json}");
    assert!(json.contains(r#""abi":1"#), "additions do not change the ABI version");
}

#[test]
fn a_model_loads_describes_itself_writes_and_is_destroyed() {
    let handle = tiny_model();
    assert_eq!(midman_model_info(handle), STATUS_OK);
    let info = text();
    assert!(info.contains(r#""preset":"smoke""#), "{info}");
    assert!(info.contains(r#""vocab_size":264"#), "{info}");
    assert!(info.contains(r#""window":128"#), "{info}");
    assert!(info.contains(r#""fim":true"#), "{info}");

    assert_eq!(start(handle, &SETTINGS, "fn main", ""), STATUS_OK, "{}", error());
    assert_eq!(text(), "", "starting writes nothing");
    let wanted =
        want(&Request { prompt: "fn main".to_string(), max_new: 24, ..Request::default() });
    assert_eq!(write_all(handle, 5), wanted);

    assert_eq!(midman_write_report(handle), STATUS_OK);
    let report = text();
    assert!(report.contains(r#""prompt_tokens":7"#), "{report}");
    assert!(report.contains(r#""dropped_tokens":0"#), "{report}");
    assert!(report.contains(r#""new_tokens":"#), "{report}");
    assert!(!report.contains(r#""finish":null"#), "{report}");

    assert_eq!(midman_model_destroy(handle), STATUS_OK);
    assert_eq!(midman_model_info(handle), ERR_ARGUMENT, "destroyed");
}

#[test]
fn the_report_says_null_while_the_text_goes_on() {
    let handle = tiny_model();
    assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
    assert_eq!(midman_write_step(handle, 1), STATUS_OK);
    assert_eq!(midman_write_report(handle), STATUS_OK);
    assert!(text().contains(r#""finish":null"#), "{}", text());
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn a_fill_goes_through_has_suffix() {
    let handle = tiny_model();
    let mut fill = SETTINGS;
    fill[0] = 12.0;
    fill[9] = 1.0;
    assert_eq!(start(handle, &fill, "fn f() {", "}"), STATUS_OK, "{}", error());
    let wanted = want(&Request {
        prompt: "fn f() {".to_string(),
        suffix: Some("}".to_string()),
        max_new: 12,
        ..Request::default()
    });
    assert_eq!(write_all(handle, 100), wanted);
    // Without the flag the suffix is ignored.
    fill[9] = 0.0;
    assert_eq!(start(handle, &fill, "fn f() {", "}"), STATUS_OK);
    let plain =
        want(&Request { prompt: "fn f() {".to_string(), max_new: 12, ..Request::default() });
    assert_eq!(write_all(handle, 100), plain);
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn stop_ends_the_text_and_a_step_after_the_end_writes_nothing() {
    let handle = tiny_model();
    assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
    assert_eq!(midman_write_step(handle, 3), STATUS_OK);
    assert_eq!(midman_write_stop(handle), STATUS_FINISHED);
    assert_eq!(midman_write_report(handle), STATUS_OK);
    assert!(text().contains(r#""finish":"stopped""#), "{}", text());
    assert_eq!(midman_write_step(handle, 3), STATUS_FINISHED);
    assert_eq!(text(), "");
    // A new start works again.
    assert_eq!(start(handle, &SETTINGS, "y", ""), STATUS_OK);
    assert_eq!(midman_write_step(handle, 1), STATUS_OK);
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn invented_handles_are_errors_not_crashes() {
    for handle in [0u32, 7, u32::MAX] {
        assert_eq!(midman_model_info(handle), ERR_ARGUMENT, "handle {handle}");
        assert_eq!(start(handle, &SETTINGS, "x", ""), ERR_ARGUMENT);
        assert_eq!(midman_write_step(handle, 1), ERR_ARGUMENT);
        assert_eq!(midman_write_stop(handle), ERR_ARGUMENT);
        assert_eq!(midman_write_report(handle), ERR_ARGUMENT);
        assert_eq!(midman_model_destroy(handle), ERR_ARGUMENT);
        assert!(error().contains("model handle"), "{}", error());
    }
    // A lab handle is not a model handle: the two tables are separate.
    let handle = tiny_model();
    assert_eq!(midman_lab_stats(handle), ERR_ARGUMENT);
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn a_bad_load_returns_zero_and_says_why() {
    let tok = tokenizer_text();
    assert_eq!(load(b"not a checkpoint", &tok, -1), 0);
    assert!(!error().is_empty());
    assert_eq!(load(&model_bytes(1), "not a tokenizer", -1), 0);
    assert_eq!(load(&[], &tok, -1), 0, "empty weights");
    // A preset index that is not one, and the wrong preset named.
    for index in [-2, 99, i32::MIN] {
        assert_eq!(load(&model_bytes(1), &tok, index), 0, "{index}");
        assert!(error().contains("not a preset index"), "{}", error());
    }
    assert_eq!(load(&model_bytes(1), &tok, 1), 0, "the Tiny shape for Smoke weights");
    assert!(error().contains("preset"), "{}", error());
    // A tokenizer of another size.
    let small = midman_tokenizer::Tokenizer::new(
        midman_tokenizer::PreTokenizerConfig::default(),
        Vec::new(),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(load(&model_bytes(1), &small.to_text(), -1), 0);
    assert!(error().contains("not from the same run"), "{}", error());
    // Bytes that are not UTF-8 are not a tokenizer.
    let bad_text = [0xffu8, 0xfe];
    // SAFETY: both buffers are alive and readable for the lengths given.
    let handle = unsafe {
        midman_model_load(
            model_bytes(1).as_ptr(),
            model_bytes(1).len() as u32,
            bad_text.as_ptr(),
            2,
            -1,
        )
    };
    assert_eq!(handle, 0);
    assert!(error().contains("UTF-8"), "{}", error());
    // Null pointers and sizes over the limits are refused before anything is read.
    // SAFETY: nothing is read: a null pointer with a length, and a length over the limit.
    unsafe {
        assert_eq!(midman_model_load(std::ptr::null(), 10, tok.as_ptr(), tok.len() as u32, -1), 0);
        assert!(error().contains("null pointer"), "{}", error());
        assert_eq!(
            midman_model_load(std::ptr::null(), u32::MAX, tok.as_ptr(), tok.len() as u32, -1),
            0
        );
        assert!(error().contains("the limit is 536870912"), "{}", error());
        let weights = model_bytes(1);
        assert_eq!(
            midman_model_load(weights.as_ptr(), weights.len() as u32, std::ptr::null(), 5, -1),
            0
        );
    }
}

#[test]
fn bad_settings_are_refused_and_say_which() {
    let handle = tiny_model();
    let bad = |index: usize, value: f64| {
        let mut settings = SETTINGS;
        settings[index] = value;
        start(handle, &settings, "x", "")
    };
    assert_eq!(bad(0, 0.0), ERR_ARGUMENT, "max_new 0");
    assert_eq!(bad(0, 1.5), ERR_ARGUMENT);
    assert_eq!(bad(0, -1.0), ERR_ARGUMENT);
    assert_eq!(bad(1, -1.0), ERR_ARGUMENT, "negative temperature");
    assert_eq!(bad(1, f64::NAN), ERR_ARGUMENT);
    assert_eq!(bad(3, f64::INFINITY), ERR_ARGUMENT);
    assert_eq!(bad(6, -1.0), ERR_ARGUMENT, "negative seed");
    assert_eq!(bad(6, 2.5), ERR_ARGUMENT, "fractional seed");
    assert_eq!(bad(6, 9_007_199_254_740_994.0), ERR_ARGUMENT, "seed over 2^53");
    assert!(error().contains("seed"), "{}", error());
    assert_eq!(bad(6, 9_007_199_254_740_992.0), STATUS_OK, "2^53 is allowed");
    // Not UTF-8, and null pointers.
    let not_utf8 = [0xffu8];
    // SAFETY: the buffers are alive and readable for the lengths given.
    let status = unsafe {
        midman_write_start(handle, SETTINGS.as_ptr(), not_utf8.as_ptr(), 1, std::ptr::null(), 0)
    };
    assert_eq!(status, ERR_ARGUMENT);
    assert!(error().contains("the prompt is not UTF-8"), "{}", error());
    // SAFETY: a null settings pointer is rejected before anything is read.
    let status = unsafe {
        midman_write_start(handle, std::ptr::null(), "x".as_ptr(), 1, std::ptr::null(), 0)
    };
    assert_eq!(status, ERR_ARGUMENT);
    // A suffix that is wanted but is null with a length.
    let mut with_suffix = SETTINGS;
    with_suffix[9] = 1.0;
    // SAFETY: the null suffix pointer is rejected before anything is read.
    let status = unsafe {
        midman_write_start(handle, with_suffix.as_ptr(), "x".as_ptr(), 1, std::ptr::null(), 4)
    };
    assert_eq!(status, ERR_ARGUMENT);
    assert!(error().contains("the suffix is a null pointer"), "{}", error());
    // The model is still fine afterwards.
    assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn stepping_needs_a_started_text_and_a_positive_count() {
    let handle = tiny_model();
    assert_eq!(midman_write_step(handle, 1), ERR_ARGUMENT);
    assert!(error().contains("start a text first"), "{}", error());
    assert_eq!(midman_write_stop(handle), ERR_ARGUMENT);
    assert_eq!(midman_write_report(handle), ERR_ARGUMENT);
    assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
    assert_eq!(midman_write_step(handle, 0), ERR_ARGUMENT);
    assert!(error().contains("at least 1"), "{}", error());
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}

#[test]
fn slots_are_reused_and_models_do_not_share_state() {
    let first = tiny_model();
    let second = tiny_model();
    assert_ne!(first, second);
    assert_eq!(start(first, &SETTINGS, "aaa", ""), STATUS_OK);
    assert_eq!(start(second, &SETTINGS, "bbb", ""), STATUS_OK);
    assert_eq!(midman_write_step(first, 2), STATUS_OK);
    assert_eq!(midman_model_destroy(first), STATUS_OK);
    // The other model survives, mid-text.
    assert_eq!(midman_write_step(second, 2), STATUS_OK);
    // The freed slot is used again.
    let third = tiny_model();
    assert_eq!(third, first);
    assert_eq!(midman_write_report(third), ERR_ARGUMENT, "a new model has no text");
    assert_eq!(midman_model_destroy(second), STATUS_OK);
    assert_eq!(midman_model_destroy(third), STATUS_OK);
    // Load and destroy again and again.
    for _ in 0..6 {
        let handle = tiny_model();
        assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
        assert_eq!(midman_write_step(handle, 1), STATUS_OK);
        assert_eq!(midman_model_destroy(handle), STATUS_OK);
    }
}

#[test]
fn each_call_replaces_the_previous_text_result() {
    let handle = tiny_model();
    assert_eq!(midman_model_info(handle), STATUS_OK);
    assert!(text().contains("smoke"));
    assert_eq!(start(handle, &SETTINGS, "x", ""), STATUS_OK);
    assert_eq!(text(), "");
    assert_eq!(midman_write_step(handle, 1), STATUS_OK);
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
    assert_eq!(text(), "");
}

#[test]
fn the_special_flag_makes_special_token_text_the_token() {
    let handle = tiny_model();
    let report_after = |settings: &[f64; 10]| {
        assert_eq!(start(handle, settings, "<|command|>ls", ""), STATUS_OK, "{}", error());
        assert_eq!(midman_write_step(handle, 1), STATUS_OK);
        assert_eq!(midman_write_report(handle), STATUS_OK);
        text()
    };
    // As text, "<|command|>ls" is 13 bytes; read as the token, it is the token and two bytes.
    let plain = report_after(&SETTINGS);
    assert!(plain.contains(r#""prompt_tokens":13"#), "{plain}");
    let mut special = SETTINGS;
    special[7] = 1.0;
    let read = report_after(&special);
    assert!(read.contains(r#""prompt_tokens":3"#), "{read}");
    assert_eq!(midman_model_destroy(handle), STATUS_OK);
}
