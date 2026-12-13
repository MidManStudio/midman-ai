// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-runtime.md, section "request.rs"
// ============================================================================
//! What is asked of the model and what comes back.

use midman_foundation::{Error, Result};

/// What to write. Every field has a default (see [`Request::default`]); only the prompt is
/// usually given.
#[derive(Debug, Clone, PartialEq)]
pub struct Request {
    /// The text to continue. Empty (with no suffix) starts from `<|endoftext|>`. A prompt that
    /// ends in one space or tab is given to the model without it, and the new text loses it if it
    /// starts with it, so the text still continues the prompt as it was given.
    pub prompt: String,
    /// Text that comes after the gap: with a suffix the model fills in the middle
    /// (fill-in-the-middle) between `prompt` and `suffix`.
    pub suffix: Option<String>,
    /// The most new tokens to write (at least 1).
    pub max_new: usize,
    /// Sampling temperature (0 is greedy).
    pub temperature: f32,
    /// Keep only the `top_k` likeliest tokens (0 keeps all).
    pub top_k: usize,
    /// Keep the smallest set of tokens whose probability adds up to `top_p`.
    pub top_p: f32,
    /// Penalty for tokens seen lately (1 is none).
    pub repetition_penalty: f32,
    /// How many of the latest tokens the penalty looks at.
    pub repetition_window: usize,
    /// The sampler's seed: the same request on the same model writes the same text.
    pub seed: u64,
    /// Read special-token text in `prompt` (like `<|command|>`) as the token, not as text.
    pub special: bool,
    /// Let the model write special tokens other than `<|endoftext|>`.
    pub keep_special: bool,
    /// Never let the model end the text: `<|endoftext|>` is not written, so it goes on until
    /// `max_new` tokens, a full window, or `on_text` returning `false`. For measurements that
    /// need the model to keep writing; ordinary use lets it end.
    pub no_end: bool,
}

impl Default for Request {
    fn default() -> Request {
        Request {
            prompt: String::new(),
            suffix: None,
            max_new: 200,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            repetition_penalty: 1.0,
            repetition_window: 64,
            seed: 1,
            special: false,
            keep_special: false,
            no_end: false,
        }
    }
}

impl Request {
    /// Checks the parts the runtime owns (the sampler checks its own settings when it is built).
    ///
    /// # Errors
    ///
    /// Returns an error if `max_new` is 0.
    pub fn validate(&self) -> Result<()> {
        if self.max_new == 0 {
            return Err(Error::invalid("max_new must be at least 1"));
        }
        Ok(())
    }
}

/// Why the model stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    /// It wrote `max_new` tokens.
    MaxTokens,
    /// The model ended the text (`<|endoftext|>`).
    EndOfText,
    /// The model's window is full.
    ContextFull,
    /// The caller's callback asked to stop.
    Stopped,
}

impl Finish {
    /// A short stable name, for programs: `max_tokens`, `end_of_text`, `context_full` or
    /// `stopped`.
    pub fn as_str(self) -> &'static str {
        match self {
            Finish::MaxTokens => "max_tokens",
            Finish::EndOfText => "end_of_text",
            Finish::ContextFull => "context_full",
            Finish::Stopped => "stopped",
        }
    }

    /// A sentence for people.
    pub fn describe(self) -> &'static str {
        match self {
            Finish::MaxTokens => "the limit of new tokens",
            Finish::EndOfText => "the model ended the text",
            Finish::ContextFull => "the model's window is full",
            Finish::Stopped => "stopped",
        }
    }
}

/// What the model wrote.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    /// The new text (not the prompt).
    pub text: String,
    /// Tokens of the prompt the model was given (after any cut to fit the window).
    pub prompt_tokens: usize,
    /// Tokens cut from the prompt to make it fit the window (0 if none).
    pub dropped_tokens: usize,
    /// New tokens written.
    pub new_tokens: usize,
    /// Why it stopped.
    pub finish: Finish,
}
