// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-runtime.md, section "writer.rs"
// ============================================================================
//! Text being written a few tokens at a time.

use crate::model::LoadedModel;
use crate::request::Finish;
use midman_foundation::{Error, Result};
use midman_inference::{FinishReason, GenerateOptions, Session, Utf8Stream};

/// What one step wrote.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The new text of this step (possibly empty: a token that ends in the middle of a
    /// character waits for the rest).
    pub text: String,
    /// Why the writing ended, if it ended with this step; `None` if there is more to come.
    pub finish: Option<Finish>,
}

/// A text being written, a few tokens at a time, so that the caller keeps control between
/// steps: it can show what has come, do other work, or stop. Made by
/// [`LoadedModel::start`]. The steps together write exactly what [`LoadedModel::generate`]
/// writes for the same request.
#[derive(Debug)]
pub struct Writer<'m> {
    model: &'m LoadedModel,
    session: Session<'m>,
    stream: Utf8Stream,
    prompt: Vec<u32>,
    fed: bool,
    max_new: usize,
    stop: Vec<u32>,
    new_tokens: usize,
    dropped_tokens: usize,
    finish: Option<Finish>,
    /// The space or tab the prompt ended in and the model was not given: the first text that
    /// comes loses it if it starts with it (see `held_back` in model.rs). `None` once that
    /// has been decided.
    held: Option<char>,
}

impl<'m> Writer<'m> {
    pub(crate) fn new(
        model: &'m LoadedModel,
        session: Session<'m>,
        prompt: Vec<u32>,
        dropped_tokens: usize,
        max_new: usize,
        stop: Vec<u32>,
        held: Option<char>,
    ) -> Writer<'m> {
        Writer {
            model,
            session,
            stream: Utf8Stream::new(),
            prompt,
            fed: false,
            max_new,
            stop,
            new_tokens: 0,
            dropped_tokens,
            finish: None,
            held,
        }
    }

    /// Takes the held-back space or tab off the front of the first text there is, if the text
    /// starts with it (once: later text is not touched, and nor is text that starts with
    /// anything else). An empty text decides nothing: a token that ends in the middle of a
    /// character comes out empty, and the text it completes is the first text.
    fn heal(&mut self, text: &mut String) {
        heal_text(&mut self.held, text);
    }

    /// Writes up to `max_tokens` more tokens (fewer if the text ends first) and returns the
    /// text they made. Once the writing has ended a step writes nothing and says why again.
    ///
    /// # Errors
    ///
    /// Returns an error if `max_tokens` is 0, or the model cannot be run (the prompt does not
    /// fit the window). A failed step changes nothing.
    pub fn step(&mut self, max_tokens: usize) -> Result<Step> {
        if max_tokens == 0 {
            return Err(Error::invalid("step: max_tokens must be at least 1"));
        }
        if self.finish.is_some() {
            return Ok(Step { text: String::new(), finish: self.finish });
        }
        let options = GenerateOptions {
            max_new_tokens: max_tokens.min(self.max_new - self.new_tokens),
            stop_tokens: self.stop.clone(),
        };
        let mut text = String::new();
        let mut take = |token: u32| {
            text.push_str(&self.stream.push(self.model.token_bytes(token)));
            true
        };
        let done = if self.fed {
            self.session.resume(&options, &mut take)?
        } else {
            self.session.generate(&self.prompt, &options, &mut take)?
        };
        self.fed = true;
        self.new_tokens += done.tokens.len();
        self.finish = match done.finish {
            FinishReason::MaxTokens if self.new_tokens >= self.max_new => Some(Finish::MaxTokens),
            FinishReason::MaxTokens | FinishReason::Stopped => None,
            FinishReason::StopToken(_) => Some(Finish::EndOfText),
            FinishReason::ContextFull => Some(Finish::ContextFull),
        };
        // A step that ends at its own limit reports the limit even when the window is now
        // full too (the session checks the limit first): the next step could not feed the last
        // token, so the writing has ended.
        if self.finish.is_none() && self.session.cache().remaining() == 0 {
            self.finish = Some(Finish::ContextFull);
        }
        if self.finish.is_some() {
            text.push_str(&self.stream.finish());
        }
        self.heal(&mut text);
        Ok(Step { text, finish: self.finish })
    }

    /// Ends the writing here: the text of the last token that was waiting for the rest of a
    /// character comes out as what it is, and the writing is over (`Finish::Stopped`). Does
    /// nothing if the writing has ended.
    pub fn stop(&mut self) -> Step {
        if self.finish.is_some() {
            return Step { text: String::new(), finish: self.finish };
        }
        self.finish = Some(Finish::Stopped);
        // What the stream has left is a half character written as what it is, never a space, so
        // nothing here has the held-back character to lose.
        Step { text: self.stream.finish(), finish: self.finish }
    }

    /// Why the writing ended, or `None` while it goes on.
    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }

    /// Tokens of the prompt the model was given (after any cut to fit the window).
    pub fn prompt_tokens(&self) -> usize {
        self.prompt.len()
    }

    /// Tokens cut from the prompt to make it fit the window.
    pub fn dropped_tokens(&self) -> usize {
        self.dropped_tokens
    }

    /// New tokens written so far.
    pub fn new_tokens(&self) -> usize {
        self.new_tokens
    }
}

/// The rule of [`Writer::heal`]: the first text that is not empty loses `held` if it starts with
/// it, and then `held` is gone, whatever the text started with.
fn heal_text(held: &mut Option<char>, text: &mut String) {
    if text.is_empty() {
        return;
    }
    if let Some(held) = held.take() {
        if text.starts_with(held) {
            text.drain(..held.len_utf8());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::heal_text;

    fn healed(held: Option<char>, texts: &[&str]) -> Vec<String> {
        let mut held = held;
        texts
            .iter()
            .map(|t| {
                let mut text = (*t).to_string();
                heal_text(&mut held, &mut text);
                text
            })
            .collect()
    }

    #[test]
    fn the_first_text_loses_the_held_space_once_and_nothing_else_is_touched() {
        assert_eq!(healed(Some(' '), &[" a", " b"]), ["a", " b"]);
        // Only one of a run of spaces.
        assert_eq!(healed(Some(' '), &["  a"]), [" a"]);
        // A tab is a tab and a space is a space.
        assert_eq!(healed(Some('\t'), &["\ta", "\tb"]), ["a", "\tb"]);
        assert_eq!(healed(Some('\t'), &[" a"]), [" a"]);
        assert_eq!(healed(Some(' '), &["\ta"]), ["\ta"]);
        // Text that starts with something else ends the question: a later space stays.
        assert_eq!(healed(Some(' '), &["a", " b"]), ["a", " b"]);
        // Nothing held, nothing lost.
        assert_eq!(healed(None, &[" a", " b"]), [" a", " b"]);
        // The text that is only the space becomes empty and the question is closed.
        assert_eq!(healed(Some(' '), &[" ", " a"]), ["", " a"]);
    }

    #[test]
    fn an_empty_text_decides_nothing() {
        // A token that ends in the middle of a character comes out empty; the text it completes is
        // the first text.
        assert_eq!(healed(Some(' '), &["", "", " a", " b"]), ["", "", "a", " b"]);
        assert_eq!(healed(Some(' '), &["", "é"]), ["", "é"]);
    }
}
