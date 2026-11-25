// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "generate.rs"
// ============================================================================
//! A generation session: a cache, the tokens so far and a sampler.

use crate::cache::KvCache;
use crate::engine::Engine;
use crate::sampler::{Sampler, SamplerConfig};
use midman_foundation::{Error, Result};

/// Why a generation ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// `max_new_tokens` tokens were produced.
    MaxTokens,
    /// The model chose a stop token (the id is here; it is not in the output).
    StopToken(u32),
    /// The cache is full, so the model cannot be fed another token.
    ContextFull,
    /// The callback asked to stop.
    Stopped,
}

/// What a call to [`Session::generate`] may produce.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOptions {
    /// The most tokens to produce.
    pub max_new_tokens: usize,
    /// Token ids that end the generation when the model chooses one.
    pub stop_tokens: Vec<u32>,
}

impl Default for GenerateOptions {
    /// 64 tokens and no stop token.
    fn default() -> GenerateOptions {
        GenerateOptions { max_new_tokens: 64, stop_tokens: Vec::new() }
    }
}

/// The result of a generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Generation {
    /// The tokens produced, without the prompt and without a stop token.
    pub tokens: Vec<u32>,
    /// Why it ended.
    pub finish: FinishReason,
}

/// One conversation with an [`Engine`]: the cache, every token fed or produced so far and the
/// sampler. Calling [`Session::generate`] again continues from where the last call ended.
#[derive(Debug)]
pub struct Session<'a> {
    engine: &'a Engine,
    cache: KvCache,
    history: Vec<u32>,
    /// A token the model produced that is in `history` but has not been fed to the model yet:
    /// the last token of a generation that ended without needing the next step.
    pending: Option<u32>,
    sampler: Sampler,
}

impl<'a> Session<'a> {
    /// Starts an empty session.
    ///
    /// # Errors
    ///
    /// Returns an error if the sampler settings are invalid.
    pub fn new(engine: &'a Engine, sampler: SamplerConfig) -> Result<Session<'a>> {
        Ok(Session {
            engine,
            cache: engine.new_cache(),
            history: Vec::new(),
            pending: None,
            sampler: Sampler::new(sampler)?,
        })
    }

    /// Every token so far: the prompts and what the model produced.
    pub fn history(&self) -> &[u32] {
        &self.history
    }

    /// The cache, for its length and size.
    pub fn cache(&self) -> &KvCache {
        &self.cache
    }

    /// Forgets the conversation. The sampler keeps its place in its random sequence.
    pub fn reset(&mut self) {
        self.cache.clear();
        self.history.clear();
        self.pending = None;
    }

    /// Feeds `prompt` after what the session already holds and produces tokens until a stop
    /// token, `max_new_tokens`, a full cache, or `on_token` returning `false`. `on_token` sees
    /// each produced token (not a stop token) as soon as it is chosen.
    ///
    /// The produced tokens join the history. The last one is fed to the model only if a later
    /// call continues the session; a stop token is never added.
    ///
    /// # Errors
    ///
    /// Returns an error if `prompt` is empty, an id is out of range, or the prompt does not
    /// fit in the cache's remaining positions. A failed call changes nothing.
    pub fn generate<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        options: &GenerateOptions,
        on_token: F,
    ) -> Result<Generation> {
        if prompt.is_empty() {
            return Err(Error::invalid("generate: the prompt is empty"));
        }
        self.run(prompt, options, on_token)
    }

    /// Continues from where the last call stopped, with no new prompt: feeds the token the
    /// model chose last and produces tokens as [`Session::generate`] does. Calling `generate`
    /// with a prompt and then `resume` again and again writes exactly what one `generate`
    /// with the sum of the limits would have written; this is how a caller writes in small
    /// steps (to keep a page responsive, or to stop between them) without a callback.
    ///
    /// # Errors
    ///
    /// Returns an error if no token is waiting: the session has produced none, the last call
    /// produced none, or it ended on a stop token (which is never added), or if the cache is
    /// full. A failed call changes nothing.
    pub fn resume<F: FnMut(u32) -> bool>(
        &mut self,
        options: &GenerateOptions,
        on_token: F,
    ) -> Result<Generation> {
        if self.pending.is_none() {
            return Err(Error::invalid(
                "resume: no token is waiting (nothing was produced, or the last call ended on a stop token)",
            ));
        }
        self.run(&[], options, on_token)
    }

    /// The loop of [`Session::generate`] and [`Session::resume`]: feeds the token waiting (if
    /// any) and `prompt`, then produces tokens.
    fn run<F: FnMut(u32) -> bool>(
        &mut self,
        prompt: &[u32],
        options: &GenerateOptions,
        mut on_token: F,
    ) -> Result<Generation> {
        let mut feed: Vec<u32> = self.pending.iter().copied().collect();
        feed.extend_from_slice(prompt);
        let mut logits = self.engine.forward(&mut self.cache, &feed)?;
        self.pending = None;
        self.history.extend_from_slice(prompt);

        let mut tokens = Vec::new();
        loop {
            if tokens.len() >= options.max_new_tokens {
                return Ok(Generation { tokens, finish: FinishReason::MaxTokens });
            }
            let token = self.sampler.sample(&logits, &self.history)?;
            if options.stop_tokens.contains(&token) {
                return Ok(Generation { tokens, finish: FinishReason::StopToken(token) });
            }
            tokens.push(token);
            self.history.push(token);
            self.pending = Some(token);
            if !on_token(token) {
                return Ok(Generation { tokens, finish: FinishReason::Stopped });
            }
            if tokens.len() >= options.max_new_tokens {
                return Ok(Generation { tokens, finish: FinishReason::MaxTokens });
            }
            if self.cache.remaining() == 0 {
                return Ok(Generation { tokens, finish: FinishReason::ContextFull });
            }
            logits = self.engine.forward(&mut self.cache, &[token])?;
            self.pending = None;
        }
    }
}
