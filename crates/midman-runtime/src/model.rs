// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-runtime.md, section "model.rs"
// ============================================================================
//! A trained model with its tokenizer, ready to write text.

use crate::request::{Finish, Output, Request};
use crate::writer::Writer;
use midman_checkpoint::TensorFile;
use midman_foundation::{Error, Result};
use midman_inference::{Engine, SamplerConfig, Session, Weights};
use midman_model_config::Preset;
use midman_tokenizer::{SpecialMode, Tokenizer, END_OF_TEXT, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX};

/// What a loaded model is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Info {
    /// The shape of the model.
    pub preset: Preset,
    /// Tokens in the vocabulary.
    pub vocab_size: usize,
    /// Parameters of the network.
    pub parameters: usize,
    /// Tokens of text the model can hold at once (prompt and new text together).
    pub window: usize,
    /// Whether the tokenizer has the three fill-in-the-middle tokens. A model only writes
    /// useful fills if it was trained with a fill-in-the-middle rate above 0.
    pub fim: bool,
}

/// A model and its tokenizer.
#[derive(Debug)]
pub struct LoadedModel {
    engine: Engine,
    tokenizer: Tokenizer,
    preset: Preset,
    vocab: usize,
    parameters: usize,
    end: Option<u32>,
    banned: Vec<u32>,
}

impl LoadedModel {
    /// Loads a model from the bytes of a `weights.safetensors` (or `state.safetensors`) and
    /// the text of the `tokenizer.txt` of the same run. `preset` names the shape; with `None`
    /// it is worked out from the weights, which succeeds for any preset model.
    ///
    /// # Errors
    ///
    /// Returns an error if the bytes are not a checkpoint, the shape matches no preset or
    /// several (or the named one), the tokenizer text is not a tokenizer, or the tokenizer and
    /// the model do not have the same vocabulary size.
    pub fn from_bytes(
        weights: &[u8],
        tokenizer: &str,
        preset: Option<Preset>,
    ) -> Result<LoadedModel> {
        let file = TensorFile::from_bytes(weights)?;
        let vocab = Weights::vocab_size_of(&file)?;
        let preset = match preset {
            Some(preset) => preset,
            None => match Weights::presets_matching(&file)?.as_slice() {
                [one] => *one,
                [] => {
                    return Err(Error::invalid(
                        "the weights match no preset; name the shape (a custom shape cannot be run from here)",
                    ))
                }
                many => {
                    return Err(Error::invalid(format!(
                        "the weights match several presets {many:?}; name one"
                    )))
                }
            },
        };
        let config = preset.config(vocab);
        let weights = Weights::from_file(&file, &config).map_err(|e| {
            let looks_like = Weights::presets_matching(&file).unwrap_or_default();
            if looks_like.is_empty() {
                e
            } else {
                Error::invalid(format!(
                    "{e}\n(the file looks like preset {looks_like:?}; is the preset right?)"
                ))
            }
        })?;
        let tokenizer = Tokenizer::from_text(tokenizer)?;
        if tokenizer.vocab_size() != vocab {
            return Err(Error::invalid(format!(
                "the tokenizer has {} tokens but the model's vocabulary is {vocab}: they are not from the same run",
                tokenizer.vocab_size()
            )));
        }
        let parameters = weights.num_parameters();
        let engine = Engine::new(weights)?;
        let end = tokenizer.special_id(END_OF_TEXT);
        // The other special tokens are never the text wanted; <|endoftext|> ends the text.
        let banned = tokenizer
            .special_tokens()
            .iter()
            .filter(|text| text.as_str() != END_OF_TEXT)
            .filter_map(|text| tokenizer.special_id(text))
            .collect();
        Ok(LoadedModel { engine, tokenizer, preset, vocab, parameters, end, banned })
    }

    /// What this model is.
    pub fn info(&self) -> Info {
        Info {
            preset: self.preset,
            vocab_size: self.vocab,
            parameters: self.parameters,
            window: self.engine.config().max_seq_len,
            fim: [FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX]
                .iter()
                .all(|name| self.tokenizer.special_id(name).is_some()),
        }
    }

    /// The tokens the model is given for `request`, and how many tokens were cut from the
    /// prompt to make it fit.
    ///
    /// The window holds the prompt and the new text, so room is kept for the new text (the
    /// request's `max_new`, but never more than half the window) and a longer prompt loses its
    /// oldest tokens. With a suffix, the prefix loses its oldest tokens and the suffix its
    /// newest, and the suffix may use at most a quarter of the room left (more if the prefix
    /// is short). In a fill the parts are read as plain text whatever `special` says, as in
    /// training, so a document cannot inject a control token. A plain prompt that ends in one
    /// space or tab (and has more text than that) is tokenized without it (see [`held_back`]);
    /// a fill is not touched.
    ///
    /// # Errors
    ///
    /// Returns an error if there is a suffix and the tokenizer has no fill-in-the-middle
    /// tokens, or the prompt is empty and the tokenizer has no `<|endoftext|>`.
    pub fn prompt_tokens(&self, request: &Request) -> Result<(Vec<u32>, usize)> {
        let (ids, dropped, _) = self.prompt_plan(request)?;
        Ok((ids, dropped))
    }

    /// [`LoadedModel::prompt_tokens`], and the one space or tab the prompt ended in that the
    /// tokens leave out (see [`held_back`]), which the writer takes off the front of the new text.
    pub(crate) fn prompt_plan(&self, request: &Request) -> Result<(Vec<u32>, usize, Option<char>)> {
        let window = self.engine.config().max_seq_len;
        let room = request.max_new.min(window / 2).max(1);
        let budget = window.saturating_sub(room).max(1);
        let Some(suffix) = &request.suffix else {
            let mode = if request.special { SpecialMode::Recognize } else { SpecialMode::AsText };
            let (text, held) = held_back(&request.prompt);
            let mut ids = self.tokenizer.encode(text, mode);
            if ids.is_empty() {
                ids.push(self.end.ok_or_else(|| {
                    Error::invalid(
                        "the tokenizer has no <|endoftext|> to start from; give a prompt",
                    )
                })?);
            }
            let dropped = ids.len().saturating_sub(budget);
            ids.drain(..dropped);
            return Ok((ids, dropped, held));
        };
        let id = |name: &str| {
            self.tokenizer
                .special_id(name)
                .ok_or_else(|| Error::invalid(format!("a fill needs a tokenizer with {name}")))
        };
        let (pre, suf, mid) = (id(FIM_PREFIX)?, id(FIM_SUFFIX)?, id(FIM_MIDDLE)?);
        let mut prefix = self.tokenizer.encode(&request.prompt, SpecialMode::AsText);
        let mut after = self.tokenizer.encode(suffix, SpecialMode::AsText);
        let available = budget.saturating_sub(3);
        let (keep_prefix, keep_suffix) = if prefix.len() + after.len() <= available {
            (prefix.len(), after.len())
        } else {
            let first = after.len().min(available / 4);
            let keep_prefix = prefix.len().min(available - first);
            (keep_prefix, after.len().min(available - keep_prefix))
        };
        let dropped = (prefix.len() - keep_prefix) + (after.len() - keep_suffix);
        prefix.drain(..prefix.len() - keep_prefix);
        after.truncate(keep_suffix);
        let mut ids = Vec::with_capacity(prefix.len() + after.len() + 3);
        ids.push(pre);
        ids.extend(prefix);
        ids.push(suf);
        ids.extend(after);
        ids.push(mid);
        Ok((ids, dropped, None))
    }

    /// The bytes of a token (empty for an id the vocabulary does not have).
    pub(crate) fn token_bytes(&self, token: u32) -> &[u8] {
        self.tokenizer.token_bytes(token).unwrap_or_default()
    }

    /// Starts writing for `request`, to be taken a few tokens at a time (see [`Writer`]).
    ///
    /// # Errors
    ///
    /// Returns an error if the request is not valid, the prompt cannot be made (see
    /// [`LoadedModel::prompt_tokens`]) or the sampler settings are out of range.
    pub fn start(&self, request: &Request) -> Result<Writer<'_>> {
        request.validate()?;
        let (prompt, dropped_tokens, held) = self.prompt_plan(request)?;
        let mut banned = if request.keep_special { Vec::new() } else { self.banned.clone() };
        if request.no_end {
            // The end token is banned like the other special tokens, so it is never sampled
            // (a vocabulary without one has nothing to ban).
            banned.extend(self.end);
        }
        let sampler = SamplerConfig {
            temperature: request.temperature,
            top_k: request.top_k,
            top_p: request.top_p,
            repetition_penalty: request.repetition_penalty,
            repetition_window: request.repetition_window,
            banned,
            seed: request.seed,
        };
        let session = Session::new(&self.engine, sampler)?;
        Ok(Writer::new(
            self,
            session,
            prompt,
            dropped_tokens,
            request.max_new,
            self.end.into_iter().collect(),
            held,
        ))
    }

    /// Writes text for `request`. `on_text` gets each piece of new text as soon as it is
    /// whole (a token that ends in the middle of a character waits for the rest); returning
    /// `false` from it stops the writing. This is [`LoadedModel::start`] and a step for each
    /// token.
    ///
    /// # Errors
    ///
    /// Returns an error if the request is not valid, the prompt cannot be made (see
    /// [`LoadedModel::prompt_tokens`]) or the sampler settings are out of range.
    pub fn generate<F: FnMut(&str) -> bool>(
        &self,
        request: &Request,
        mut on_text: F,
    ) -> Result<Output> {
        let mut writer = self.start(request)?;
        let mut text = String::new();
        while writer.finish().is_none() {
            let step = writer.step(1)?;
            if step.text.is_empty() {
                continue;
            }
            text.push_str(&step.text);
            if !on_text(&step.text) {
                let last = writer.stop();
                if !last.text.is_empty() {
                    text.push_str(&last.text);
                    on_text(&last.text);
                }
            }
        }
        Ok(Output {
            text,
            prompt_tokens: writer.prompt_tokens(),
            dropped_tokens: writer.dropped_tokens(),
            new_tokens: writer.new_tokens(),
            finish: writer.finish().unwrap_or(Finish::Stopped),
        })
    }
}

/// The prompt without the one space or tab it ends in, and that character: "token healing".
///
/// The tokenizer gives the last space of a run of spaces to the word after it, so a prompt that
/// ends in spaces ends in a piece (a run of spaces on its own) that the training text only had
/// before a word, and almost never at its end: a prompt of a signature and an opening brace and
/// four spaces ended in a piece the model had never seen, and it ended the text (42 of 48 samples
/// of a trained model, which ended after about five tokens). Giving the model the prompt without
/// its last space puts it where the training text was, and the model then writes the word with
/// its own space, which the writer takes off the front of the new text (the prompt already has
/// it). Only one space or tab is held back, never a newline, and nothing if that would leave
/// nothing: a prompt of one space is given as it is.
pub(crate) fn held_back(prompt: &str) -> (&str, Option<char>) {
    match prompt.chars().next_back() {
        Some(last @ (' ' | '\t')) if prompt.len() > 1 => (&prompt[..prompt.len() - 1], Some(last)),
        _ => (prompt, None),
    }
}
