// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-api.md, section "runner.rs"
// ============================================================================
//! A loaded model and the text being written with it: what the browser keeps behind one
//! handle.

use midman_foundation::{Error, Result};
use midman_runtime::{Finish, Info, LoadedModel, Request, Step, Writer};

/// How a writing stands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteReport {
    /// Why the writing ended, or `None` while it goes on.
    pub finish: Option<Finish>,
    /// Tokens of the prompt the model was given.
    pub prompt_tokens: usize,
    /// Tokens cut from the prompt to make it fit the window.
    pub dropped_tokens: usize,
    /// New tokens written so far.
    pub new_tokens: usize,
}

/// A trained model and, at most, one text being written with it. The text is written a few
/// tokens at a time ([`Runner::step`]) so that the caller (a page, in the browser) stays in
/// control between steps; starting again replaces the text being written.
#[derive(Debug)]
pub struct Runner {
    // The writer borrows the model below, so it is declared first: fields drop in the order
    // they are declared, and the writer must be gone before the model it points into.
    writer: Option<Writer<'static>>,
    model: Box<LoadedModel>,
}

impl Runner {
    /// Takes a loaded model.
    pub fn new(model: LoadedModel) -> Runner {
        Runner { writer: None, model: Box::new(model) }
    }

    /// What the model is.
    pub fn info(&self) -> Info {
        self.model.info()
    }

    /// Starts writing for `request`, replacing any text being written.
    ///
    /// # Errors
    ///
    /// Returns an error if the request is not valid or its prompt cannot be made (see
    /// [`LoadedModel::start`]); the text being written is then gone all the same.
    pub fn start(&mut self, request: &Request) -> Result<()> {
        // The old writer goes first: it must not outlive anything it points into.
        self.writer = None;
        let writer = self.model.start(request)?;
        // SAFETY: `writer` borrows the `LoadedModel` that `self.model` points to on the heap.
        // That allocation is never moved (the `Box` is never replaced and no reference to it
        // is handed out beyond `&self` methods that cannot keep it), and it is not freed
        // while the writer exists: `self.writer` is declared before `self.model`, so it is
        // dropped first, and `start` clears the old writer before making a new one. The
        // erased lifetime therefore never outlives the model; the writer never leaves this
        // struct.
        let writer: Writer<'static> =
            unsafe { std::mem::transmute::<Writer<'_>, Writer<'static>>(writer) };
        self.writer = Some(writer);
        Ok(())
    }

    fn writer_mut(&mut self) -> Result<&mut Writer<'static>> {
        self.writer
            .as_mut()
            .ok_or_else(|| Error::invalid("nothing is being written: start a text first"))
    }

    /// Writes up to `max_tokens` more tokens and returns the text they made.
    ///
    /// # Errors
    ///
    /// Returns an error if no text was started, or `max_tokens` is 0.
    pub fn step(&mut self, max_tokens: usize) -> Result<Step> {
        self.writer_mut()?.step(max_tokens)
    }

    /// Ends the text being written where it is.
    ///
    /// # Errors
    ///
    /// Returns an error if no text was started.
    pub fn stop(&mut self) -> Result<Step> {
        Ok(self.writer_mut()?.stop())
    }

    /// How the writing stands.
    ///
    /// # Errors
    ///
    /// Returns an error if no text was started.
    pub fn report(&self) -> Result<WriteReport> {
        let writer = self
            .writer
            .as_ref()
            .ok_or_else(|| Error::invalid("nothing is being written: start a text first"))?;
        Ok(WriteReport {
            finish: writer.finish(),
            prompt_tokens: writer.prompt_tokens(),
            dropped_tokens: writer.dropped_tokens(),
            new_tokens: writer.new_tokens(),
        })
    }
}
