// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-agent.md, section "model.rs"
// ============================================================================
//! What writes the replies.

use midman_foundation::{Error, Result};
use std::collections::VecDeque;

/// Something that writes the next reply of an agent, given everything it has to go on.
pub trait Model {
    /// The reply to `prompt`.
    ///
    /// # Errors
    ///
    /// Returns an error if the model cannot answer; the episode ends with it.
    fn reply(&mut self, prompt: &str) -> Result<String>;
}

/// A model that plays recorded replies, one for each call, and keeps the prompts it was given.
#[derive(Debug, Clone, Default)]
pub struct ScriptedModel {
    replies: VecDeque<String>,
    prompts: Vec<String>,
}

impl ScriptedModel {
    /// A model that will say these replies in this order.
    pub fn new(replies: &[&str]) -> ScriptedModel {
        ScriptedModel {
            replies: replies.iter().map(|r| (*r).to_string()).collect(),
            prompts: Vec::new(),
        }
    }

    /// The prompts it was given so far.
    pub fn prompts(&self) -> &[String] {
        &self.prompts
    }

    /// How many replies are left.
    pub fn remaining(&self) -> usize {
        self.replies.len()
    }
}

impl Model for ScriptedModel {
    fn reply(&mut self, prompt: &str) -> Result<String> {
        self.prompts.push(prompt.to_string());
        self.replies.pop_front().ok_or_else(|| Error::invalid("the script has no more replies"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replies_come_in_order_and_the_prompts_are_kept() {
        let mut m = ScriptedModel::new(&["one", "two"]);
        assert_eq!(m.remaining(), 2);
        assert_eq!(m.reply("p1").unwrap(), "one");
        assert_eq!(m.reply("p2").unwrap(), "two");
        assert_eq!(m.prompts(), ["p1", "p2"]);
        assert_eq!(m.remaining(), 0);
    }

    #[test]
    fn a_script_that_has_run_out_is_an_error_and_still_keeps_the_prompt() {
        let mut m = ScriptedModel::new(&["only"]);
        m.reply("a").unwrap();
        let err = m.reply("b").unwrap_err().to_string();
        assert!(err.contains("the script has no more replies"), "{err}");
        assert_eq!(m.prompts().len(), 2);
        assert_eq!(ScriptedModel::default().remaining(), 0);
    }
}
