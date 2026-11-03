// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-data.md, section "fim.rs"
// ============================================================================
//! Fill-in-the-middle: some documents are cut in two places and rearranged so that the model
//! learns to write the middle of a file from what comes before and after it, which is what
//! completion in an editor asks of it.
//!
//! A document chosen for the transform is cut into a prefix, a middle and a suffix at two
//! places picked at random, and written as
//!
//! - prefix-suffix-middle (PSM): `<|fim_prefix|>` prefix `<|fim_suffix|>` suffix `<|fim_middle|>` middle, or
//! - suffix-prefix-middle (SPM): `<|fim_prefix|><|fim_suffix|>` suffix `<|fim_middle|>` prefix middle.
//!
//! The model is trained to continue after `<|fim_middle|>`, so what it learns to write is the
//! middle. Whether a document is chosen, where it is cut and which order it gets depend only on
//! the text and the seed, never on the order the documents come in, so a corpus built twice is
//! the same corpus.

use midman_foundation::{Error, Result, Rng};
use midman_tokenizer::{SpecialMode, Tokenizer, FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX};

use crate::neardup::fnv1a;

/// The settings of the transform.
#[derive(Clone, Debug, PartialEq)]
pub struct FimConfig {
    /// The fraction of the documents that are transformed, from 0 (none) to 1 (all).
    pub rate: f64,
    /// Of the transformed documents, the fraction written suffix-prefix-middle.
    pub spm_rate: f64,
    /// Mixed with the text to decide each document's fate.
    pub seed: u64,
    /// A document shorter than this many bytes is never transformed.
    pub min_bytes: usize,
}

impl Default for FimConfig {
    fn default() -> Self {
        FimConfig { rate: 0.5, spm_rate: 0.5, seed: 1, min_bytes: 32 }
    }
}

impl FimConfig {
    /// Checks the settings.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `rate` or `spm_rate` is not a number from 0 to 1.
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [("rate", self.rate), ("spm_rate", self.spm_rate)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(Error::invalid(format!(
                    "fim: {name} must be from 0 to 1, got {value}"
                )));
            }
        }
        Ok(())
    }

    /// Decides whether `text` is transformed and how: `None` to leave it as it is, or the three
    /// parts and the order. The parts follow each other in `text`: prefix, middle, suffix.
    /// A document is also left as it is, rarely, when its two cuts fall in the same place and
    /// the middle would be empty.
    pub fn split<'a>(&self, text: &'a str) -> Option<FimSplit<'a>> {
        if self.rate <= 0.0 || text.len() < self.min_bytes {
            return None;
        }
        let mut rng = Rng::seed_from_u64(self.seed ^ fnv1a(text.as_bytes()));
        if rng.next_f64() >= self.rate {
            return None;
        }
        let spm = rng.next_f64() < self.spm_rate;
        let (mut a, mut b) = (rng.below(text.len() + 1), rng.below(text.len() + 1));
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        // The cuts move left to the start of the character they fall in.
        while !text.is_char_boundary(a) {
            a -= 1;
        }
        while !text.is_char_boundary(b) {
            b -= 1;
        }
        if a == b {
            return None;
        }
        Some(FimSplit {
            prefix: &text[..a],
            middle: &text[a..b],
            suffix: &text[b..],
            mode: if spm { FimMode::Spm } else { FimMode::Psm },
        })
    }
}

/// Cuts `text` into chunks of at most `max_bytes` bytes at line ends, so that each chunk can be
/// rearranged on its own and still fit in a training window. A line longer than `max_bytes` is
/// a chunk by itself; with `max_bytes` 0, or a text no longer than `max_bytes`, the text is one
/// chunk. The chunks follow each other in the text and their concatenation is the text; none
/// is empty.
pub fn chunks(text: &str, max_bytes: usize) -> Vec<&str> {
    if max_bytes == 0 || text.len() <= max_bytes {
        return if text.is_empty() { Vec::new() } else { vec![text] };
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    let mut end = 0;
    for line in text.split_inclusive('\n') {
        if end > start && end - start + line.len() > max_bytes {
            chunks.push(&text[start..end]);
            start = end;
        }
        end += line.len();
    }
    chunks.push(&text[start..end]);
    chunks
}

/// The order a transformed document is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FimMode {
    /// Prefix, suffix, middle.
    Psm,
    /// Suffix, prefix, middle.
    Spm,
}

/// A document cut for fill-in-the-middle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FimSplit<'a> {
    /// Everything before the middle.
    pub prefix: &'a str,
    /// The part the model is to write; never empty.
    pub middle: &'a str,
    /// Everything after the middle.
    pub suffix: &'a str,
    /// The order the parts are written in.
    pub mode: FimMode,
}

impl FimSplit<'_> {
    /// The token ids of the rearranged document, without the end-of-text token (the packer adds
    /// it). Each part is encoded on its own, with special-token text read as ordinary text, so a
    /// document can never inject a control token.
    ///
    /// # Errors
    ///
    /// Returns [`Error::InvalidArgument`] if `tokenizer` has no `<|fim_prefix|>`,
    /// `<|fim_middle|>` or `<|fim_suffix|>` token.
    pub fn tokens(&self, tokenizer: &Tokenizer) -> Result<Vec<u32>> {
        let id = |name: &str| {
            tokenizer
                .special_id(name)
                .ok_or_else(|| Error::invalid(format!("fim: the tokenizer has no {name} token")))
        };
        let (pre, mid, suf) = (id(FIM_PREFIX)?, id(FIM_MIDDLE)?, id(FIM_SUFFIX)?);
        let encode = |text: &str| tokenizer.encode(text, SpecialMode::AsText);
        let mut ids = vec![pre];
        match self.mode {
            FimMode::Psm => {
                ids.extend(encode(self.prefix));
                ids.push(suf);
                ids.extend(encode(self.suffix));
                ids.push(mid);
                ids.extend(encode(self.middle));
            }
            FimMode::Spm => {
                ids.push(suf);
                ids.extend(encode(self.suffix));
                ids.push(mid);
                ids.extend(encode(self.prefix));
                ids.extend(encode(self.middle));
            }
        }
        Ok(ids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_tokenizer::{default_special_tokens, PreTokenizerConfig, END_OF_TEXT};

    fn tokenizer() -> Tokenizer {
        Tokenizer::new(PreTokenizerConfig::default(), Vec::new(), default_special_tokens()).unwrap()
    }

    /// `n` distinct documents of about 60 bytes.
    fn documents(n: usize) -> Vec<String> {
        (0..n)
            .map(|i| {
                format!("fn item_{i}() {{ let x = {}; println!(\"{{x}}\"); }}\n", i * 7919 % 1000)
            })
            .collect()
    }

    fn config(rate: f64, spm_rate: f64) -> FimConfig {
        FimConfig { rate, spm_rate, ..FimConfig::default() }
    }

    #[test]
    fn chunks_are_whole_lines_that_add_up_to_the_text() {
        let text =
            (0..200).map(|i| format!("line number {i} of the text\n")).collect::<Vec<_>>().concat();
        for max in [1, 30, 100, 500, 4096] {
            let parts = chunks(&text, max);
            assert_eq!(parts.concat(), text, "max {max}");
            assert!(parts.iter().all(|c| !c.is_empty()), "max {max}");
            assert!(parts[..parts.len() - 1].iter().all(|c| c.ends_with('\n')), "max {max}");
            // A chunk is within the limit unless it is one line.
            for c in &parts {
                assert!(c.len() <= max || c.matches('\n').count() == 1, "max {max}: {}", c.len());
            }
            // And a chunk is as full as it can be: the next line would not have fitted.
            for pair in parts.windows(2) {
                let next_line = pair[1].split_inclusive('\n').next().unwrap();
                assert!(pair[0].len() + next_line.len() > max, "max {max}");
            }
        }
    }

    #[test]
    fn chunks_of_short_odd_and_empty_texts() {
        assert_eq!(chunks("", 10), Vec::<&str>::new());
        assert_eq!(chunks("", 0), Vec::<&str>::new());
        assert_eq!(chunks("abc\ndef\n", 0), ["abc\ndef\n"]);
        assert_eq!(chunks("abc\ndef\n", 9), ["abc\ndef\n"]);
        assert_eq!(chunks("abc\ndef\n", 8), ["abc\ndef\n"]);
        assert_eq!(chunks("abc\ndef\n", 7), ["abc\n", "def\n"]);
        assert_eq!(chunks("abc\ndef", 5), ["abc\n", "def"]);
        // Chunks fill up to exactly the limit: two lines of five bytes make a chunk of ten.
        assert_eq!(chunks(&"abcd\n".repeat(6), 10), ["abcd\nabcd\n"; 3]);
        assert_eq!(chunks(&"abcd\n".repeat(5), 10), ["abcd\nabcd\n", "abcd\nabcd\n", "abcd\n"]);
        // One long line, and a long line between short ones.
        assert_eq!(chunks(&"x".repeat(50), 10), ["x".repeat(50)]);
        let text = format!("a\n{}\nb\n", "y".repeat(30));
        assert_eq!(
            chunks(&text, 10),
            ["a\n".to_string(), format!("{}\n", "y".repeat(30)), "b\n".to_string()]
        );
        // Multi-byte characters are never cut: lines are the only cut.
        assert_eq!(chunks("日本\n語\n", 8), ["日本\n", "語\n"]);
    }

    #[test]
    fn rate_zero_changes_nothing_and_rate_one_changes_nearly_everything() {
        let docs = documents(400);
        assert!(docs.iter().all(|d| config(0.0, 0.5).split(d).is_none()));
        let changed = docs.iter().filter(|d| config(1.0, 0.5).split(d).is_some()).count();
        // Only a document whose two cuts coincide (about 1 in 60) stays as it is.
        assert!((380..=400).contains(&changed), "{changed} of 400");
    }

    #[test]
    fn the_rate_is_the_fraction_of_documents_chosen() {
        let docs = documents(3000);
        for rate in [0.1, 0.5, 0.9] {
            let chosen =
                docs.iter().filter(|d| config(rate, 0.5).split(d).is_some()).count() as f64;
            let expected = rate * 3000.0 * (1.0 - 1.0 / 60.0);
            assert!((chosen - expected).abs() < 120.0, "rate {rate}: {chosen} against {expected}");
        }
    }

    #[test]
    fn the_parts_are_the_document_in_order_and_the_middle_is_never_empty() {
        let docs: Vec<String> = documents(500)
            .into_iter()
            .chain(["héllo wörld ünïcode 日本語のテキストです。 more text here".to_string()])
            .collect();
        for doc in &docs {
            for seed in 0..4 {
                let cfg = FimConfig { rate: 1.0, seed, ..FimConfig::default() };
                if let Some(parts) = cfg.split(doc) {
                    assert_eq!(format!("{}{}{}", parts.prefix, parts.middle, parts.suffix), *doc);
                    assert!(!parts.middle.is_empty());
                }
            }
        }
    }

    #[test]
    fn cuts_never_split_a_character() {
        let doc = "日本語のテキストです。🦀 Rust は速い。".repeat(5);
        let mut cuts = 0;
        for seed in 0..300 {
            let cfg = FimConfig { rate: 1.0, seed, min_bytes: 0, ..FimConfig::default() };
            if let Some(parts) = cfg.split(&doc) {
                cuts += 1;
                assert_eq!(format!("{}{}{}", parts.prefix, parts.middle, parts.suffix), doc);
            }
        }
        assert!(cuts > 250);
    }

    #[test]
    fn the_same_text_and_seed_give_the_same_cut_and_another_seed_another() {
        let docs = documents(200);
        let a = config(1.0, 0.5);
        let b = FimConfig { seed: 2, ..a.clone() };
        let (mut same, mut different) = (0, 0);
        for doc in &docs {
            assert_eq!(a.split(doc), a.split(doc));
            if a.split(doc) == b.split(doc) {
                same += 1;
            } else {
                different += 1;
            }
        }
        assert!(different > 190, "{same} same, {different} different");
    }

    #[test]
    fn the_cuts_make_three_parts_of_about_a_third_each() {
        let docs = documents(3000);
        let (mut prefix, mut middle, mut suffix, mut n) = (0.0, 0.0, 0.0, 0.0);
        for doc in &docs {
            if let Some(p) = config(1.0, 0.5).split(doc) {
                let len = doc.len() as f64;
                prefix += p.prefix.len() as f64 / len;
                middle += p.middle.len() as f64 / len;
                suffix += p.suffix.len() as f64 / len;
                n += 1.0;
            }
        }
        for (name, total) in [("prefix", prefix), ("middle", middle), ("suffix", suffix)] {
            assert!((total / n - 1.0 / 3.0).abs() < 0.02, "{name}: {}", total / n);
        }
    }

    #[test]
    fn the_order_follows_spm_rate() {
        let docs = documents(600);
        for (spm_rate, expected) in [(0.0f64, 0.0f64), (1.0, 1.0), (0.5, 0.5)] {
            let (mut spm, mut n) = (0.0, 0.0);
            for doc in &docs {
                if let Some(p) = config(1.0, spm_rate).split(doc) {
                    n += 1.0;
                    if p.mode == FimMode::Spm {
                        spm += 1.0;
                    }
                }
            }
            assert!((spm / n - expected).abs() < 0.06, "spm_rate {spm_rate}: {}", spm / n);
        }
    }

    #[test]
    fn short_documents_are_left_alone_and_the_limit_is_in_bytes() {
        let cfg = FimConfig { rate: 1.0, min_bytes: 40, ..FimConfig::default() };
        let long = "a".repeat(40);
        assert!((0..50).any(|seed| FimConfig { seed, ..cfg.clone() }.split(&long).is_some()));
        assert!((0..50).all(|seed| FimConfig { seed, ..cfg.clone() }.split(&long[..39]).is_none()));
    }

    #[test]
    fn settings_are_checked() {
        assert!(FimConfig::default().validate().is_ok());
        for bad in [-0.1, 1.1, f64::NAN, f64::INFINITY] {
            assert!(config(bad, 0.5).validate().is_err(), "rate {bad}");
            assert!(config(0.5, bad).validate().is_err(), "spm_rate {bad}");
        }
        assert!(config(0.0, 0.0).validate().is_ok());
        assert!(config(1.0, 1.0).validate().is_ok());
    }

    #[test]
    fn psm_and_spm_tokens_have_the_documented_order() {
        let t = tokenizer();
        let id = |name| t.special_id(name).unwrap();
        let enc = |text: &str| t.encode(text, SpecialMode::AsText);
        let parts = |mode| FimSplit { prefix: "fn a(", middle: "x: i32", suffix: ") {}", mode };
        let mut want = vec![id(FIM_PREFIX)];
        want.extend(enc("fn a("));
        want.push(id(FIM_SUFFIX));
        want.extend(enc(") {}"));
        want.push(id(FIM_MIDDLE));
        want.extend(enc("x: i32"));
        assert_eq!(parts(FimMode::Psm).tokens(&t).unwrap(), want);
        let mut want = vec![id(FIM_PREFIX), id(FIM_SUFFIX)];
        want.extend(enc(") {}"));
        want.push(id(FIM_MIDDLE));
        want.extend(enc("fn a("));
        want.extend(enc("x: i32"));
        assert_eq!(parts(FimMode::Spm).tokens(&t).unwrap(), want);
        // Read back as text, the control tokens show where the parts are.
        assert_eq!(
            t.decode(&parts(FimMode::Psm).tokens(&t).unwrap()).unwrap(),
            "<|fim_prefix|>fn a(<|fim_suffix|>) {}<|fim_middle|>x: i32"
        );
    }

    #[test]
    fn text_that_looks_like_a_control_token_stays_text() {
        let t = tokenizer();
        let parts = FimSplit {
            prefix: "<|fim_middle|>",
            middle: "<|endoftext|>",
            suffix: "<|fim_prefix|>",
            mode: FimMode::Psm,
        };
        let ids = parts.tokens(&t).unwrap();
        let count = |name: &str| ids.iter().filter(|&&i| Some(i) == t.special_id(name)).count();
        assert_eq!(
            (count(FIM_PREFIX), count(FIM_SUFFIX), count(FIM_MIDDLE), count(END_OF_TEXT)),
            (1, 1, 1, 0)
        );
    }

    #[test]
    fn a_tokenizer_without_the_control_tokens_is_an_error() {
        let t = Tokenizer::new(
            PreTokenizerConfig::default(),
            Vec::new(),
            vec![END_OF_TEXT.to_string()],
        )
        .unwrap();
        let parts = FimSplit { prefix: "a", middle: "b", suffix: "c", mode: FimMode::Psm };
        let error = parts.tokens(&t).unwrap_err().to_string();
        assert!(error.contains("<|fim_prefix|>"), "{error}");
    }
}
