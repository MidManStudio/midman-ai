// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-training.md, section "classes.rs"
// ============================================================================
//! The loss of a model by kind of token: does it know when to close a brace?
//!
//! One mean loss cannot tell a model that knows nothing from a model that knows everything
//! except one thing. This splits the held-out loss by the kind of the token that has to be
//! predicted (a closing brace, a closing parenthesis, an opening brace, whitespace, a word,
//! anything else) and reports, for each kind, the loss in nats and how often the model's first
//! choice was the right token (top-1 accuracy).
//!
//! A loss for each token depends on the vocabulary: a token of a larger one stands for more
//! text and is harder to predict. The report therefore also counts the bytes of text the
//! targets stand for, so the loss can be read in bits per byte
//! ([`ClassLoss::bits_per_byte`]), which two vocabularies can be compared by.
//!
//! A kind is a property of the *target* token's bytes, so a table is made from the bytes of
//! each token of the vocabulary ([`ClassTable::standard`]). The kinds do not overlap, so their
//! tokens add up to all of them and their losses (weighted by tokens) to the loss of all.
//! The same sequences and batches are used as by [`crate::evaluate_model`], so the `all` row
//! is the number the training run printed.

use crate::trainer::{eval_batch, eval_plan};
use midman_data::Sequences;
use midman_foundation::{Error, Result};
use midman_model::MidManModel;
use std::fmt::Write as _;

/// The names of the standard kinds of token, in the order [`classify`] numbers them.
pub const STANDARD_CLASSES: [&str; 6] =
    ["close brace", "close paren or bracket", "open brace", "whitespace", "word", "other"];

/// Which of the [`STANDARD_CLASSES`] a token with these bytes is (the index).
///
/// Leading and trailing ASCII whitespace is looked past, except that a token of nothing but
/// whitespace is `whitespace` (and a token with no bytes is `other`). Then the first match
/// wins:
///
/// 1. it starts with `}`: `close brace` (so `}`, `}\n`, `    }`, `});` and `},` all are);
/// 2. it starts with `)` or `]`: `close paren or bracket`;
/// 3. it ends with `{`: `open brace` (`{`, ` {`, `) {` is already a close paren);
/// 4. it is only letters, digits and underscores: `word`;
/// 5. anything else, such as an operator or a special token: `other`.
pub fn classify(bytes: &[u8]) -> usize {
    let is_space = |b: &u8| b.is_ascii_whitespace();
    if bytes.is_empty() {
        return 5;
    }
    let Some(start) = bytes.iter().position(|b| !is_space(b)) else {
        return 3;
    };
    let end = bytes.iter().rposition(|b| !is_space(b)).map_or(start, |i| i + 1);
    let core = &bytes[start..end];
    match core[0] {
        b'}' => return 0,
        b')' | b']' => return 1,
        _ => {}
    }
    if core[core.len() - 1] == b'{' {
        return 2;
    }
    if core.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'_') {
        return 4;
    }
    5
}

/// The kind of each token of a vocabulary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClassTable {
    names: Vec<String>,
    of: Vec<usize>,
    /// The bytes of text each token stands for: zeros in a table of kinds of your own.
    lengths: Vec<usize>,
}

impl ClassTable {
    /// The standard kinds ([`STANDARD_CLASSES`]) of the tokens whose bytes are given, one entry
    /// for each id in order. The number of bytes of an entry is what the token counts for in
    /// bits per byte, so give no bytes for a token that is not text, such as a special one.
    pub fn standard(token_bytes: &[Vec<u8>]) -> ClassTable {
        ClassTable {
            names: STANDARD_CLASSES.iter().map(|n| (*n).to_string()).collect(),
            of: token_bytes.iter().map(|b| classify(b)).collect(),
            lengths: token_bytes.iter().map(Vec::len).collect(),
        }
    }

    /// A table of kinds of your own: `of[id]` is the index into `names` of token `id`.
    ///
    /// # Errors
    ///
    /// Returns an error if there are no kinds or an index is out of range.
    pub fn new(names: Vec<String>, of: Vec<usize>) -> Result<ClassTable> {
        if names.is_empty() {
            return Err(Error::invalid("a class table needs at least one kind"));
        }
        if let Some(bad) = of.iter().find(|&&c| c >= names.len()) {
            return Err(Error::invalid(format!(
                "a token is in kind {bad} but there are only {} kinds",
                names.len()
            )));
        }
        let lengths = vec![0; of.len()];
        Ok(ClassTable { names, of, lengths })
    }

    /// The names of the kinds.
    pub fn names(&self) -> &[String] {
        &self.names
    }

    /// How many tokens the table has a kind for.
    pub fn vocab_size(&self) -> usize {
        self.of.len()
    }

    /// The kind of token `id`, or `None` if the table has no such token.
    pub fn class_of(&self, id: usize) -> Option<usize> {
        self.of.get(id).copied()
    }
}

/// How a model does on one kind of token.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassLoss {
    /// The name of the kind (`all` for every token).
    pub name: String,
    /// How many tokens of this kind were predicted.
    pub tokens: u64,
    /// How many bytes of text those tokens stand for (0 if the table does not say).
    pub bytes: u64,
    /// The mean loss on them, in nats. NaN if there were none.
    pub loss: f32,
    /// The share of them that the model's first choice got right, from 0 to 1. NaN if there
    /// were none.
    pub top1: f32,
}

impl ClassLoss {
    /// The loss as bits for each byte of text the tokens stand for: the same unit whatever the
    /// vocabulary. NaN if they stand for no text.
    pub fn bits_per_byte(&self) -> f64 {
        if self.bytes == 0 {
            return f64::NAN;
        }
        f64::from(self.loss) * self.tokens as f64 / std::f64::consts::LN_2 / self.bytes as f64
    }
}

/// The loss of a model by kind of token on one set of data.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassReport {
    /// Every token.
    pub all: ClassLoss,
    /// Each kind of the table, in its order.
    pub classes: Vec<ClassLoss>,
}

#[derive(Debug, Clone, Copy, Default)]
struct Acc {
    tokens: u64,
    nll: f64,
    hits: u64,
    bytes: u64,
}

impl Acc {
    fn into_loss(self, name: &str) -> ClassLoss {
        let n = self.tokens as f64;
        let (loss, top1) = if self.tokens == 0 {
            (f32::NAN, f32::NAN)
        } else {
            ((self.nll / n) as f32, (self.hits as f64 / n) as f32)
        };
        ClassLoss { name: name.to_string(), tokens: self.tokens, bytes: self.bytes, loss, top1 }
    }
}

/// Adds the positions of one batch to the sums: for each of the `targets.len()` rows of
/// `logits` (`vocab` numbers each), the loss of the target token and whether the largest
/// logit (the first if there is a tie) is the target.
fn accumulate(
    logits: &[f32],
    vocab: usize,
    targets: &[usize],
    table: &ClassTable,
    acc: &mut [Acc],
) -> Result<()> {
    if logits.len() != targets.len() * vocab {
        return Err(Error::invalid(format!(
            "{} logits for {} positions of {vocab} tokens",
            logits.len(),
            targets.len()
        )));
    }
    for (row, &target) in logits.chunks_exact(vocab).zip(targets) {
        if target >= vocab {
            return Err(Error::invalid(format!(
                "target {target} is not in a vocabulary of {vocab}"
            )));
        }
        let mut best = 0;
        let mut max = row[0];
        for (i, &v) in row.iter().enumerate() {
            if v > max {
                max = v;
                best = i;
            }
        }
        // log-sum-exp, shifted by the maximum so that large logits do not overflow.
        let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
        let nll = f64::from(max) + sum.ln() - f64::from(row[target]);
        let class = table
            .class_of(target)
            .ok_or_else(|| Error::invalid(format!("the class table has no token {target}")))?;
        let slot = &mut acc[class];
        slot.tokens += 1;
        slot.nll += nll;
        slot.hits += u64::from(best == target);
        // As long as `of`, which had the target.
        slot.bytes += table.lengths[target] as u64;
    }
    Ok(())
}

fn report_of(table: &ClassTable, acc: &[Acc]) -> ClassReport {
    let mut all = Acc::default();
    for a in acc {
        all.tokens += a.tokens;
        all.nll += a.nll;
        all.hits += a.hits;
        all.bytes += a.bytes;
    }
    ClassReport {
        all: all.into_loss("all"),
        classes: acc.iter().zip(table.names()).map(|(a, name)| a.into_loss(name)).collect(),
    }
}

/// The loss of `model` on `data` by kind of token, over the same sequences and batches as
/// [`crate::evaluate_model`] (`batch_size` sequences a batch, at most `max_batches` batches,
/// at even distances through the data), so `all.loss` is the loss that returns.
///
/// # Errors
///
/// Returns an error if the table does not have the model's vocabulary, or under the conditions
/// of [`crate::evaluate_model`].
pub fn evaluate_classes(
    model: &MidManModel,
    data: &Sequences,
    batch_size: usize,
    max_batches: usize,
    table: &ClassTable,
) -> Result<ClassReport> {
    let vocab = model.config().vocab_size;
    if table.vocab_size() != vocab {
        return Err(Error::invalid(format!(
            "the class table has {} tokens and the model's vocabulary is {vocab}",
            table.vocab_size()
        )));
    }
    let plan = eval_plan(vocab, data, batch_size, max_batches)?;
    let mut acc = vec![Acc::default(); table.names().len()];
    for b in 0..plan.batches {
        let (inputs, targets) = eval_batch(data, &plan, b)?;
        let logits = model.forward(&inputs, plan.batch, plan.seq)?;
        accumulate(logits.data(), vocab, &targets, table, &mut acc)?;
    }
    Ok(report_of(table, &acc))
}

fn percent(value: f32) -> String {
    if value.is_nan() {
        "-".to_string()
    } else {
        format!("{:.1}%", value * 100.0)
    }
}

fn number(value: f32, digits: usize, scale: f32) -> String {
    if value.is_nan() {
        "-".to_string()
    } else {
        format!("{:.digits$}", value * scale)
    }
}

/// A Markdown table of a report for the held-out set `set`: each kind with its share of the
/// tokens, its loss and its top-1 accuracy, and under it the loss of all in bits per byte.
pub fn render_markdown(set: &str, report: &ClassReport) -> String {
    let mut out = format!(
        "### Loss by kind of token, {set}\n\n| kind | tokens | share | loss | top-1 |\n|---|---|---|---|---|\n"
    );
    let total = report.all.tokens as f32;
    for row in std::iter::once(&report.all).chain(&report.classes) {
        let share = if total > 0.0 { row.tokens as f32 / total } else { f32::NAN };
        let _ = writeln!(
            out,
            "| {} | {} | {} | {} | {} |",
            row.name,
            row.tokens,
            percent(share),
            number(row.loss, 3, 1.0),
            percent(row.top1)
        );
    }
    if report.all.bytes > 0 {
        let _ = writeln!(
            out,
            "\nBits per byte (all): **{:.3}**, over {} bytes of text, {:.2} bytes a token.",
            report.all.bits_per_byte(),
            report.all.bytes,
            report.all.bytes as f64 / report.all.tokens as f64
        );
    }
    out
}

/// Tab-separated lines of reports: a header, then for each set and kind its tokens, loss,
/// top-1 accuracy (`-` where there were no tokens of the kind) and bytes of text.
pub fn render_tsv(sets: &[(String, ClassReport)]) -> String {
    let mut out = String::from("set\tkind\ttokens\tloss\ttop1\tbytes\n");
    for (set, report) in sets {
        for row in std::iter::once(&report.all).chain(&report.classes) {
            let _ = writeln!(
                out,
                "{set}\t{}\t{}\t{}\t{}\t{}",
                row.name,
                row.tokens,
                number(row.loss, 6, 1.0),
                number(row.top1, 6, 1.0),
                row.bytes
            );
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kind(bytes: &str) -> &'static str {
        STANDARD_CLASSES[classify(bytes.as_bytes())]
    }

    #[test]
    fn tokens_are_sorted_by_what_they_close_open_or_are() {
        for (text, want) in [
            ("}", "close brace"),
            ("}\n", "close brace"),
            ("}\n\n", "close brace"),
            ("    }", "close brace"),
            ("});", "close brace"),
            ("},", "close brace"),
            (")", "close paren or bracket"),
            ("))", "close paren or bracket"),
            (");", "close paren or bracket"),
            ("]", "close paren or bracket"),
            (") {", "close paren or bracket"),
            ("{", "open brace"),
            (" {", "open brace"),
            ("{\n", "open brace"),
            ("fn main() {", "open brace"),
            ("\n", "whitespace"),
            ("    ", "whitespace"),
            (" \n\t", "whitespace"),
            ("foo", "word"),
            (" foo", "word"),
            ("_x1", "word"),
            ("42", "word"),
            ("->", "other"),
            ("::", "other"),
            ("<|endoftext|>", "other"),
            ("a.b", "other"),
            ("", "other"),
        ] {
            assert_eq!(kind(text), want, "{text:?}");
        }
        // Bytes that are not UTF-8 are not a word.
        assert_eq!(STANDARD_CLASSES[classify(&[0xff, 0xfe])], "other");
        assert_eq!(STANDARD_CLASSES[classify(&[b'}', 0xff])], "close brace");
    }

    #[test]
    fn a_table_is_made_from_the_bytes_of_each_token() {
        let bytes: Vec<Vec<u8>> =
            ["}", "x", "\n", "{"].iter().map(|s| s.as_bytes().to_vec()).collect();
        let table = ClassTable::standard(&bytes);
        assert_eq!(table.vocab_size(), 4);
        assert_eq!(table.names().len(), 6);
        assert_eq!([0, 1, 2, 3].map(|i| table.class_of(i)), [Some(0), Some(4), Some(3), Some(2)]);
        assert_eq!(table.class_of(4), None);
    }

    #[test]
    fn a_table_of_your_own_is_checked() {
        let names = vec!["a".to_string(), "b".to_string()];
        assert!(ClassTable::new(names.clone(), vec![0, 1, 1]).is_ok());
        assert!(ClassTable::new(names.clone(), vec![0, 2])
            .unwrap_err()
            .to_string()
            .contains("kind 2"));
        assert!(ClassTable::new(Vec::new(), Vec::new()).is_err());
    }

    fn two_kinds() -> ClassTable {
        ClassTable::new(vec!["a".to_string(), "b".to_string()], vec![0, 1, 1]).unwrap()
    }

    #[test]
    fn the_loss_and_the_first_choice_are_worked_out_for_each_position() {
        // Three tokens; kinds: token 0 is `a`, tokens 1 and 2 are `b`.
        let table = two_kinds();
        let logits = [
            0.0, 0.0, 0.0, // uniform: loss ln 3; the first choice is token 0
            10.0, 0.0, 0.0, // sure of token 0
            0.0, 3.0, 1.0, // prefers token 1
        ];
        let mut acc = vec![Acc::default(); 2];
        // Targets: 1 (kind b, a miss), 0 (kind a, a hit), 2 (kind b, a miss).
        accumulate(&logits, 3, &[1, 0, 2], &table, &mut acc).unwrap();
        assert_eq!((acc[0].tokens, acc[0].hits), (1, 1));
        assert_eq!((acc[1].tokens, acc[1].hits), (2, 0));
        let ln3 = 3.0f64.ln();
        let sure = (1.0 + 2.0 * (-10.0f64).exp()).ln();
        let lse = (0.0f64.exp() + 3.0f64.exp() + 1.0f64.exp()).ln();
        assert!((acc[0].nll - sure).abs() < 1e-6, "{} vs {sure}", acc[0].nll);
        assert!((acc[1].nll - (ln3 + (lse - 1.0))).abs() < 1e-6, "{}", acc[1].nll);
        let report = report_of(&table, &acc);
        assert_eq!(report.all.tokens, 3);
        assert!((f64::from(report.all.loss) - (sure + ln3 + lse - 1.0) / 3.0).abs() < 1e-5);
        assert!((report.all.top1 - 1.0 / 3.0).abs() < 1e-6);
        assert_eq!(report.classes[0].name, "a");
        assert!((report.classes[0].top1 - 1.0).abs() < 1e-6);
        assert!((report.classes[1].top1 - 0.0).abs() < 1e-6);
    }

    #[test]
    fn huge_logits_do_not_overflow_and_a_tie_goes_to_the_first() {
        let table = two_kinds();
        let mut acc = vec![Acc::default(); 2];
        // Two equal maxima of 1000: the loss of either is ln 2, and the first one is chosen.
        accumulate(&[1000.0, 1000.0, 0.0], 3, &[1], &table, &mut acc).unwrap();
        assert!((acc[1].nll - 2.0f64.ln()).abs() < 1e-6, "{}", acc[1].nll);
        assert_eq!(acc[1].hits, 0, "the tie goes to token 0, not to the target 1");
        accumulate(&[1000.0, 1000.0, 0.0], 3, &[0], &table, &mut acc).unwrap();
        assert_eq!(acc[0].hits, 1);
    }

    #[test]
    fn bad_shapes_and_targets_are_errors() {
        let table = two_kinds();
        let mut acc = vec![Acc::default(); 2];
        let message = accumulate(&[0.0; 5], 3, &[0, 1], &table, &mut acc).unwrap_err().to_string();
        assert!(message.contains("5 logits for 2 positions of 3"), "{message}");
        assert!(accumulate(&[0.0; 3], 3, &[3], &table, &mut acc).is_err());
        // A table that does not have the target token.
        let short = ClassTable::new(vec!["a".to_string()], vec![0, 0]).unwrap();
        assert!(accumulate(&[0.0; 3], 3, &[2], &short, &mut [Acc::default()]).is_err());
    }

    #[test]
    fn a_kind_with_no_tokens_has_no_numbers_and_is_shown_as_a_dash() {
        let table = two_kinds();
        let mut acc = vec![Acc::default(); 2];
        accumulate(&[0.0, 0.0, 0.0], 3, &[0], &table, &mut acc).unwrap();
        let report = report_of(&table, &acc);
        assert_eq!(report.classes[1].tokens, 0);
        assert!(report.classes[1].loss.is_nan() && report.classes[1].top1.is_nan());
        let md = render_markdown("rust-code", &report);
        assert!(md.starts_with("### Loss by kind of token, rust-code\n"), "{md}");
        assert!(md.contains("| all | 1 | 100.0% | 1.099 | 100.0% |"), "{md}");
        assert!(md.contains("| a | 1 | 100.0% | 1.099 | 100.0% |"), "{md}");
        assert!(md.contains("| b | 0 | 0.0% | - | - |"), "{md}");
        // A table of your own says nothing about bytes, so there is no line for them.
        assert!(!md.contains("Bits per byte"), "{md}");
        let tsv = render_tsv(&[("rust-code".to_string(), report)]);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines[0], "set\tkind\ttokens\tloss\ttop1\tbytes");
        assert_eq!(lines[1], "rust-code\tall\t1\t1.098612\t1.000000\t0");
        assert_eq!(lines[3], "rust-code\tb\t0\t-\t-\t0");
    }

    #[test]
    fn bits_per_byte_count_the_bytes_of_the_targets() {
        // Token 0 is two bytes, token 1 is three, token 2 stands for no text.
        let table = ClassTable::standard(&[b"}}".to_vec(), b"abc".to_vec(), Vec::new()]);
        let mut acc = vec![Acc::default(); table.names().len()];
        // Two batches, so the bytes add up over them.
        accumulate(&[0.0; 6], 3, &[0, 1], &table, &mut acc).unwrap();
        accumulate(&[0.0; 3], 3, &[2], &table, &mut acc).unwrap();
        let report = report_of(&table, &acc);
        assert_eq!((report.all.tokens, report.all.bytes), (3, 5));
        // Each position costs log2 3 bits; the token with no text costs them and adds no byte.
        let want = 3.0 * 3.0f64.log2() / 5.0;
        assert!((report.all.bits_per_byte() - want).abs() < 1e-6);
        assert_eq!(report.classes[0].bytes, 2);
        assert_eq!(report.classes[4].bytes, 3);
        assert_eq!((report.classes[5].tokens, report.classes[5].bytes), (1, 0));
        assert!(report.classes[5].bits_per_byte().is_nan());
        let md = render_markdown("x", &report);
        let line =
            "|\n\nBits per byte (all): **0.951**, over 5 bytes of text, 1.67 bytes a token.\n";
        assert!(md.ends_with(line), "{md}");
        let tsv = render_tsv(&[("x".to_string(), report)]);
        assert_eq!(tsv.lines().nth(1), Some("x\tall\t3\t1.098612\t0.333333\t5"));
    }
}
