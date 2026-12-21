// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "eval.rs"
// ============================================================================
//! The compile-rate measurement: the model writes the body of each task several times, each
//! body is judged, and the verdicts are counted.
//!
//! A sample is **closed** if the braces of the function closed within the token limit (the
//! model stops writing there), **parsed** if `rustc` found no syntax error in it, **compiled**
//! if `rustc` accepted it, and **passed** if the unit test of its task passed. Each count is
//! over all the samples, so a sample that did not close counts as failing every later step.

use crate::judge::{Judge, Judgement};
#[cfg(test)]
use crate::scan::close_of;
use crate::scan::Scanner;
use crate::tasks::Task;
use midman_runtime::{Finish, LoadedModel, Request};
use midman_tools::json::Value;

/// How the model writes, and how many times.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// Bodies written for each task.
    pub samples: usize,
    /// The most new tokens for a body.
    pub max_new: usize,
    /// Sampling temperature.
    pub temperature: f32,
    /// Sampling: only the top-k tokens.
    pub top_k: usize,
    /// Sampling: only the top-p share of probability.
    pub top_p: f32,
    /// The first seed; sample `k` of task `t` uses `seed + 1000 t + k`.
    pub seed: u64,
    /// Never let the model end the text (see `Request::no_end`): it writes until the function
    /// closes or the limit, so a model that stops early is asked what it writes when it cannot.
    pub no_end: bool,
}

impl Default for Settings {
    fn default() -> Settings {
        Settings {
            samples: 4,
            max_new: 160,
            temperature: 0.8,
            top_k: 40,
            top_p: 0.95,
            seed: 1,
            no_end: false,
        }
    }
}

/// The seed of sample `sample` of task number `task`.
pub fn seed_of(base: u64, task: usize, sample: usize) -> u64 {
    base.wrapping_add(task as u64 * 1000 + sample as u64)
}

/// One body the model wrote and what was found out about it.
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    /// The task's name.
    pub task: &'static str,
    /// The sample number within the task, from 0.
    pub index: usize,
    /// The seed it was written with.
    pub seed: u64,
    /// New tokens written.
    pub new_tokens: usize,
    /// Whether the function's braces closed within the limit.
    pub closed: bool,
    /// How the writing stopped: `closed` (the function closed and the writing was stopped
    /// there), or why the model stopped without closing it: `end_of_text` (it ended the text),
    /// `max_tokens` (the limit) or `context_full` (the window).
    pub finish: &'static str,
    /// The verdicts (all failing, with a first error saying why, if it did not close).
    pub judgement: Judgement,
    /// The body, up to the closing brace if it closed.
    pub body: String,
}

/// Has the model write the rest of the task's function. Stops writing at the brace that closes
/// it. Returns the body, whether it closed, the number of new tokens and why the model stopped.
///
/// # Errors
///
/// Returns an error if the model cannot write with these settings.
pub fn write_body(
    model: &LoadedModel,
    task: &Task,
    request: &Request,
) -> Result<(String, bool, usize, Finish), String> {
    debug_assert_eq!(request.prompt, task.prompt);
    let mut scanner = Scanner::new(1);
    let mut body = String::new();
    let output = model
        .generate(request, |piece| take_piece(&mut scanner, &mut body, piece))
        .map_err(|e| e.to_string())?;
    Ok((body, scanner.closed(), output.new_tokens, output.finish))
}

/// How a sample stopped, for the reports: `closed` if the function closed (and the writing was
/// stopped there), otherwise why the model stopped.
fn finish_name(closed: bool, stopped: Finish) -> &'static str {
    if closed {
        "closed"
    } else {
        stopped.as_str()
    }
}

/// Adds a piece of the model's text to the body, up to the brace that closes the function.
/// Returns whether the model should go on writing: false once the function has closed.
fn take_piece(scanner: &mut Scanner, body: &mut String, piece: &str) -> bool {
    if scanner.closed() {
        return false;
    }
    match scanner.feed(piece) {
        Some(at) => {
            body.push_str(&piece[..at]);
            false
        }
        None => {
            body.push_str(piece);
            true
        }
    }
}

/// The verdicts for a body: judged if it closed, otherwise every one failing.
///
/// # Errors
///
/// Returns an error if the sandbox cannot run `rustc`.
pub fn judge_body(
    judge: &Judge,
    task: &Task,
    body: &str,
    closed: bool,
    new_tokens: usize,
) -> Result<Judgement, String> {
    if !closed {
        return Ok(Judgement {
            first_error: format!("the braces did not close within {new_tokens} new tokens"),
            ..Judgement::default()
        });
    }
    judge.judge(&task.source(body), task.test)
}

/// Runs the whole measurement over `tasks`. `progress` is called with each sample as it is
/// done.
///
/// # Errors
///
/// Returns an error if the model cannot write or the sandbox cannot run `rustc`.
pub fn evaluate(
    model: &LoadedModel,
    judge: &Judge,
    settings: &Settings,
    tasks: &[Task],
    progress: &mut dyn FnMut(&Sample),
) -> Result<Vec<Sample>, String> {
    let mut samples = Vec::new();
    for (number, task) in tasks.iter().enumerate() {
        for index in 0..settings.samples {
            let seed = seed_of(settings.seed, number, index);
            let request = Request {
                prompt: task.prompt.to_string(),
                max_new: settings.max_new,
                temperature: settings.temperature,
                top_k: settings.top_k,
                top_p: settings.top_p,
                seed,
                no_end: settings.no_end,
                ..Request::default()
            };
            let (body, closed, new_tokens, stopped) = write_body(model, task, &request)?;
            let finish = finish_name(closed, stopped);
            let judgement = judge_body(judge, task, &body, closed, new_tokens)?;
            let sample = Sample {
                task: task.name,
                index,
                seed,
                new_tokens,
                closed,
                finish,
                judgement,
                body,
            };
            progress(&sample);
            samples.push(sample);
        }
    }
    Ok(samples)
}

/// Counts over some samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rates {
    /// Samples.
    pub n: usize,
    /// Samples whose braces closed.
    pub closed: usize,
    /// Samples with no syntax error.
    pub parsed: usize,
    /// Samples `rustc` accepted.
    pub compiled: usize,
    /// Samples whose unit test passed.
    pub passed: usize,
}

impl Rates {
    pub(crate) fn add(&mut self, sample: &Sample) {
        self.n += 1;
        self.closed += usize::from(sample.closed);
        self.parsed += usize::from(sample.judgement.parsed);
        self.compiled += usize::from(sample.judgement.compiled);
        self.passed += usize::from(sample.judgement.passed == Some(true));
    }
}

/// The counts of a measurement.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    /// All the samples.
    pub total: Rates,
    /// The samples of each task, in the order of the tasks.
    pub per_task: Vec<(String, Rates)>,
    /// Whether unit tests were run (so whether `passed` means anything).
    pub tests_run: bool,
    /// How many closed samples `rustc` found a syntax error in.
    pub syntax_errors: usize,
    /// Samples that did not close because the model ended the text first.
    pub ended_early: usize,
    /// Samples that did not close within the token limit.
    pub hit_limit: usize,
    /// Samples that did not close before the window was full.
    pub window_full: usize,
    /// The error codes of samples that parsed but did not compile, most frequent first (then by
    /// code), with how many samples gave each.
    pub error_codes: Vec<(String, usize)>,
    /// The mean number of new tokens in a sample.
    pub mean_new_tokens: f64,
}

/// Counts the samples.
pub fn summarize(samples: &[Sample], tests_run: bool) -> Summary {
    let mut total = Rates::default();
    let mut per_task: Vec<(String, Rates)> = Vec::new();
    let mut codes: Vec<(String, usize)> = Vec::new();
    let mut syntax_errors = 0;
    let (mut ended_early, mut hit_limit, mut window_full) = (0, 0, 0);
    let mut tokens = 0usize;
    for sample in samples {
        total.add(sample);
        tokens += sample.new_tokens;
        match per_task.iter_mut().find(|(name, _)| name == sample.task) {
            Some((_, rates)) => rates.add(sample),
            None => {
                let mut rates = Rates::default();
                rates.add(sample);
                per_task.push((sample.task.to_string(), rates));
            }
        }
        if sample.closed && !sample.judgement.parsed {
            syntax_errors += 1;
        }
        if !sample.closed {
            match sample.finish {
                "end_of_text" => ended_early += 1,
                "max_tokens" => hit_limit += 1,
                "context_full" => window_full += 1,
                _ => {}
            }
        }
        if sample.judgement.parsed && !sample.judgement.compiled {
            for code in &sample.judgement.codes {
                match codes.iter_mut().find(|(c, _)| c == code) {
                    Some((_, count)) => *count += 1,
                    None => codes.push((code.clone(), 1)),
                }
            }
        }
    }
    codes.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mean_new_tokens =
        if samples.is_empty() { 0.0 } else { tokens as f64 / samples.len() as f64 };
    Summary {
        total,
        per_task,
        tests_run,
        syntax_errors,
        ended_early,
        hit_limit,
        window_full,
        error_codes: codes,
        mean_new_tokens,
    }
}

pub(crate) fn percent(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        100.0 * part as f64 / whole as f64
    }
}

fn line(label: &str, part: usize, whole: usize, note: &str) -> String {
    format!("{label:<9}{part:>5}  {:>5.1}%  {note}\n", percent(part, whole))
}

/// The summary as text for a person.
pub fn render_text(summary: &Summary, settings: &Settings) -> String {
    let t = &summary.total;
    let mut out = format!(
        "samples {} ({} tasks x {}), {} new tokens at most, mean {:.1}{}\n",
        t.n,
        summary.per_task.len(),
        settings.samples,
        settings.max_new,
        summary.mean_new_tokens,
        if settings.no_end { ", end of text not allowed" } else { "" }
    );
    out.push_str(&line("closed", t.closed, t.n, "the function's braces closed within the limit"));
    out.push_str(&line("parsed", t.parsed, t.n, "rustc found no syntax error"));
    out.push_str(&line("compiled", t.compiled, t.n, "rustc accepted it"));
    let note = if summary.tests_run {
        "the unit test passed"
    } else {
        "tests were not run (the plain backend does not run them)"
    };
    out.push_str(&line("passed", t.passed, t.n, note));
    out.push_str(&format!(
        "\nnot closed: {} ended the text early, {} hit the token limit, {} filled the window\n",
        summary.ended_early, summary.hit_limit, summary.window_full
    ));
    out.push_str(&format!(
        "syntax errors in {} of {} closed samples\n",
        summary.syntax_errors, t.closed
    ));
    if summary.error_codes.is_empty() {
        out.push_str("error codes of samples that parsed but did not compile: none\n");
    } else {
        let codes: Vec<String> =
            summary.error_codes.iter().take(8).map(|(c, n)| format!("{c} x{n}")).collect();
        out.push_str(&format!(
            "error codes of samples that parsed but did not compile: {}\n",
            codes.join(", ")
        ));
    }
    out.push_str("\ntask            n  closed  parsed  compiled  passed\n");
    for (name, r) in &summary.per_task {
        out.push_str(&format!(
            "{name:<14}{:>3}{:>8}{:>8}{:>10}{:>8}\n",
            r.n, r.closed, r.parsed, r.compiled, r.passed
        ));
    }
    out
}

/// The summary as a Markdown table, for a job summary.
pub fn render_markdown(summary: &Summary, settings: &Settings) -> String {
    let t = &summary.total;
    let mut out = format!(
        "{} samples ({} tasks x {}), at most {} new tokens each (mean {:.1}){}.\n\n| | samples | share |\n|---|---|---|\n",
        t.n,
        summary.per_task.len(),
        settings.samples,
        settings.max_new,
        summary.mean_new_tokens,
        if settings.no_end { "; the model was not allowed to end the text" } else { "" }
    );
    for (label, part) in
        [("closed", t.closed), ("parsed", t.parsed), ("compiled", t.compiled), ("passed", t.passed)]
    {
        out.push_str(&format!("| {label} | {part} | {:.1}% |\n", percent(part, t.n)));
    }
    if !summary.tests_run {
        out.push_str("\nTests were not run (the plain backend does not run them), so `passed` is 0 by construction.\n");
    }
    out.push_str(&format!(
        "\nNot closed: {} ended the text early, {} hit the token limit, {} filled the window.",
        summary.ended_early, summary.hit_limit, summary.window_full
    ));
    out.push_str(&format!(
        " Syntax errors in {} of {} closed samples.",
        summary.syntax_errors, t.closed
    ));
    if !summary.error_codes.is_empty() {
        let codes: Vec<String> =
            summary.error_codes.iter().take(8).map(|(c, n)| format!("`{c}` x{n}")).collect();
        out.push_str(&format!(
            " Error codes of samples that parsed but did not compile: {}.",
            codes.join(", ")
        ));
    }
    out.push_str(
        "\n\n| task | n | closed | parsed | compiled | passed |\n|---|---|---|---|---|---|\n",
    );
    for (name, r) in &summary.per_task {
        out.push_str(&format!(
            "| {name} | {} | {} | {} | {} | {} |\n",
            r.n, r.closed, r.parsed, r.compiled, r.passed
        ));
    }
    out
}

/// The longest body written to a TSV line.
const TSV_BODY_LIMIT: usize = 400;

fn tsv_text(text: &str, limit: usize) -> String {
    let mut out = String::new();
    for c in text.chars().take(limit) {
        match c {
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            other => out.push(other),
        }
    }
    out
}

/// Every sample on one line of a tab-separated table, with the body escaped and cut short.
pub fn render_tsv(samples: &[Sample]) -> String {
    let mut out = String::from(
        "task\tsample\tseed\tnew_tokens\tfinish\tclosed\tparsed\tcompiled\tpassed\tfirst_error\tbody\n",
    );
    for s in samples {
        let passed = match s.judgement.passed {
            Some(true) => "true",
            Some(false) => "false",
            None => "-",
        };
        out.push_str(&format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            s.task,
            s.index,
            s.seed,
            s.new_tokens,
            s.finish,
            s.closed,
            s.judgement.parsed,
            s.judgement.compiled,
            passed,
            tsv_text(&s.judgement.first_error, 200),
            tsv_text(&s.body, TSV_BODY_LIMIT)
        ));
    }
    out
}

fn int(n: usize) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

pub(crate) fn rates_json(r: &Rates) -> Vec<(String, Value)> {
    vec![
        ("samples".to_string(), int(r.n)),
        ("closed".to_string(), int(r.closed)),
        ("parsed".to_string(), int(r.parsed)),
        ("compiled".to_string(), int(r.compiled)),
        ("passed".to_string(), int(r.passed)),
        ("closed_rate".to_string(), Value::Float(percent(r.closed, r.n) / 100.0)),
        ("parsed_rate".to_string(), Value::Float(percent(r.parsed, r.n) / 100.0)),
        ("compiled_rate".to_string(), Value::Float(percent(r.compiled, r.n) / 100.0)),
        ("passed_rate".to_string(), Value::Float(percent(r.passed, r.n) / 100.0)),
    ]
}

/// The summary and the verdicts of every sample as a JSON value (the bodies are not in it: they
/// are in the table).
pub fn to_value(summary: &Summary, samples: &[Sample]) -> Value {
    let mut members = rates_json(&summary.total);
    members.push(("tests_run".to_string(), Value::Bool(summary.tests_run)));
    members.push(("syntax_errors".to_string(), int(summary.syntax_errors)));
    members.push(("ended_early".to_string(), int(summary.ended_early)));
    members.push(("hit_limit".to_string(), int(summary.hit_limit)));
    members.push(("window_full".to_string(), int(summary.window_full)));
    members.push(("mean_new_tokens".to_string(), Value::Float(summary.mean_new_tokens)));
    members.push((
        "error_codes".to_string(),
        Value::Array(
            summary
                .error_codes
                .iter()
                .map(|(code, count)| {
                    Value::Object(vec![
                        ("code".to_string(), Value::String(code.clone())),
                        ("samples".to_string(), int(*count)),
                    ])
                })
                .collect(),
        ),
    ));
    members.push((
        "tasks".to_string(),
        Value::Array(
            summary
                .per_task
                .iter()
                .map(|(name, r)| {
                    let mut m = vec![("task".to_string(), Value::String(name.clone()))];
                    m.extend(rates_json(r));
                    Value::Object(m)
                })
                .collect(),
        ),
    ));
    members.push((
        "results".to_string(),
        Value::Array(
            samples
                .iter()
                .map(|s| {
                    Value::Object(vec![
                        ("task".to_string(), Value::String(s.task.to_string())),
                        ("sample".to_string(), int(s.index)),
                        ("seed".to_string(), Value::Int(i64::try_from(s.seed).unwrap_or(i64::MAX))),
                        ("new_tokens".to_string(), int(s.new_tokens)),
                        ("closed".to_string(), Value::Bool(s.closed)),
                        ("finish".to_string(), Value::String(s.finish.to_string())),
                        ("parsed".to_string(), Value::Bool(s.judgement.parsed)),
                        ("compiled".to_string(), Value::Bool(s.judgement.compiled)),
                        ("passed".to_string(), s.judgement.passed.map_or(Value::Null, Value::Bool)),
                        ("first_error".to_string(), Value::String(s.judgement.first_error.clone())),
                    ])
                })
                .collect(),
        ),
    ));
    Value::Object(members)
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_tools::json::parse;

    /// A sample with these verdicts: (parsed, compiled, passed).
    fn sample(
        task: &'static str,
        index: usize,
        closed: bool,
        verdict: (bool, bool, Option<bool>),
        codes: &[&str],
        tokens: usize,
    ) -> Sample {
        let (parsed, compiled, passed) = verdict;
        Sample {
            task,
            index,
            seed: 1,
            new_tokens: tokens,
            closed,
            finish: if closed { "closed" } else { "end_of_text" },
            judgement: Judgement {
                parsed,
                compiled,
                passed,
                codes: codes.iter().map(|c| (*c).to_string()).collect(),
                first_error: if compiled { String::new() } else { "an error".to_string() },
            },
            body: "a + b\n}\n".to_string(),
        }
    }

    fn mixed() -> Vec<Sample> {
        vec![
            sample("add", 0, true, (true, true, Some(true)), &[], 10),
            sample("add", 1, true, (true, true, Some(false)), &[], 20),
            sample("add", 2, true, (true, false, None), &["E0425", "E0308"], 30),
            sample("add", 3, true, (false, false, None), &[], 40),
            sample("max_of", 0, false, (false, false, None), &[], 160),
            sample("max_of", 1, true, (true, false, None), &["E0425"], 50),
        ]
    }

    #[test]
    fn the_body_stops_at_the_closing_brace_and_the_model_is_told_to_stop() {
        let mut scanner = Scanner::new(1);
        let mut body = String::new();
        assert!(take_piece(&mut scanner, &mut body, "a + "));
        assert!(take_piece(&mut scanner, &mut body, "if x { 1 } else { \"}\" }"));
        assert!(!scanner.closed());
        // The brace is in the middle of a piece: what follows it is not kept.
        assert!(!take_piece(&mut scanner, &mut body, "\n}\nfn extra() {}"));
        assert!(scanner.closed());
        assert_eq!(body, "a + if x { 1 } else { \"}\" }\n}");
        // Anything the model still writes after it is ignored.
        assert!(!take_piece(&mut scanner, &mut body, "more"));
        assert_eq!(body, "a + if x { 1 } else { \"}\" }\n}");
        assert_eq!(close_of(&body, 1), Some(body.len()));
    }

    #[test]
    fn a_closing_brace_in_a_multibyte_piece_is_cut_on_a_character_boundary() {
        let mut scanner = Scanner::new(1);
        let mut body = String::new();
        assert!(!take_piece(&mut scanner, &mut body, "é}é"));
        assert_eq!(body, "é}");
    }

    #[test]
    fn the_seeds_differ_by_task_and_sample_and_are_reproducible() {
        assert_eq!(seed_of(1, 0, 0), 1);
        assert_eq!(seed_of(1, 0, 3), 4);
        assert_eq!(seed_of(1, 2, 0), 2001);
        assert_eq!(seed_of(7, 1, 2), 1009);
        assert_eq!(seed_of(u64::MAX, 0, 1), 0);
    }

    #[test]
    fn the_counts_are_over_all_samples_and_per_task() {
        let summary = summarize(&mixed(), true);
        assert_eq!(summary.total, Rates { n: 6, closed: 5, parsed: 4, compiled: 2, passed: 1 });
        assert_eq!(summary.per_task.len(), 2);
        assert_eq!(
            summary.per_task[0],
            ("add".to_string(), Rates { n: 4, closed: 4, parsed: 3, compiled: 2, passed: 1 })
        );
        assert_eq!(
            summary.per_task[1],
            ("max_of".to_string(), Rates { n: 2, closed: 1, parsed: 1, compiled: 0, passed: 0 })
        );
        // One closed sample had a syntax error; the one that did not close is not counted.
        assert_eq!(summary.syntax_errors, 1);
        assert!((summary.mean_new_tokens - 51.666_666).abs() < 1e-3);
        assert!(summary.tests_run);
    }

    #[test]
    fn error_codes_count_samples_that_parsed_and_failed_most_frequent_first() {
        let summary = summarize(&mixed(), true);
        assert_eq!(summary.error_codes, vec![("E0425".to_string(), 2), ("E0308".to_string(), 1)]);
        // A sample that did not parse gives no codes to the count, even if it has some.
        let mut odd = mixed();
        odd.push(sample("add", 9, true, (false, false, None), &["E0599"], 5));
        assert_eq!(summarize(&odd, true).error_codes.len(), 2);
    }

    #[test]
    fn no_samples_give_zeros_and_no_division() {
        let summary = summarize(&[], false);
        assert_eq!(summary.total, Rates::default());
        assert_eq!(summary.mean_new_tokens, 0.0);
        let text = render_text(&summary, &Settings::default());
        assert!(text.contains("samples 0"), "{text}");
        assert!(text.contains("0.0%"));
    }

    #[test]
    fn the_text_report_has_the_counts_the_codes_and_a_row_for_each_task() {
        let text = render_text(&summarize(&mixed(), true), &Settings::default());
        let row = |start: &str| -> Vec<String> {
            let line = text
                .lines()
                .find(|l| l.starts_with(start))
                .unwrap_or_else(|| panic!("no line {start}: {text}"));
            line.split_whitespace().map(str::to_string).collect()
        };
        assert!(text.contains("samples 6 (2 tasks x 4), 160 new tokens at most"), "{text}");
        assert_eq!(row("closed")[..3], ["closed", "5", "83.3%"]);
        assert_eq!(row("parsed")[..3], ["parsed", "4", "66.7%"]);
        assert_eq!(row("compiled")[..3], ["compiled", "2", "33.3%"]);
        assert_eq!(row("passed")[..3], ["passed", "1", "16.7%"]);
        assert!(text.contains("the unit test passed"), "{text}");
        assert!(text.contains("syntax errors in 1 of 5 closed samples"), "{text}");
        assert!(text.contains("E0425 x2, E0308 x1"), "{text}");
        assert_eq!(row("add"), ["add", "4", "4", "3", "2", "1"]);
        assert_eq!(row("max_of"), ["max_of", "2", "1", "1", "0", "0"]);
        let plain = render_text(&summarize(&mixed(), false), &Settings::default());
        assert!(plain.contains("tests were not run"), "{plain}");
    }

    #[test]
    fn the_markdown_report_has_the_tables() {
        let md = render_markdown(&summarize(&mixed(), true), &Settings::default());
        assert!(md.contains("| compiled | 2 | 33.3% |"), "{md}");
        assert!(md.contains("| add | 4 | 4 | 3 | 2 | 1 |"), "{md}");
        assert!(md.contains("`E0425` x2"), "{md}");
        assert!(!md.contains("Tests were not run"));
        assert!(render_markdown(&summarize(&mixed(), false), &Settings::default())
            .contains("Tests were not run"));
    }

    #[test]
    fn the_table_has_a_line_for_each_sample_with_the_body_escaped_and_cut() {
        let mut samples = mixed();
        samples[0].body = format!("x\ty\n{}", "z".repeat(1000));
        samples[0].judgement.first_error = "tab\there".to_string();
        let tsv = render_tsv(&samples);
        let lines: Vec<&str> = tsv.lines().collect();
        assert_eq!(lines.len(), 7);
        assert_eq!(lines[0].split('\t').count(), 11);
        assert_eq!(lines[0].split('\t').nth(4), Some("finish"));
        for l in &lines {
            assert_eq!(l.split('\t').count(), 11, "{l}");
        }
        let first: Vec<&str> = lines[1].split('\t').collect();
        assert_eq!(&first[..9], ["add", "0", "1", "10", "closed", "true", "true", "true", "true"]);
        assert_eq!(first[9], "tab\\there");
        assert!(first[10].starts_with("x\\ty\\nzzz"));
        // The first 400 characters are kept, and the tab and the line break in them take two each.
        assert_eq!(first[10].chars().count(), 402);
        assert_eq!(lines[3].split('\t').nth(8), Some("-"));
        assert_eq!(lines[2].split('\t').nth(8), Some("false"));
        // A sample that did not close says how it stopped.
        assert_eq!(lines[5].split('\t').nth(4), Some("end_of_text"));
    }

    /// A sample that did not close, stopped the way `finish` says.
    fn unclosed(finish: &'static str, index: usize) -> Sample {
        let mut s = sample("add", index, false, (false, false, None), &[], 160);
        s.finish = finish;
        s
    }

    #[test]
    fn samples_that_did_not_close_are_counted_by_how_they_stopped() {
        let mut samples = mixed();
        // `mixed` has one that ended the text early; add two more, a limit and a full window.
        samples.push(unclosed("end_of_text", 7));
        samples.push(unclosed("max_tokens", 8));
        samples.push(unclosed("max_tokens", 9));
        samples.push(unclosed("max_tokens", 10));
        samples.push(unclosed("context_full", 11));
        let summary = summarize(&samples, true);
        assert_eq!((summary.ended_early, summary.hit_limit, summary.window_full), (2, 3, 1));
        // A sample that closed is not counted whatever its finish says.
        let mut closed = mixed();
        closed[0].finish = "end_of_text";
        assert_eq!(summarize(&closed, true).ended_early, 1);
        // Counts add up: closed plus the three ways of not closing is every sample.
        let t = summary.total;
        assert_eq!(t.closed + summary.ended_early + summary.hit_limit + summary.window_full, t.n);
        let text = render_text(&summary, &Settings::default());
        assert!(
            text.contains(
                "not closed: 2 ended the text early, 3 hit the token limit, 1 filled the window"
            ),
            "{text}"
        );
        let md = render_markdown(&summary, &Settings::default());
        assert!(
            md.contains(
                "Not closed: 2 ended the text early, 3 hit the token limit, 1 filled the window."
            ),
            "{md}"
        );
        let json = parse(&midman_tools::json::to_json(&to_value(&summary, &samples))).unwrap();
        assert_eq!(json.get("ended_early").and_then(Value::as_i64), Some(2));
        assert_eq!(json.get("hit_limit").and_then(Value::as_i64), Some(3));
        assert_eq!(json.get("window_full").and_then(Value::as_i64), Some(1));
        let results = json.get("results").and_then(Value::as_array).unwrap();
        assert_eq!(results[0].get("finish").and_then(Value::as_str), Some("closed"));
        assert_eq!(results[6].get("finish").and_then(Value::as_str), Some("end_of_text"));
        assert_eq!(results[8].get("finish").and_then(Value::as_str), Some("max_tokens"));
    }

    #[test]
    fn a_closed_sample_is_closed_whatever_stopped_the_model_and_others_say_why() {
        for stopped in [Finish::Stopped, Finish::EndOfText, Finish::MaxTokens, Finish::ContextFull]
        {
            assert_eq!(finish_name(true, stopped), "closed");
        }
        assert_eq!(finish_name(false, Finish::EndOfText), "end_of_text");
        assert_eq!(finish_name(false, Finish::MaxTokens), "max_tokens");
        assert_eq!(finish_name(false, Finish::ContextFull), "context_full");
        assert_eq!(finish_name(false, Finish::Stopped), "stopped");
    }

    #[test]
    fn the_reports_say_when_the_end_of_text_was_not_allowed() {
        let summary = summarize(&mixed(), true);
        let held = Settings { no_end: true, ..Settings::default() };
        assert!(render_text(&summary, &held).contains(", end of text not allowed"));
        assert!(!render_text(&summary, &Settings::default()).contains("not allowed"));
        assert!(render_markdown(&summary, &held).contains("not allowed to end the text"));
        assert!(!render_markdown(&summary, &Settings::default()).contains("not allowed"));
    }

    #[test]
    fn the_json_says_whether_tests_were_run() {
        let samples = mixed();
        for run in [true, false] {
            let text = midman_tools::json::to_json(&to_value(&summarize(&samples, run), &samples));
            assert_eq!(parse(&text).unwrap().get("tests_run").and_then(Value::as_bool), Some(run));
        }
    }

    #[test]
    fn the_json_value_round_trips_and_holds_the_counts_and_every_sample() {
        let summary = summarize(&mixed(), true);
        let samples = mixed();
        let text = midman_tools::json::to_json(&to_value(&summary, &samples));
        let value = parse(&text).unwrap();
        assert_eq!(value.get("samples").and_then(Value::as_i64), Some(6));
        assert_eq!(value.get("compiled").and_then(Value::as_i64), Some(2));
        assert_eq!(value.get("tests_run").and_then(Value::as_bool), Some(true));
        assert!(
            (value.get("compiled_rate").and_then(Value::as_f64).unwrap() - 1.0 / 3.0).abs() < 1e-9
        );
        assert_eq!(value.get("tasks").and_then(Value::as_array).unwrap().len(), 2);
        assert_eq!(value.get("error_codes").and_then(Value::as_array).unwrap().len(), 2);
        let results = value.get("results").and_then(Value::as_array).unwrap();
        assert_eq!(results.len(), 6);
        assert_eq!(results[2].get("passed"), Some(&Value::Null));
        assert_eq!(results[1].get("passed").and_then(Value::as_bool), Some(false));
        assert_eq!(results[0].get("task").and_then(Value::as_str), Some("add"));
    }
}
