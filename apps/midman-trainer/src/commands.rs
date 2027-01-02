// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "commands.rs"
// ============================================================================
//! The commands, each writing to the streams it is given.

use crate::args::{parse, Command, Flags};
use crate::error::TrainerError;
use crate::eval::{
    evaluate, render_markdown, render_text, render_tsv, summarize, to_value, Sample, Settings,
};
use crate::judge::{self_check_tasks, Judge};
use crate::requests::{by_style, render_styles_markdown, render_styles_text, styles_value, Suite};
use crate::synth::{generate, write_chats, write_docs, Config, Doc};
use crate::verify::{select, verify};
use midman_runtime::LoadedModel;
use midman_sandbox::Backend;
use midman_tools::json::{to_json, Value};
use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

/// The version of the JSON reports' shape.
const SCHEMA: i64 = 1;

/// Seconds a command in the sandbox may take, unless `--timeout` says otherwise.
const DEFAULT_TIMEOUT: u64 = 30;

/// Runs the command line (without the program name) and returns the exit code.
///
/// Text goes to `out` (or with `--json` one JSON document on one line); progress and errors go
/// to `err`.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let json_asked = args.iter().any(|a| a == "--json");
    let parsed = match parse(args) {
        Ok(parsed) => parsed,
        Err(e) => return fail("trainer", json_asked, &e, out, err),
    };
    let result = match parsed.command {
        Command::Help => help(parsed.json, out).map(|()| 0),
        Command::Version => version(parsed.json, out).map(|()| 0),
        Command::CompileRate => compile_rate(&parsed.flags, parsed.json, out, err),
        Command::Synth => synth(&parsed.flags, parsed.json, out, err),
    };
    match result {
        Ok(code) => code,
        Err(e) => fail(parsed.command.name(), parsed.json, &e, out, err),
    }
}

fn fail(
    command: &str,
    json: bool,
    error: &TrainerError,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    if json {
        let report = Value::Object(vec![
            ("schema".to_string(), Value::Int(SCHEMA)),
            ("command".to_string(), text(command)),
            ("ok".to_string(), Value::Bool(false)),
            (
                "error".to_string(),
                Value::Object(vec![
                    ("kind".to_string(), text(error.kind.name())),
                    ("message".to_string(), text(&error.message)),
                ]),
            ),
        ]);
        let _ = writeln!(out, "{}", to_json(&report));
    } else {
        let _ = writeln!(err, "midman-trainer {command}: {}", error.message);
    }
    error.kind.code()
}

fn text(s: &str) -> Value {
    Value::String(s.to_string())
}

fn int(n: usize) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

/// A report: the three fields every report starts with, then the command's own.
fn report(command: &str, ok: bool, fields: Vec<(String, Value)>) -> Value {
    let mut members = vec![
        ("schema".to_string(), Value::Int(SCHEMA)),
        ("command".to_string(), text(command)),
        ("ok".to_string(), Value::Bool(ok)),
    ];
    members.extend(fields);
    Value::Object(members)
}

fn emit(out: &mut dyn Write, value: &Value) -> Result<(), TrainerError> {
    writeln!(out, "{}", to_json(value)).map_err(write_error)
}

fn write_error(e: std::io::Error) -> TrainerError {
    TrainerError::failed(format!("cannot write the output: {e}"))
}

fn help(json: bool, out: &mut dyn Write) -> Result<(), TrainerError> {
    if json {
        let commands = Value::Array(
            [
                (
                    "compile-rate",
                    "how much of the Rust a model writes parses, compiles and passes its tests",
                ),
                (
                    "synth",
                    "make the in-house training corpus (short correct Rust) and check it by compiling it",
                ),
                ("help", "list the commands"),
                ("version", "print the version"),
            ]
            .iter()
            .map(|(name, what)| {
                Value::Object(vec![
                    ("name".to_string(), text(name)),
                    ("does".to_string(), text(what)),
                ])
            })
            .collect(),
        );
        return emit(out, &report("help", true, vec![("commands".to_string(), commands)]));
    }
    let mut page =
        String::from("midman-trainer: tools for the training side of MidMan\n\nCommands:\n");
    page.push_str("  compile-rate   have a model write short Rust functions and count how many parse, compile and pass\n");
    page.push_str(
        "                 their unit tests (the code is compiled and run in a sandbox)\n",
    );
    page.push_str("  synth          make the in-house training corpus: short Rust functions written by a program from\n");
    page.push_str("                 templates, compiled and run to show they are correct\n");
    page.push_str("  help           this page\n  version        print the version\n\n");
    page.push_str("compile-rate flags:\n");
    page.push_str(
        "  --weights FILE        weights.safetensors of a Train run (needed unless --self-check)\n",
    );
    page.push_str(
        "  --tokenizer FILE      tokenizer.txt of the same run (needed unless --self-check)\n",
    );
    page.push_str(
        "  --preset NAME         the model's shape, if it cannot be worked out from the weights\n",
    );
    page.push_str(
        "  --samples N           bodies written for each of the tasks (default 4, at most 999)\n",
    );
    page.push_str("  --max-new N           new tokens at most for a body (default 160)\n");
    page.push_str("  --temperature X --top-k N --top-p X   sampling (defaults 0.8, 40, 0.95; temperature 0 is greedy)\n");
    page.push_str("  --seed N              first seed (default 1); sample k of task t uses seed + 1000 t + k\n");
    page.push_str("  --backend NAME        bubblewrap (default: also runs the unit tests) or plain (compile only; the\n");
    page.push_str("                        plain backend is not an isolation boundary, so it never runs the model's code)\n");
    page.push_str("  --rustc FILE          the rustc to use (default: the one on the path)\n");
    page.push_str("  --timeout SECONDS     for each compile or test run (default 30)\n");
    page.push_str(
        "  --tsv FILE            write every sample, with its body, as a tab-separated table\n",
    );
    page.push_str("  --markdown FILE       write the summary as Markdown\n");
    page.push_str("  --suite NAME          tasks (default: 12 functions, one phrasing each) or requests (24 functions, each asked\n");
    page.push_str("                        seven ways: plain, doc, ask, example, and with the function called solve: neutral,\n");
    page.push_str(
        "                        neutral-ask, blind; the report adds a table for each phrasing)\n",
    );
    page.push_str("  --no-end              never let the model end the text: it writes until the function closes or the limit,\n");
    page.push_str("                        to tell a model that cannot write a function from one that stops too early\n");
    page.push_str("  --self-check          do not use a model: check the checking (reference bodies must pass, bad ones fail)\n");
    page.push_str("  --json                one JSON document on one line instead of text\n\n");
    page.push_str("synth flags:\n");
    page.push_str("  --out DIR             where to write train/, held-in/, held-out/ and the lists train.txt, held-in.txt, held-out.txt\n");
    page.push_str(
        "  --mb X                about this many megabytes of training text (default 10)\n",
    );
    page.push_str("  --held-mb X           about this many megabytes in each of the two held-out sets (default 1)\n");
    page.push_str("  --seed N              the seed (default 1); the same seed and sizes give the same corpus\n");
    page.push_str("  --verify-percent N    compile and run this share of the files (default 5; 100 checks them all)\n");
    page.push_str("  --request-percent N   write this share of the functions as a request (Write a function that ...) or with an example\n");
    page.push_str("  --chat-percent N      also write conversations, this share of --mb (default 20; 0 for none)\n");
    page.push_str("                        line (For example, add(2, 3) returns 5.), half and half (default 40; 0 is the corpus without them)\n");
    page.push_str("  --max-failure-percent X   exit 1 if more than this share of the checked files fail (default 1)\n");
    page.push_str("  --rustc FILE          the rustc to use (default: the one on the path)\n");
    page.push_str("  --timeout SECONDS     for each compile or test run (default 300)\n\n");
    page.push_str("Exit codes: 0 done, 1 the thing asked failed, 2 usage error, 3 the environment is wrong.\n");
    out.write_all(page.as_bytes()).map_err(write_error)
}

fn version(json: bool, out: &mut dyn Write) -> Result<(), TrainerError> {
    let version = env!("CARGO_PKG_VERSION");
    if json {
        return emit(out, &report("version", true, vec![("version".to_string(), text(version))]));
    }
    writeln!(out, "midman-trainer {version}").map_err(write_error)
}

/// The settings of the measurement from the flags, checked.
fn settings_of(flags: &Flags) -> Result<Settings, TrainerError> {
    let defaults = Settings::default();
    let settings = Settings {
        samples: flags.samples.unwrap_or(defaults.samples),
        max_new: flags.max_new.unwrap_or(defaults.max_new),
        temperature: flags.temperature.unwrap_or(defaults.temperature),
        top_k: flags.top_k.unwrap_or(defaults.top_k),
        top_p: flags.top_p.unwrap_or(defaults.top_p),
        seed: flags.seed.unwrap_or(defaults.seed),
        no_end: flags.no_end,
    };
    if !(1..=999).contains(&settings.samples) {
        return Err(TrainerError::usage(format!(
            "--samples is {}, not from 1 to 999",
            settings.samples
        )));
    }
    if !(1..=1024).contains(&settings.max_new) {
        return Err(TrainerError::usage(format!(
            "--max-new is {}, not from 1 to 1024",
            settings.max_new
        )));
    }
    if !(settings.temperature.is_finite() && settings.temperature >= 0.0) {
        return Err(TrainerError::usage(format!(
            "--temperature is {}, not a number from 0 up (0 is greedy)",
            settings.temperature
        )));
    }
    if settings.top_k == 0 {
        return Err(TrainerError::usage("--top-k is 0, not at least 1"));
    }
    if !(settings.top_p > 0.0 && settings.top_p <= 1.0) {
        return Err(TrainerError::usage(format!(
            "--top-p is {}, not above 0 and at most 1",
            settings.top_p
        )));
    }
    Ok(settings)
}

fn read(path: &Path, what: &str) -> Result<Vec<u8>, TrainerError> {
    std::fs::read(path).map_err(|e| {
        TrainerError::environment(format!("cannot read the {what} {}: {e}", path.display()))
    })
}

fn load_model(flags: &Flags) -> Result<LoadedModel, TrainerError> {
    let weights = flags.weights.as_deref().ok_or_else(|| {
        TrainerError::usage("--weights is needed (or --self-check, which uses no model)")
    })?;
    let tokenizer = flags.tokenizer.as_deref().ok_or_else(|| {
        TrainerError::usage("--tokenizer is needed (or --self-check, which uses no model)")
    })?;
    let weights = read(weights, "weights")?;
    let tokenizer = String::from_utf8(read(tokenizer, "tokenizer")?)
        .map_err(|_| TrainerError::environment("the tokenizer file is not UTF-8 text"))?;
    LoadedModel::from_bytes(&weights, &tokenizer, flags.preset)
        .map_err(|e| TrainerError::failed(format!("cannot load the model: {e}")))
}

fn backend_name(backend: Backend) -> &'static str {
    match backend {
        Backend::Bubblewrap => "bubblewrap",
        Backend::Plain => "plain",
    }
}

fn compile_rate(
    flags: &Flags,
    json: bool,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<u8, TrainerError> {
    let settings = settings_of(flags)?;
    let timeout = flags.timeout.unwrap_or(DEFAULT_TIMEOUT);
    if !(1..=600).contains(&timeout) {
        return Err(TrainerError::usage(format!("--timeout is {timeout}, not from 1 to 600")));
    }
    let backend = flags.backend.unwrap_or(Backend::Bubblewrap);
    let suite = flags.suite.unwrap_or(Suite::Tasks);
    if flags.self_check {
        let judge = Judge::new(flags.rustc.as_deref(), backend, timeout)
            .map_err(TrainerError::environment)?;
        return self_check_command(&judge, suite, json, out);
    }
    // The files are read before the sandbox is made, so a wrong path is reported first.
    let model = load_model(flags)?;
    let judge =
        Judge::new(flags.rustc.as_deref(), backend, timeout).map_err(TrainerError::environment)?;
    let info = model.info();
    let mut done = 0usize;
    let mut progress = |sample: &Sample| {
        done += 1;
        if !json {
            let _ = writeln!(
                err,
                "{:>4} {} #{}: {} new tokens, closed {}, parsed {}, compiled {}, passed {}, finish {}",
                done,
                sample.task,
                sample.index,
                sample.new_tokens,
                sample.closed,
                sample.judgement.parsed,
                sample.judgement.compiled,
                sample.judgement.passed.map_or_else(|| "-".to_string(), |p| p.to_string()),
                sample.finish,
            );
        }
    };
    let samples = evaluate(&model, &judge, &settings, suite.tasks(), &mut progress)
        .map_err(TrainerError::failed)?;
    let summary = summarize(&samples, judge.runs_tests());
    if let Some(path) = &flags.tsv {
        std::fs::write(path, render_tsv(&samples)).map_err(|e| {
            TrainerError::environment(format!("cannot write {}: {e}", path.display()))
        })?;
    }
    if let Some(path) = &flags.markdown {
        let mut page = render_markdown(&summary, &settings);
        if suite == Suite::Requests {
            page.push_str(&render_styles_markdown(&by_style(&samples)));
        }
        std::fs::write(path, page).map_err(|e| {
            TrainerError::environment(format!("cannot write {}: {e}", path.display()))
        })?;
    }
    if json {
        let mut fields = vec![
            (
                "model".to_string(),
                Value::Object(vec![
                    ("preset".to_string(), text(info.preset.name())),
                    ("parameters".to_string(), int(info.parameters)),
                    ("vocab_size".to_string(), int(info.vocab_size)),
                    ("window".to_string(), int(info.window)),
                ]),
            ),
            ("backend".to_string(), text(backend_name(judge.backend()))),
            ("suite".to_string(), text(suite.name())),
            (
                "settings".to_string(),
                Value::Object(vec![
                    ("samples".to_string(), int(settings.samples)),
                    ("max_new".to_string(), int(settings.max_new)),
                    ("temperature".to_string(), Value::Float(f64::from(settings.temperature))),
                    ("top_k".to_string(), int(settings.top_k)),
                    ("top_p".to_string(), Value::Float(f64::from(settings.top_p))),
                    (
                        "seed".to_string(),
                        Value::Int(i64::try_from(settings.seed).unwrap_or(i64::MAX)),
                    ),
                    ("no_end".to_string(), Value::Bool(settings.no_end)),
                ]),
            ),
        ];
        if let Value::Object(members) = to_value(&summary, &samples) {
            fields.extend(members);
        }
        if suite == Suite::Requests {
            fields.push(("styles".to_string(), styles_value(&by_style(&samples))));
        }
        return emit(out, &report("compile-rate", true, fields)).map(|()| 0);
    }
    let header = format!(
        "{} ({} parameters), backend {}\n",
        info.preset.name(),
        info.parameters,
        backend_name(judge.backend())
    );
    out.write_all(header.as_bytes()).map_err(write_error)?;
    out.write_all(render_text(&summary, &settings).as_bytes()).map_err(write_error)?;
    if suite == Suite::Requests {
        out.write_all(render_styles_text(&by_style(&samples)).as_bytes()).map_err(write_error)?;
    }
    Ok(0)
}

/// Runs the self-check; the exit code is 1 if a check failed (the report is written first).
fn self_check_command(
    judge: &Judge,
    suite: Suite,
    json: bool,
    out: &mut dyn Write,
) -> Result<u8, TrainerError> {
    let checks = self_check_tasks(judge, suite.tasks()).map_err(TrainerError::environment)?;
    let failed = checks.iter().filter(|c| !c.ok).count();
    if json {
        let list = Value::Array(
            checks
                .iter()
                .map(|c| {
                    Value::Object(vec![
                        ("name".to_string(), text(&c.name)),
                        ("ok".to_string(), Value::Bool(c.ok)),
                        ("detail".to_string(), text(&c.detail)),
                    ])
                })
                .collect(),
        );
        let fields = vec![
            ("backend".to_string(), text(backend_name(judge.backend()))),
            ("suite".to_string(), text(suite.name())),
            ("tests_run".to_string(), Value::Bool(judge.runs_tests())),
            ("checks".to_string(), list),
            ("failed".to_string(), int(failed)),
        ];
        emit(out, &report("compile-rate", failed == 0, fields))?;
    } else {
        let mut page = String::new();
        for c in &checks {
            page.push_str(&format!(
                "{}  {}  ({})\n",
                if c.ok { "ok  " } else { "FAIL" },
                c.name,
                c.detail
            ));
        }
        page.push_str(&format!(
            "self-check on the {} backend: {} of {} checks passed{}\n",
            backend_name(judge.backend()),
            checks.len() - failed,
            checks.len(),
            if judge.runs_tests() { "" } else { " (tests are not run with this backend)" }
        ));
        out.write_all(page.as_bytes()).map_err(write_error)?;
    }
    Ok(u8::from(failed > 0))
}

/// Seconds a compile or a test run may take when the corpus is checked, unless `--timeout`
/// says otherwise.
const SYNTH_TIMEOUT: u64 = 300;

/// The share of the functions of the corpus written as a request or with an example when
/// `--request-percent` is not given (see `synth::Config::request_percent`).
const DEFAULT_REQUEST_PERCENT: u32 = 40;

/// The conversations written, in percent of the training bytes, when `--chat-percent` is not
/// given (see `synth::Config::chat_percent`).
const DEFAULT_CHAT_PERCENT: u32 = 20;

fn in_range(name: &str, value: f64, lo: f64, hi: f64) -> Result<(), TrainerError> {
    if value.is_finite() && (lo..=hi).contains(&value) {
        Ok(())
    } else {
        Err(TrainerError::usage(format!("--{name} is {value}, not from {lo} to {hi}")))
    }
}

/// One of the three sets of files, after the checking.
struct SynthSet {
    name: &'static str,
    docs: Vec<Doc>,
    checked: usize,
    failed: usize,
}

fn synth(
    flags: &Flags,
    json: bool,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<u8, TrainerError> {
    let dir = flags
        .out
        .clone()
        .ok_or_else(|| TrainerError::usage("synth needs --out DIR, where the files go"))?;
    let mb = flags.mb.unwrap_or(10.0);
    in_range("mb", mb, 0.01, 2000.0)?;
    let held_mb = flags.held_mb.unwrap_or(1.0);
    in_range("held-mb", held_mb, 0.01, 200.0)?;
    let percent = flags.verify_percent.unwrap_or(5);
    if percent > 100 {
        return Err(TrainerError::usage(format!(
            "--verify-percent is {percent}, not from 0 to 100"
        )));
    }
    let request_percent = flags.request_percent.unwrap_or(DEFAULT_REQUEST_PERCENT);
    if request_percent > 100 {
        return Err(TrainerError::usage(format!(
            "--request-percent is {request_percent}, not from 0 to 100"
        )));
    }
    let chat_percent = flags.chat_percent.unwrap_or(DEFAULT_CHAT_PERCENT);
    if chat_percent > 100 {
        return Err(TrainerError::usage(format!(
            "--chat-percent is {chat_percent}, not from 0 to 100"
        )));
    }
    let max_failure = flags.max_failure_percent.unwrap_or(1.0);
    in_range("max-failure-percent", max_failure, 0.0, 100.0)?;
    let timeout = flags.timeout.unwrap_or(SYNTH_TIMEOUT);
    if !(1..=3600).contains(&timeout) {
        return Err(TrainerError::usage(format!("--timeout is {timeout}, not from 1 to 3600")));
    }
    let seed = flags.seed.unwrap_or(1);
    let rustc = flags.rustc.as_deref().unwrap_or("rustc");
    let started = Instant::now();
    let megabyte = 1_000_000.0;
    let config = Config {
        seed,
        train_bytes: (mb * megabyte) as usize,
        held_in_bytes: (held_mb * megabyte) as usize,
        held_out_bytes: (held_mb * megabyte) as usize,
        request_percent: request_percent as usize,
        chat_percent: chat_percent as usize,
    };
    let corpus = generate(&config);
    if !json {
        let _ = writeln!(
            err,
            "made {} functions in {:.1} s",
            corpus.functions,
            started.elapsed().as_secs_f64()
        );
    }
    let work = dir.join("work");
    let mut sets = Vec::new();
    let (mut checked_all, mut failed_all, mut batches, mut compiles) = (0, 0, 0, 0);
    let mut first_error: Option<String> = None;
    for (name, docs) in [
        ("train", corpus.train.clone()),
        ("held-in", corpus.held_in.clone()),
        ("held-out", corpus.held_out.clone()),
    ] {
        let picks = select(docs.len(), percent);
        let (mut kept, mut failed) = (docs, 0);
        if !picks.is_empty() {
            let report =
                verify(&kept, &picks, rustc, &work.join(name), Duration::from_secs(timeout))
                    .map_err(TrainerError::environment)?;
            if !json {
                let _ = writeln!(
                    err,
                    "checked {} files of {name}: {} failed ({:.1} s so far)",
                    report.checked,
                    report.failed.len(),
                    started.elapsed().as_secs_f64()
                );
            }
            batches += report.batches;
            compiles += report.compiles;
            checked_all += report.checked;
            failed = report.failed.len();
            if first_error.is_none() {
                first_error = report.first_error.clone();
            }
            kept = kept
                .into_iter()
                .enumerate()
                .filter(|(i, _)| !report.failed.contains(i))
                .map(|(_, doc)| doc)
                .collect();
        }
        failed_all += failed;
        sets.push(SynthSet { name, docs: kept, checked: picks.len(), failed });
    }
    let failure_percent =
        if checked_all == 0 { 0.0 } else { failed_all as f64 * 100.0 / checked_all as f64 };
    if failed_all == 0 {
        let _ = std::fs::remove_dir_all(&work);
    }
    let mut files = Vec::new();
    for set in &sets {
        let list = dir.join(format!("{}.txt", set.name));
        let bytes =
            write_docs(&dir.join(set.name), &set.docs, &list).map_err(TrainerError::environment)?;
        files.push((set.name, set.docs.len(), bytes));
    }
    // The conversations are training files too: they are added to the list of those.
    let chat_bytes = if corpus.chat.is_empty() {
        0
    } else {
        write_chats(&dir.join("chat"), &corpus.chat, &dir.join("train.txt"))
            .map_err(TrainerError::environment)?
    };
    let ok = failure_percent <= max_failure;
    let functions_in = |name: &str| -> usize {
        sets.iter()
            .filter(|s| s.name == name)
            .flat_map(|s| s.docs.iter())
            .map(|d| d.functions)
            .sum()
    };
    if json {
        let set_value = |(name, count, bytes): &(&str, usize, usize)| {
            Value::Object(vec![
                ("name".to_string(), text(name)),
                ("files".to_string(), int(*count)),
                ("bytes".to_string(), int(*bytes)),
                ("functions".to_string(), int(functions_in(name))),
            ])
        };
        let families = crate::families::FAMILIES
            .iter()
            .zip(&corpus.per_family)
            .map(|(family, n)| {
                Value::Object(vec![
                    ("name".to_string(), text(family.name)),
                    ("held_out".to_string(), Value::Bool(family.held_out)),
                    ("functions".to_string(), int(*n)),
                ])
            })
            .collect();
        let mut fields = vec![
            ("seed".to_string(), int(usize::try_from(seed).unwrap_or(usize::MAX))),
            ("sets".to_string(), Value::Array(files.iter().map(set_value).collect())),
            ("functions".to_string(), int(corpus.functions)),
            ("repeated".to_string(), int(corpus.repeated)),
            ("task_copies".to_string(), int(corpus.task_copies)),
            ("request_percent".to_string(), int(request_percent as usize)),
            ("asked".to_string(), int(corpus.asked)),
            ("examples".to_string(), int(corpus.examples)),
            ("chat_percent".to_string(), int(chat_percent as usize)),
            ("chats".to_string(), int(corpus.chat.len())),
            ("chat_bytes".to_string(), int(chat_bytes)),
            (
                "verified".to_string(),
                Value::Object(vec![
                    ("percent".to_string(), int(percent as usize)),
                    ("checked".to_string(), int(checked_all)),
                    ("failed".to_string(), int(failed_all)),
                    ("batches".to_string(), int(batches)),
                    ("compiles".to_string(), int(compiles)),
                    ("first_error".to_string(), first_error.as_deref().map_or(Value::Null, text)),
                ]),
            ),
            ("families".to_string(), Value::Array(families)),
        ];
        fields.push(("out".to_string(), text(&dir.display().to_string())));
        emit(out, &report("synth", ok, fields))?;
    } else {
        let mut page = format!("synth: seed {seed}\n");
        for (name, count, bytes) in &files {
            page.push_str(&format!(
                "  {name:<9} {count} files, {:.2} MB, {} functions\n",
                *bytes as f64 / megabyte,
                functions_in(name)
            ));
        }
        page.push_str(&format!(
            "functions: {} made, {} written again after the retries ran out, {} left out as copies of a compile-rate task\n",
            corpus.functions, corpus.repeated, corpus.task_copies
        ));
        page.push_str(&format!(
            "phrasing: {} comments written as a request and {} with an example line (--request-percent {request_percent})\n",
            corpus.asked, corpus.examples
        ));
        page.push_str(&format!(
            "chat: {} conversations, {:.2} MB (--chat-percent {chat_percent})\n",
            corpus.chat.len(),
            chat_bytes as f64 / megabyte
        ));
        let per_set: Vec<String> =
            sets.iter().map(|s| format!("{} {}/{}", s.name, s.failed, s.checked)).collect();
        page.push_str(&format!(
            "checked {percent}% of the files ({checked_all}) in {batches} crates ({compiles} compiles): {failed_all} failed ({failure_percent:.2}%); by set {}\n",
            per_set.join(", ")
        ));
        if let Some(message) = &first_error {
            page.push_str(&format!("first failure: {message}\n"));
        }
        if !ok {
            page.push_str(&format!("more than {max_failure}% failed: a family is wrong (the work is kept in {}/work)\n", dir.display()));
        }
        out.write_all(page.as_bytes()).map_err(write_error)?;
    }
    Ok(u8::from(!ok))
}
