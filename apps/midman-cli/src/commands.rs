// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "commands.rs"
// ============================================================================
//! The commands, and the reports they write.

use crate::args::{self, Command, Flags};
use crate::error::CliError;
use midman_runtime::{LoadedModel, Output, Request};
use midman_tools::json::{to_json, Value};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The version of the JSON reports. Fields are added, never repurposed.
const SCHEMA: i64 = 1;

/// Runs the command line `args` (without the program name) and returns the exit code: 0 done,
/// 1 the thing asked failed, 2 a usage error, 3 the environment is wrong.
///
/// Text goes to `out` (the text written, or with `--json` one JSON document on one line);
/// numbers and progress go to `err`; `stdin` is read by `repl` and by a prompt file named `-`.
pub fn run(
    args: &[String],
    stdin: &mut dyn BufRead,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    let json_asked = args.iter().any(|a| a == "--json");
    let parsed = match args::parse(args) {
        Ok(parsed) => parsed,
        Err(e) => {
            let command =
                args.iter().find(|a| !a.starts_with('-')).map_or("midman", String::as_str);
            return fail(command, json_asked, &e, out, err);
        }
    };
    let result = match parsed.command {
        Command::Help => help(parsed.json, out),
        Command::Version => version(parsed.json, out),
        Command::Info => info(&parsed.flags, parsed.json, out),
        Command::Generate => generate(&parsed.flags, parsed.json, stdin, out, err),
        Command::Repl => repl(&parsed.flags, parsed.json, stdin, out, err),
    };
    match result {
        Ok(()) => 0,
        Err(e) => fail(parsed.command.name(), parsed.json, &e, out, err),
    }
}

fn fail(
    command: &str,
    json: bool,
    error: &CliError,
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
        let _ = writeln!(err, "midman {command}: {}", error.message);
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
fn report(command: &str, fields: Vec<(&str, Value)>) -> Value {
    let mut members = vec![
        ("schema".to_string(), Value::Int(SCHEMA)),
        ("command".to_string(), text(command)),
        ("ok".to_string(), Value::Bool(true)),
    ];
    members.extend(fields.into_iter().map(|(k, v)| (k.to_string(), v)));
    Value::Object(members)
}

fn emit(out: &mut dyn Write, value: &Value) -> Result<(), CliError> {
    writeln!(out, "{}", to_json(value)).map_err(write_error)
}

fn write_error(e: std::io::Error) -> CliError {
    CliError::failed(format!("cannot write the output: {e}"))
}

const SUMMARIES: [(Command, &str); 5] = [
    (Command::Help, "List the commands and their flags."),
    (Command::Version, "Print the version."),
    (Command::Info, "Describe a trained model: its shape, parameters and window."),
    (
        Command::Generate,
        "Write text with a trained model, or fill the gap between --prompt and --suffix.",
    ),
    (Command::Repl, "Write text for each line of standard input (\\n in a line is a newline)."),
];

fn help(json: bool, out: &mut dyn Write) -> Result<(), CliError> {
    if json {
        let commands = SUMMARIES
            .iter()
            .map(|(command, summary)| {
                Value::Object(vec![
                    ("name".to_string(), text(command.name())),
                    ("summary".to_string(), text(summary)),
                    (
                        "flags".to_string(),
                        Value::Array(command.allowed().iter().map(|f| text(f)).collect()),
                    ),
                ])
            })
            .collect();
        let codes = Value::Object(vec![
            ("0".to_string(), text("done")),
            ("1".to_string(), text("the thing asked failed")),
            ("2".to_string(), text("usage error")),
            ("3".to_string(), text("the environment is wrong (a file is missing or unreadable)")),
        ]);
        return emit(
            out,
            &report("help", vec![("commands", Value::Array(commands)), ("exit_codes", codes)]),
        );
    }
    let mut page = String::from(
        "midman: the command line of MidMan\n\nusage: midman <command> [flags]\n\ncommands:\n",
    );
    for (command, summary) in SUMMARIES {
        page.push_str(&format!("  {:<9} {summary}\n", command.name()));
    }
    page.push_str("\nflags (not every command takes every flag):\n");
    page.push_str("  --weights FILE        weights.safetensors (or state.safetensors) of a run\n");
    page.push_str("  --tokenizer FILE      tokenizer.txt of the same run\n");
    page.push_str(
        "  --preset NAME         the model's shape (default: worked out from the weights)\n",
    );
    page.push_str("  --prompt TEXT | --prompt-file FILE   the text to continue (FILE `-` is standard input)\n");
    page.push_str("  --suffix TEXT | --suffix-file FILE   text after the gap: fill the middle (fill-in-the-middle)\n");
    page.push_str("  --max-new N  --temperature X  --top-k N  --top-p X  --seed N\n");
    page.push_str("  --repetition-penalty X  --repetition-window N\n");
    page.push_str("  --samples N           generate: write N texts with seeds seed, seed+1, ...\n");
    page.push_str("  --special             read special-token text in the prompt as the token\n");
    page.push_str("  --keep-special        let the model write special tokens\n");
    page.push_str("  --json                one JSON document on one line instead of text\n");
    page.push_str("  --help, --version\n");
    page.push_str("\nexit codes: 0 done, 1 the thing asked failed, 2 usage error, 3 the environment is wrong\n");
    out.write_all(page.as_bytes()).map_err(write_error)
}

fn version(json: bool, out: &mut dyn Write) -> Result<(), CliError> {
    let version = env!("CARGO_PKG_VERSION");
    if json {
        return emit(out, &report("version", vec![("version", text(version))]));
    }
    writeln!(out, "midman {version}").map_err(write_error)
}

fn read_file(path: &Path) -> Result<Vec<u8>, CliError> {
    std::fs::read(path).map_err(|e| CliError::environment(format!("{}: {e}", path.display())))
}

fn read_utf8(path: &Path) -> Result<String, CliError> {
    String::from_utf8(read_file(path)?)
        .map_err(|_| CliError::environment(format!("{}: not UTF-8 text", path.display())))
}

fn load(flags: &Flags) -> Result<LoadedModel, CliError> {
    let weights = flags.weights.as_ref().ok_or_else(|| CliError::usage("--weights is required"))?;
    let tokenizer =
        flags.tokenizer.as_ref().ok_or_else(|| CliError::usage("--tokenizer is required"))?;
    let bytes = read_file(weights)?;
    let tokenizer = read_utf8(tokenizer)?;
    LoadedModel::from_bytes(&bytes, &tokenizer, flags.preset)
        .map_err(|e| CliError::failed(e.to_string()))
}

fn request_from(flags: &Flags) -> Request {
    let d = Request::default();
    Request {
        prompt: String::new(),
        suffix: None,
        max_new: flags.max_new.unwrap_or(d.max_new),
        temperature: flags.temperature.unwrap_or(d.temperature),
        top_k: flags.top_k.unwrap_or(d.top_k),
        top_p: flags.top_p.unwrap_or(d.top_p),
        repetition_penalty: flags.repetition_penalty.unwrap_or(d.repetition_penalty),
        repetition_window: flags.repetition_window.unwrap_or(d.repetition_window),
        seed: flags.seed.unwrap_or(d.seed),
        special: flags.special,
        keep_special: flags.keep_special,
        no_end: false,
    }
}

fn info(flags: &Flags, json: bool, out: &mut dyn Write) -> Result<(), CliError> {
    let info = load(flags)?.info();
    if json {
        return emit(
            out,
            &report(
                "info",
                vec![
                    ("preset", text(&info.preset.to_string())),
                    ("parameters", int(info.parameters)),
                    ("vocab_size", int(info.vocab_size)),
                    ("window", int(info.window)),
                    ("fim", Value::Bool(info.fim)),
                ],
            ),
        );
    }
    writeln!(
        out,
        "preset: {}\nparameters: {}\nvocabulary: {}\nwindow: {} tokens\nfill-in-the-middle tokens: {}",
        info.preset,
        info.parameters,
        info.vocab_size,
        info.window,
        if info.fim { "yes" } else { "no" }
    )
    .map_err(write_error)
}

/// The text of `--name TEXT` or `--name-file FILE` (`-` is standard input); `None` if neither.
fn text_input(
    name: &str,
    inline: &Option<String>,
    file: &Option<PathBuf>,
    stdin: &mut dyn BufRead,
) -> Result<Option<String>, CliError> {
    match (inline, file) {
        (Some(_), Some(_)) => {
            Err(CliError::usage(format!("give --{name} or --{name}-file, not both")))
        }
        (Some(text), None) => Ok(Some(text.clone())),
        (None, Some(path)) if path.as_os_str() == "-" => {
            let mut text = String::new();
            stdin
                .read_to_string(&mut text)
                .map_err(|e| CliError::environment(format!("standard input: {e}")))?;
            Ok(Some(text))
        }
        (None, Some(path)) => read_utf8(path).map(Some),
        (None, None) => Ok(None),
    }
}

fn sample_json(seed: u64, output: &Output, seconds: f64) -> Value {
    let rate = if seconds > 0.0 { output.new_tokens as f64 / seconds } else { 0.0 };
    Value::Object(vec![
        ("seed".to_string(), Value::Int(i64::try_from(seed).unwrap_or(i64::MAX))),
        ("text".to_string(), text(&output.text)),
        ("prompt_tokens".to_string(), int(output.prompt_tokens)),
        ("dropped_tokens".to_string(), int(output.dropped_tokens)),
        ("new_tokens".to_string(), int(output.new_tokens)),
        ("finish".to_string(), text(output.finish.as_str())),
        ("seconds".to_string(), Value::Float(seconds)),
        ("tokens_per_second".to_string(), Value::Float(rate)),
    ])
}

/// Writes one text. In text mode the pieces go to `out` as they come; the first write error
/// stops the writing and is returned.
fn write_one(
    model: &LoadedModel,
    request: &Request,
    json: bool,
    out: &mut dyn Write,
) -> Result<(Output, f64), CliError> {
    let started = Instant::now();
    let mut failure = None;
    let output = model
        .generate(request, |piece| {
            if json {
                return true;
            }
            match out.write_all(piece.as_bytes()).and_then(|()| out.flush()) {
                Ok(()) => true,
                Err(e) => {
                    failure = Some(e);
                    false
                }
            }
        })
        .map_err(|e| CliError::failed(e.to_string()))?;
    if let Some(e) = failure {
        return Err(write_error(e));
    }
    Ok((output, started.elapsed().as_secs_f64()))
}

fn generate(
    flags: &Flags,
    json: bool,
    stdin: &mut dyn BufRead,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let samples = flags.samples.unwrap_or(1);
    if samples == 0 {
        return Err(CliError::usage("--samples must be at least 1"));
    }
    if flags.prompt_file.as_deref().is_some_and(|p| p.as_os_str() == "-")
        && flags.suffix_file.as_deref().is_some_and(|p| p.as_os_str() == "-")
    {
        return Err(CliError::usage("only one of --prompt-file and --suffix-file can be `-`"));
    }
    let prompt =
        text_input("prompt", &flags.prompt, &flags.prompt_file, stdin)?.unwrap_or_default();
    let suffix = text_input("suffix", &flags.suffix, &flags.suffix_file, stdin)?;
    let model = load(flags)?;
    let info = model.info();
    if !json {
        let _ = writeln!(
            err,
            "generate: preset {}, {} parameters, vocabulary {}, room for {} tokens",
            info.preset, info.parameters, info.vocab_size, info.window
        );
    }
    let base = request_from(flags);
    let mut reports = Vec::new();
    for sample in 0..samples {
        let seed = base.seed.wrapping_add(sample as u64);
        let request =
            Request { prompt: prompt.clone(), suffix: suffix.clone(), seed, ..base.clone() };
        if !json {
            if samples > 1 {
                writeln!(out, "--- sample {} (seed {seed}) ---", sample + 1)
                    .map_err(write_error)?;
            }
            out.write_all(prompt.as_bytes()).map_err(write_error)?;
        }
        let (output, seconds) = write_one(&model, &request, json, out)?;
        if json {
            reports.push(sample_json(seed, &output, seconds));
            continue;
        }
        if let Some(suffix) = &suffix {
            out.write_all(suffix.as_bytes()).map_err(write_error)?;
        }
        writeln!(out).map_err(write_error)?;
        let rate = if seconds > 0.0 { output.new_tokens as f64 / seconds } else { 0.0 };
        let cut = if output.dropped_tokens > 0 {
            format!(", {} tokens of the prompt cut to fit the window", output.dropped_tokens)
        } else {
            String::new()
        };
        let _ = writeln!(
            err,
            "generate: sample {}: {} new tokens ({}) in {seconds:.2} s, {rate:.0} tokens/s{cut}",
            sample + 1,
            output.new_tokens,
            output.finish.describe()
        );
    }
    if json {
        return emit(
            out,
            &report(
                "generate",
                vec![
                    ("preset", text(&info.preset.to_string())),
                    ("window", int(info.window)),
                    ("samples", Value::Array(reports)),
                ],
            ),
        );
    }
    Ok(())
}

/// `\n` is a newline, `\t` a tab and `\\` a backslash; any other backslash stays.
fn unescape(line: &str) -> String {
    let mut text = String::with_capacity(line.len());
    let mut chars = line.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            text.push(c);
            continue;
        }
        match chars.next() {
            Some('n') => text.push('\n'),
            Some('t') => text.push('\t'),
            Some('\\') => text.push('\\'),
            Some(other) => {
                text.push('\\');
                text.push(other);
            }
            None => text.push('\\'),
        }
    }
    text
}

fn repl(
    flags: &Flags,
    json: bool,
    stdin: &mut dyn BufRead,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<(), CliError> {
    let model = load(flags)?;
    let base = request_from(flags);
    let mut turn = 0u64;
    let mut line = String::new();
    loop {
        if !json {
            let _ = write!(err, "> ");
            let _ = err.flush();
        }
        line.clear();
        let read = stdin
            .read_line(&mut line)
            .map_err(|e| CliError::environment(format!("standard input: {e}")))?;
        if read == 0 {
            break;
        }
        let entered = line.trim_end_matches(['\n', '\r']);
        match entered {
            "" => continue,
            "/quit" | "/exit" => break,
            "/help" => {
                let _ = writeln!(
                    err,
                    "one prompt a line (\\n is a newline); /quit or end of input leaves"
                );
                continue;
            }
            _ => {}
        }
        let seed = base.seed.wrapping_add(turn);
        turn += 1;
        let request = Request { prompt: unescape(entered), seed, ..base.clone() };
        let (output, seconds) = write_one(&model, &request, json, out)?;
        if json {
            let sample = sample_json(seed, &output, seconds);
            let mut members = vec![("prompt".to_string(), text(&request.prompt))];
            if let Value::Object(more) = sample {
                members.extend(more);
            }
            let Value::Object(mut full) = report("repl", Vec::new()) else { unreachable!() };
            full.extend(members);
            emit(out, &Value::Object(full))?;
        } else {
            writeln!(out).map_err(write_error)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{request_from, unescape};
    use crate::args::Flags;
    use midman_runtime::Request;

    #[test]
    fn no_flags_give_the_runtime_default_which_may_end_the_text() {
        let request = request_from(&Flags::default());
        assert_eq!(request, Request::default());
        assert!(!request.no_end);
    }

    #[test]
    fn escapes_are_read_and_unknown_ones_stay() {
        assert_eq!(unescape(r"a\nb\tc\\d"), "a\nb\tc\\d");
        assert_eq!(unescape(r"\x \"), "\\x \\");
        assert_eq!(unescape("plain"), "plain");
        assert_eq!(unescape(r"\\n"), "\\n");
    }
}
