// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-trainer.md, section "args.rs"
// ============================================================================
//! Reads the command line by hand: the command, then flags as `--name value` or
//! `--name=value`. There are no positional arguments.

use crate::error::TrainerError;
use crate::requests::Suite;
use midman_model_config::Preset;
use midman_sandbox::Backend;
use std::path::PathBuf;

/// The commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// List the commands.
    Help,
    /// Print the version.
    Version,
    /// Measure how much of the Rust a model writes parses, compiles and passes its tests.
    CompileRate,
    /// Make the in-house training corpus and check it by compiling it.
    Synth,
}

impl Command {
    /// The name on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Command::Help => "help",
            Command::Version => "version",
            Command::CompileRate => "compile-rate",
            Command::Synth => "synth",
        }
    }

    fn from_name(name: &str) -> Option<Command> {
        [Command::Help, Command::Version, Command::CompileRate, Command::Synth]
            .into_iter()
            .find(|c| c.name() == name)
    }

    /// The flags the command takes.
    pub fn allowed(self) -> &'static [&'static str] {
        match self {
            Command::Help | Command::Version => &[],
            Command::CompileRate => &[
                "weights",
                "tokenizer",
                "preset",
                "samples",
                "max-new",
                "temperature",
                "top-k",
                "top-p",
                "seed",
                "backend",
                "rustc",
                "timeout",
                "tsv",
                "markdown",
                "self-check",
                "no-end",
                "suite",
            ],
            Command::Synth => &[
                "out",
                "mb",
                "held-mb",
                "seed",
                "verify-percent",
                "request-percent",
                "chat-percent",
                "max-failure-percent",
                "rustc",
                "timeout",
            ],
        }
    }
}

/// What was asked, before the checks of each command.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Flags {
    pub weights: Option<PathBuf>,
    pub tokenizer: Option<PathBuf>,
    pub preset: Option<Preset>,
    pub samples: Option<usize>,
    pub max_new: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub seed: Option<u64>,
    pub backend: Option<Backend>,
    pub rustc: Option<String>,
    pub timeout: Option<u64>,
    pub tsv: Option<PathBuf>,
    pub markdown: Option<PathBuf>,
    pub self_check: bool,
    pub no_end: bool,
    pub suite: Option<Suite>,
    pub out: Option<PathBuf>,
    pub mb: Option<f64>,
    pub held_mb: Option<f64>,
    pub verify_percent: Option<u32>,
    pub request_percent: Option<u32>,
    /// `--chat-percent`.
    pub chat_percent: Option<u32>,
    pub max_failure_percent: Option<f64>,
}

/// A parsed command line.
#[derive(Debug, Clone, PartialEq)]
pub struct Parsed {
    /// Whether `--json` was given.
    pub json: bool,
    /// The command.
    pub command: Command,
    /// Its flags.
    pub flags: Flags,
}

/// Flags that are on or off, with no value.
const SWITCHES: [&str; 2] = ["self-check", "no-end"];

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, TrainerError> {
    value
        .parse()
        .map_err(|_| TrainerError::usage(format!("`{value}` is not a number for --{flag}")))
}

/// Reads the arguments (without the program name).
///
/// # Errors
///
/// A usage error for an unknown command or flag, a flag the command does not take, a flag
/// with no value, a value that is not a number, or a flag given twice.
pub fn parse(args: &[String]) -> Result<Parsed, TrainerError> {
    let mut json = false;
    let mut command: Option<Command> = None;
    let mut want_help = false;
    let mut want_version = false;
    let mut flags = Flags::default();
    let mut seen: Vec<String> = Vec::new();
    let mut at = 0;
    while at < args.len() {
        let arg = &args[at];
        at += 1;
        match arg.as_str() {
            "--json" => {
                json = true;
                continue;
            }
            "--help" | "-h" => {
                want_help = true;
                continue;
            }
            "--version" | "-V" => {
                want_version = true;
                continue;
            }
            _ => {}
        }
        let Some(long) = arg.strip_prefix("--") else {
            if command.is_some() {
                return Err(TrainerError::usage(format!(
                    "unexpected argument `{arg}` (flags look like --name value)"
                )));
            }
            command = Some(Command::from_name(arg).ok_or_else(|| {
                TrainerError::usage(format!(
                    "unknown command `{arg}`; `midman-trainer help` lists them"
                ))
            })?);
            continue;
        };
        let (name, inline) = match long.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (long, None),
        };
        let Some(command) = command else {
            return Err(TrainerError::usage(format!("give the command before the flag --{name}")));
        };
        if !command.allowed().contains(&name) {
            return Err(TrainerError::usage(format!(
                "`{}` does not take --{name}; `midman-trainer help` lists its flags",
                command.name()
            )));
        }
        if seen.iter().any(|s| s == name) {
            return Err(TrainerError::usage(format!("--{name} is given twice")));
        }
        seen.push(name.to_string());
        if SWITCHES.contains(&name) {
            if inline.is_some() {
                return Err(TrainerError::usage(format!("--{name} takes no value")));
            }
            if name == "no-end" {
                flags.no_end = true;
            } else {
                flags.self_check = true;
            }
            continue;
        }
        let value = match inline {
            Some(value) => value,
            None => {
                let value = args
                    .get(at)
                    .filter(|v| !(v.starts_with("--") && v.len() > 2))
                    .ok_or_else(|| TrainerError::usage(format!("--{name} needs a value")))?;
                at += 1;
                value.clone()
            }
        };
        match name {
            "weights" => flags.weights = Some(PathBuf::from(value)),
            "tokenizer" => flags.tokenizer = Some(PathBuf::from(value)),
            "preset" => {
                flags.preset = Some(value.parse().map_err(|_| {
                    TrainerError::usage(format!(
                        "`{value}` is not a preset (smoke, tiny, mini, small, plus, base, medium, large)"
                    ))
                })?);
            }
            "samples" => flags.samples = Some(number(name, &value)?),
            "max-new" => flags.max_new = Some(number(name, &value)?),
            "temperature" => flags.temperature = Some(number(name, &value)?),
            "top-k" => flags.top_k = Some(number(name, &value)?),
            "top-p" => flags.top_p = Some(number(name, &value)?),
            "seed" => flags.seed = Some(number(name, &value)?),
            "timeout" => flags.timeout = Some(number(name, &value)?),
            "backend" => {
                flags.backend = Some(match value.as_str() {
                    "bubblewrap" => Backend::Bubblewrap,
                    "plain" => Backend::Plain,
                    other => {
                        return Err(TrainerError::usage(format!(
                            "`{other}` is not a backend (bubblewrap or plain)"
                        )))
                    }
                });
            }
            "suite" => {
                flags.suite = Some(Suite::from_name(&value).ok_or_else(|| {
                    TrainerError::usage(format!("`{value}` is not a suite (tasks or requests)"))
                })?);
            }
            "rustc" => flags.rustc = Some(value),
            "tsv" => flags.tsv = Some(PathBuf::from(value)),
            "markdown" => flags.markdown = Some(PathBuf::from(value)),
            "out" => flags.out = Some(PathBuf::from(value)),
            "mb" => flags.mb = Some(number(name, &value)?),
            "held-mb" => flags.held_mb = Some(number(name, &value)?),
            "verify-percent" => flags.verify_percent = Some(number(name, &value)?),
            "request-percent" => flags.request_percent = Some(number(name, &value)?),
            "chat-percent" => flags.chat_percent = Some(number(name, &value)?),
            "max-failure-percent" => flags.max_failure_percent = Some(number(name, &value)?),
            _ => unreachable!("every allowed flag is handled"),
        }
    }
    let command = if want_help {
        Command::Help
    } else if want_version {
        Command::Version
    } else {
        command.ok_or_else(|| {
            TrainerError::usage("no command given; `midman-trainer help` lists them")
        })?
    };
    Ok(Parsed { json, command, flags })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_words(words: &[&str]) -> Result<Parsed, TrainerError> {
        let args: Vec<String> = words.iter().map(|w| (*w).to_string()).collect();
        parse(&args)
    }

    #[test]
    fn a_command_with_flags_in_both_spellings() {
        let parsed = parse_words(&[
            "compile-rate",
            "--weights",
            "w.safetensors",
            "--tokenizer=t.txt",
            "--samples",
            "8",
            "--max-new=200",
            "--temperature",
            "0.5",
            "--seed",
            "7",
            "--backend",
            "plain",
            "--json",
        ])
        .unwrap();
        assert!(parsed.json);
        assert_eq!(parsed.command, Command::CompileRate);
        assert_eq!(parsed.flags.weights, Some(PathBuf::from("w.safetensors")));
        assert_eq!(parsed.flags.tokenizer, Some(PathBuf::from("t.txt")));
        assert_eq!(parsed.flags.samples, Some(8));
        assert_eq!(parsed.flags.max_new, Some(200));
        assert_eq!(parsed.flags.temperature, Some(0.5));
        assert_eq!(parsed.flags.seed, Some(7));
        assert_eq!(parsed.flags.backend, Some(Backend::Plain));
        assert!(!parsed.flags.self_check);
    }

    #[test]
    fn the_switch_and_the_remaining_flags() {
        let parsed = parse_words(&[
            "compile-rate",
            "--self-check",
            "--timeout",
            "20",
            "--rustc",
            "/x/rustc",
            "--tsv",
            "a.tsv",
            "--markdown",
            "a.md",
            "--preset",
            "tiny",
            "--top-k",
            "10",
            "--top-p",
            "0.9",
        ])
        .unwrap();
        assert!(parsed.flags.self_check);
        assert_eq!(parsed.flags.timeout, Some(20));
        assert_eq!(parsed.flags.rustc.as_deref(), Some("/x/rustc"));
        assert_eq!(parsed.flags.tsv, Some(PathBuf::from("a.tsv")));
        assert_eq!(parsed.flags.markdown, Some(PathBuf::from("a.md")));
        assert_eq!(parsed.flags.preset, Some(Preset::Tiny));
        assert_eq!(parsed.flags.top_k, Some(10));
        assert_eq!(parsed.flags.top_p, Some(0.9));
        assert_eq!(
            parse_words(&["compile-rate", "--backend", "bubblewrap"]).unwrap().flags.backend,
            Some(Backend::Bubblewrap)
        );
    }

    #[test]
    fn the_no_end_switch_is_on_when_given_and_takes_no_value() {
        assert!(!parse_words(&["compile-rate"]).unwrap().flags.no_end);
        let parsed = parse_words(&["compile-rate", "--no-end", "--self-check"]).unwrap();
        assert!(parsed.flags.no_end && parsed.flags.self_check);
        // Each switch sets its own flag and no other.
        let only = parse_words(&["compile-rate", "--no-end"]).unwrap();
        assert!(only.flags.no_end && !only.flags.self_check);
        let other = parse_words(&["compile-rate", "--self-check"]).unwrap();
        assert!(other.flags.self_check && !other.flags.no_end);
        let err = parse_words(&["compile-rate", "--no-end=1"]).unwrap_err();
        assert!(err.message.contains("takes no value"), "{}", err.message);
    }

    #[test]
    fn the_suite_flag_names_a_suite_and_is_none_when_not_given() {
        assert_eq!(parse_words(&["compile-rate"]).unwrap().flags.suite, None);
        let requests = parse_words(&["compile-rate", "--suite", "requests"]).unwrap();
        assert_eq!(requests.flags.suite, Some(Suite::Requests));
        let tasks = parse_words(&["compile-rate", "--suite=tasks", "--self-check"]).unwrap();
        assert_eq!(tasks.flags.suite, Some(Suite::Tasks));
        assert!(tasks.flags.self_check);
        assert!(Command::CompileRate.allowed().contains(&"suite"));
        assert!(!Command::Synth.allowed().contains(&"suite"));
    }

    #[test]
    fn help_and_version_win_over_the_command() {
        assert_eq!(parse_words(&["compile-rate", "--help"]).unwrap().command, Command::Help);
        assert_eq!(parse_words(&["-h"]).unwrap().command, Command::Help);
        assert_eq!(parse_words(&["--version"]).unwrap().command, Command::Version);
        assert_eq!(parse_words(&["help"]).unwrap().command, Command::Help);
        assert_eq!(parse_words(&["version"]).unwrap().command, Command::Version);
    }

    #[test]
    fn every_misuse_is_a_usage_error_that_says_what_it_is() {
        for (words, want) in [
            (vec![], "no command"),
            (vec!["frobnicate"], "unknown command `frobnicate`"),
            (vec!["--samples", "3"], "give the command before"),
            (vec!["compile-rate", "--nonsense", "1"], "does not take --nonsense"),
            (vec!["help", "--weights", "w"], "does not take --weights"),
            (vec!["compile-rate", "--samples"], "needs a value"),
            (vec!["compile-rate", "--samples", "--json"], "needs a value"),
            (vec!["compile-rate", "--samples", "x"], "`x` is not a number for --samples"),
            (vec!["compile-rate", "--samples", "1", "--samples", "2"], "given twice"),
            (vec!["compile-rate", "extra"], "unexpected argument `extra`"),
            (vec!["compile-rate", "--preset", "giant"], "not a preset"),
            (vec!["compile-rate", "--backend", "docker"], "not a backend"),
            (vec!["compile-rate", "--self-check=yes"], "takes no value"),
            (vec!["compile-rate", "--suite", "all"], "`all` is not a suite (tasks or requests)"),
            (vec!["compile-rate", "--suite"], "needs a value"),
            (vec!["synth", "--suite", "tasks"], "does not take --suite"),
        ] {
            let err = parse_words(&words).unwrap_err();
            assert_eq!(err.kind, crate::error::Kind::Usage, "{words:?}");
            assert!(err.message.contains(want), "{words:?}: {}", err.message);
        }
    }
}
