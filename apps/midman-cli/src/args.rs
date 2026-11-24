// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-cli.md, section "args.rs"
// ============================================================================
//! Reads the command line by hand: the command, then flags as `--name value` or
//! `--name=value`. There are no positional arguments.

use crate::error::CliError;
use midman_model_config::Preset;
use std::path::PathBuf;

/// The commands.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Command {
    /// List the commands.
    Help,
    /// Print the version.
    Version,
    /// Describe a model.
    Info,
    /// Write text.
    Generate,
    /// Write text for each line of standard input.
    Repl,
}

impl Command {
    /// The name on the command line.
    pub fn name(self) -> &'static str {
        match self {
            Command::Help => "help",
            Command::Version => "version",
            Command::Info => "info",
            Command::Generate => "generate",
            Command::Repl => "repl",
        }
    }

    fn from_name(name: &str) -> Option<Command> {
        [Command::Help, Command::Version, Command::Info, Command::Generate, Command::Repl]
            .into_iter()
            .find(|c| c.name() == name)
    }

    /// The flags the command accepts.
    pub fn allowed(self) -> &'static [&'static str] {
        const MODEL: [&str; 3] = ["weights", "tokenizer", "preset"];
        match self {
            Command::Help | Command::Version => &[],
            Command::Info => &MODEL,
            Command::Generate => &[
                "weights",
                "tokenizer",
                "preset",
                "prompt",
                "prompt-file",
                "suffix",
                "suffix-file",
                "max-new",
                "temperature",
                "top-k",
                "top-p",
                "repetition-penalty",
                "repetition-window",
                "seed",
                "samples",
                "special",
                "keep-special",
            ],
            Command::Repl => &[
                "weights",
                "tokenizer",
                "preset",
                "max-new",
                "temperature",
                "top-k",
                "top-p",
                "repetition-penalty",
                "repetition-window",
                "seed",
                "special",
                "keep-special",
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
    pub prompt: Option<String>,
    pub prompt_file: Option<PathBuf>,
    pub suffix: Option<String>,
    pub suffix_file: Option<PathBuf>,
    pub max_new: Option<usize>,
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub repetition_window: Option<usize>,
    pub seed: Option<u64>,
    pub samples: Option<usize>,
    pub special: bool,
    pub keep_special: bool,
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
const SWITCHES: [&str; 2] = ["special", "keep-special"];

fn number<T: std::str::FromStr>(flag: &str, value: &str) -> Result<T, CliError> {
    value.parse().map_err(|_| CliError::usage(format!("`{value}` is not a number for --{flag}")))
}

/// Reads the arguments (without the program name).
///
/// # Errors
///
/// A usage error for an unknown command or flag, a flag the command does not take, a flag
/// with no value, a value that is not a number, or a flag given twice.
pub fn parse(args: &[String]) -> Result<Parsed, CliError> {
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
                return Err(CliError::usage(format!(
                    "unexpected argument `{arg}` (flags look like --name value)"
                )));
            }
            command = Some(Command::from_name(arg).ok_or_else(|| {
                CliError::usage(format!("unknown command `{arg}`; `midman help` lists them"))
            })?);
            continue;
        };
        let (name, inline) = match long.split_once('=') {
            Some((name, value)) => (name, Some(value.to_string())),
            None => (long, None),
        };
        let Some(known) = ALL_FLAGS.iter().find(|f| **f == name) else {
            return Err(CliError::usage(format!("unknown flag `--{name}`")));
        };
        if seen.iter().any(|s| s == known) {
            return Err(CliError::usage(format!("--{known} is given twice")));
        }
        seen.push((*known).to_string());
        if SWITCHES.contains(known) {
            if inline.is_some() {
                return Err(CliError::usage(format!("--{known} takes no value")));
            }
            match *known {
                "special" => flags.special = true,
                _ => flags.keep_special = true,
            }
            continue;
        }
        let value = match inline {
            Some(value) => value,
            None => {
                let value = args
                    .get(at)
                    .ok_or_else(|| CliError::usage(format!("--{known} needs a value")))?
                    .clone();
                at += 1;
                value
            }
        };
        match *known {
            "weights" => flags.weights = Some(PathBuf::from(value)),
            "tokenizer" => flags.tokenizer = Some(PathBuf::from(value)),
            "preset" => {
                flags.preset =
                    Some(value.parse::<Preset>().map_err(|e| CliError::usage(e.to_string()))?);
            }
            "prompt" => flags.prompt = Some(value),
            "prompt-file" => flags.prompt_file = Some(PathBuf::from(value)),
            "suffix" => flags.suffix = Some(value),
            "suffix-file" => flags.suffix_file = Some(PathBuf::from(value)),
            "max-new" => flags.max_new = Some(number(known, &value)?),
            "temperature" => flags.temperature = Some(number(known, &value)?),
            "top-k" => flags.top_k = Some(number(known, &value)?),
            "top-p" => flags.top_p = Some(number(known, &value)?),
            "repetition-penalty" => flags.repetition_penalty = Some(number(known, &value)?),
            "repetition-window" => flags.repetition_window = Some(number(known, &value)?),
            "seed" => flags.seed = Some(number(known, &value)?),
            _ => flags.samples = Some(number(known, &value)?),
        }
    }
    if want_version {
        return Ok(Parsed { json, command: Command::Version, flags: Flags::default() });
    }
    // `midman`, `midman --help` and `midman info --help` all list the commands.
    let command = match command {
        Some(command) if !want_help => command,
        _ => return Ok(Parsed { json, command: Command::Help, flags: Flags::default() }),
    };
    for flag in &seen {
        if !command.allowed().iter().any(|a| a == flag) {
            return Err(CliError::usage(format!(
                "--{flag} is not a flag of `{}`; `midman help` lists them",
                command.name()
            )));
        }
    }
    Ok(Parsed { json, command, flags })
}

/// Every flag with a name, in the order `help` lists them.
pub const ALL_FLAGS: [&str; 17] = [
    "weights",
    "tokenizer",
    "preset",
    "prompt",
    "prompt-file",
    "suffix",
    "suffix-file",
    "max-new",
    "temperature",
    "top-k",
    "top-p",
    "repetition-penalty",
    "repetition-window",
    "seed",
    "samples",
    "special",
    "keep-special",
];
