// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "commands.rs"
// ============================================================================
//! The command line: `probe`, `help`, `version`. Exit 0 done, 1 a result was wrong or a
//! program failed, 2 usage, 3 the environment (no plugin, no device).

use crate::pjrt::Plugin;
use crate::probe::{self, Report, Row, Settings};
use crate::programs::{Shape, SHAPES};
use midman_tools::json::{to_json, Value};
use std::io::Write;

const HELP: &str = "midman-tpu: what the model's matrix products run at on a PJRT device

  midman-tpu probe --plugin PATH [--gflop N] [--repeat N] [--only NAMES] [--json]
  midman-tpu help
  midman-tpu version

  --plugin PATH   the PJRT plugin (libtpu.so on a TPU)
  --gflop N       billions of operations in one timed run (default 2000)
  --repeat N      timed runs of each program; the middle time counts (default 5)
  --only NAMES    only these shapes, comma separated: small, mini-ff-up, mini-ff-down,
                  mini-vocab, big-ff-up, big-vocab, square
  --json          one JSON document on one line
";

/// The arguments of `probe`.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeArgs {
    /// The path of the plugin.
    pub plugin: String,
    /// What to run.
    pub settings: Settings,
    /// Whether the report is JSON.
    pub json: bool,
}

/// What the command line asks for.
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// Run the probe.
    Probe(ProbeArgs),
    /// Write the help text.
    Help,
    /// Write the version.
    Version,
}

fn shapes_named(names: &str) -> Result<Vec<Shape>, String> {
    let mut shapes = Vec::new();
    for name in names.split(',') {
        let Some(shape) = SHAPES.iter().find(|s| s.name == name) else {
            return Err(format!("`{name}` is not a shape"));
        };
        shapes.push(*shape);
    }
    Ok(shapes)
}

/// Reads the command line.
///
/// # Errors
///
/// A message that says what is wrong.
pub fn parse(args: &[String]) -> Result<Command, String> {
    let Some((first, rest)) = args.split_first() else {
        return Ok(Command::Help);
    };
    match first.as_str() {
        "help" | "--help" => return Ok(Command::Help),
        "version" | "--version" => return Ok(Command::Version),
        "probe" => {}
        other => return Err(format!("`{other}` is not a command")),
    }
    let mut plugin = None;
    let mut settings = Settings { gflop: 2000.0, repeat: 5, shapes: SHAPES.to_vec() };
    let mut json = false;
    let mut words = rest.iter();
    while let Some(word) = words.next() {
        if word == "--json" {
            json = true;
            continue;
        }
        let known = ["--plugin", "--gflop", "--repeat", "--only"];
        if !known.contains(&word.as_str()) {
            return Err(format!("`{word}` is not a flag of probe"));
        }
        let value = words.next().ok_or_else(|| format!("{word} needs a value"))?;
        match word.as_str() {
            "--plugin" => plugin = Some(value.clone()),
            "--gflop" => {
                settings.gflop = value
                    .parse()
                    .ok()
                    .filter(|g: &f64| g.is_finite() && *g > 0.0 && *g <= 1e6)
                    .ok_or_else(|| format!("--gflop is `{value}`, not above 0 up to 1000000"))?;
            }
            "--repeat" => {
                settings.repeat = value
                    .parse()
                    .ok()
                    .filter(|n| (1..=1000).contains(n))
                    .ok_or_else(|| format!("--repeat is `{value}`, not from 1 to 1000"))?;
            }
            _ => settings.shapes = shapes_named(value)?,
        }
    }
    let plugin = plugin.ok_or_else(|| "probe needs --plugin PATH".to_string())?;
    Ok(Command::Probe(ProbeArgs { plugin, settings, json }))
}

/// One line of the text report.
fn line(row: &Row) -> String {
    format!(
        "{:<13}{:>6}{:>6}{:>6}  {:<6}{:>6}{:>10.2}{:>10.0}  {}",
        row.shape.name,
        row.shape.rows,
        row.shape.inner,
        row.shape.cols,
        row.precision.name(),
        row.iterations,
        row.seconds * 1e3,
        row.gflops,
        if row.correct { "yes" } else { "NO" }
    )
}

/// The report as the JSON of the command-line convention.
pub fn to_value(report: &Report) -> Value {
    let int = |n: usize| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
    let text = |s: &str| Value::String(s.to_string());
    let rows = report
        .rows
        .iter()
        .map(|r| {
            Value::Object(vec![
                ("shape".to_string(), text(r.shape.name)),
                ("rows".to_string(), int(r.shape.rows)),
                ("inner".to_string(), int(r.shape.inner)),
                ("cols".to_string(), int(r.shape.cols)),
                ("precision".to_string(), text(r.precision.name())),
                ("iterations".to_string(), Value::Int(i64::from(r.iterations))),
                ("seconds".to_string(), Value::Float(r.seconds)),
                ("gflops".to_string(), Value::Float(r.gflops)),
                ("correct".to_string(), Value::Bool(r.correct)),
            ])
        })
        .collect();
    Value::Object(vec![
        ("schema".to_string(), Value::Int(1)),
        ("command".to_string(), text("probe")),
        ("ok".to_string(), Value::Bool(report.rows.iter().all(|r| r.correct))),
        ("platform".to_string(), text(&report.platform)),
        ("api_major".to_string(), Value::Int(i64::from(report.api.0))),
        ("api_minor".to_string(), Value::Int(i64::from(report.api.1))),
        ("devices".to_string(), int(report.devices)),
        ("results".to_string(), Value::Array(rows)),
    ])
}

/// Runs the command line and gives the exit code.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let command = match parse(args) {
        Ok(command) => command,
        Err(message) => {
            let _ = writeln!(err, "midman-tpu: {message}");
            return 2;
        }
    };
    let probe_args = match command {
        Command::Help => return u8::from(write!(out, "{HELP}").is_err()),
        Command::Version => {
            return u8::from(writeln!(out, "midman-tpu {}", env!("CARGO_PKG_VERSION")).is_err())
        }
        Command::Probe(probe_args) => probe_args,
    };
    let plugin = match Plugin::load(&probe_args.plugin) {
        Ok(plugin) => plugin,
        Err(message) => {
            let _ = writeln!(err, "midman-tpu: {message}");
            return 3;
        }
    };
    let mut done = 0;
    let report = probe::run(&plugin, &probe_args.settings, &mut |row| {
        done += 1;
        let _ = writeln!(err, "{}", line(row));
    });
    let report = match report {
        Ok(report) => report,
        Err(message) => {
            let _ = writeln!(err, "midman-tpu: {message}");
            // Nothing ran at all: the machine, not the program.
            return if done == 0 { 3 } else { 1 };
        }
    };
    let written = if probe_args.json {
        writeln!(out, "{}", to_json(&to_value(&report)))
    } else {
        let mut text = format!(
            "platform {}, PJRT API {}.{}, {} device(s), one used\n\
             shape          rows inner  cols  mode   iters    ms/run    GFLOP/s correct\n",
            report.platform, report.api.0, report.api.1, report.devices
        );
        for row in &report.rows {
            text.push_str(&line(row));
            text.push('\n');
        }
        write!(out, "{text}")
    };
    u8::from(written.is_err() || !report.rows.iter().all(|r| r.correct))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::programs::Precision;

    fn words(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_string()).collect()
    }

    #[test]
    fn probe_reads_its_flags_and_has_defaults() {
        let Command::Probe(p) = parse(&words(&["probe", "--plugin", "x.so"])).unwrap() else {
            panic!("probe")
        };
        assert_eq!((p.plugin.as_str(), p.json), ("x.so", false));
        assert_eq!((p.settings.gflop, p.settings.repeat, p.settings.shapes.len()), (2000.0, 5, 7));
        let all = [
            "probe",
            "--json",
            "--plugin",
            "y",
            "--gflop",
            "0.5",
            "--repeat",
            "3",
            "--only",
            "square,small",
        ];
        let Command::Probe(p) = parse(&words(&all)).unwrap() else { panic!("probe") };
        assert_eq!((p.json, p.settings.gflop, p.settings.repeat), (true, 0.5, 3));
        let names: Vec<&str> = p.settings.shapes.iter().map(|s| s.name).collect();
        assert_eq!(names, ["square", "small"]);
        assert_eq!(parse(&[]), Ok(Command::Help));
        assert_eq!(parse(&words(&["version"])), Ok(Command::Version));
    }

    #[test]
    fn every_mistake_is_named_and_is_usage() {
        for (args, part) in [
            (vec!["run"], "`run` is not a command"),
            (vec!["probe"], "needs --plugin"),
            (vec!["probe", "--plugin"], "--plugin needs a value"),
            (vec!["probe", "--fast"], "`--fast` is not a flag"),
            (vec!["probe", "--plugin", "x", "--gflop", "0"], "--gflop is `0`"),
            (vec!["probe", "--plugin", "x", "--gflop", "inf"], "--gflop is `inf`"),
            (vec!["probe", "--plugin", "x", "--gflop", "1000001"], "--gflop is `1000001`"),
            (vec!["probe", "--plugin", "x", "--repeat", "0"], "--repeat is `0`"),
            (vec!["probe", "--plugin", "x", "--repeat", "1001"], "--repeat is `1001`"),
            (vec!["probe", "--plugin", "x", "--only", "small,huge"], "`huge` is not a shape"),
        ] {
            let (mut out, mut err) = (Vec::new(), Vec::new());
            assert_eq!(run(&words(&args), &mut out, &mut err), 2, "{args:?}");
            let err = String::from_utf8(err).unwrap();
            assert!(err.contains(part), "{args:?}: {err}");
        }
    }

    #[test]
    fn a_plugin_that_cannot_load_is_the_environment() {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        let args = words(&["probe", "--plugin", "/no/plugin.so"]);
        assert_eq!(run(&args, &mut out, &mut err), 3);
        assert!(String::from_utf8(err).unwrap().contains("cannot load"));
        assert!(out.is_empty());
    }

    #[test]
    fn help_and_version_are_written() {
        let (mut out, mut err) = (Vec::new(), Vec::new());
        assert_eq!(run(&words(&["help"]), &mut out, &mut err), 0);
        assert!(String::from_utf8(out).unwrap().contains("--plugin PATH"));
        let mut out = Vec::new();
        assert_eq!(run(&words(&["version"]), &mut out, &mut err), 0);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!("midman-tpu {}\n", env!("CARGO_PKG_VERSION"))
        );
    }

    #[test]
    fn the_json_has_every_row_and_says_whether_all_are_right() {
        let row = Row {
            shape: SHAPES[0],
            precision: Precision::Exact,
            iterations: 3,
            seconds: 0.5,
            gflops: 8.0,
            correct: true,
        };
        let mut report = Report {
            platform: "cpu".to_string(),
            api: (0, 9),
            devices: 2,
            rows: vec![row.clone()],
        };
        let value = to_value(&report);
        assert_eq!(value.get("ok").and_then(Value::as_bool), Some(true));
        assert_eq!(value.get("devices").and_then(Value::as_i64), Some(2));
        let rows = value.get("results").and_then(Value::as_array).unwrap();
        assert_eq!(rows[0].get("precision").and_then(Value::as_str), Some("exact"));
        assert_eq!(rows[0].get("iterations").and_then(Value::as_i64), Some(3));
        report.rows.push(Row { correct: false, ..row });
        assert_eq!(to_value(&report).get("ok").and_then(Value::as_bool), Some(false));
    }
}
