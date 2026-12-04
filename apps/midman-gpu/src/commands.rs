// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "commands.rs"
// ============================================================================
//! The command line: `probe`, `help`, `version`, parsed by hand like the other programs
//! (`docs/mid-cli.md` of mid-engine): `--json` gives one JSON document on one line with
//! `schema`, `command` and `ok`; exit codes are 0 done, 1 the thing asked failed (a kernel gave
//! a wrong answer), 2 usage, 3 environment (no CUDA, no card).

use crate::kernels::KERNELS;
use crate::probe::{Shape, SHAPES};
use midman_tools::json::{to_json, Value};
use std::io::Write;

/// The version of the JSON reports.
const SCHEMA: i64 = 1;

/// How long each measurement runs at least, in milliseconds, unless `--min-ms` says otherwise.
const MIN_MS: f64 = 300.0;

/// Why a command ended without finishing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuError {
    /// The exit code: 1 the thing asked failed, 2 usage, 3 environment.
    pub code: u8,
    /// The name of the kind in JSON reports.
    pub kind: &'static str,
    /// What went wrong.
    pub message: String,
}

impl GpuError {
    fn usage(message: impl Into<String>) -> GpuError {
        GpuError { code: 2, kind: "usage", message: message.into() }
    }

    fn environment(message: impl Into<String>) -> GpuError {
        GpuError { code: 3, kind: "environment", message: message.into() }
    }

    #[cfg(feature = "cuda")]
    fn failed(message: impl Into<String>) -> GpuError {
        GpuError { code: 1, kind: "failed", message: message.into() }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Version,
    Probe,
}

impl Command {
    fn name(&self) -> &'static str {
        match self {
            Command::Help => "help",
            Command::Version => "version",
            Command::Probe => "probe",
        }
    }
}

#[derive(Debug, Default, PartialEq)]
struct Flags {
    json: bool,
    skip_cpu: bool,
    min_ms: Option<f64>,
    shapes: Option<String>,
}

fn parse(args: &[String]) -> Result<(Command, Flags), GpuError> {
    let Some(first) = args.first() else {
        return Ok((Command::Help, Flags::default()));
    };
    let command = match first.as_str() {
        "help" | "--help" | "-h" => Command::Help,
        "version" | "--version" => Command::Version,
        "probe" => Command::Probe,
        other => {
            return Err(GpuError::usage(format!(
                "unknown command `{other}`; try `midman-gpu help`"
            )))
        }
    };
    let allowed: &[&str] = match command {
        Command::Probe => &["json", "skip-cpu", "min-ms", "shapes"],
        _ => &["json"],
    };
    let mut flags = Flags::default();
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        let Some(name) = arg.strip_prefix("--") else {
            return Err(GpuError::usage(format!("unexpected argument `{arg}`")));
        };
        if !allowed.contains(&name) {
            return Err(GpuError::usage(format!("`{}` does not take --{name}", command.name())));
        }
        match name {
            "json" => flags.json = true,
            "skip-cpu" => flags.skip_cpu = true,
            _ => {
                let value = rest
                    .next()
                    .ok_or_else(|| GpuError::usage(format!("--{name} needs a value")))?;
                match name {
                    "min-ms" => {
                        flags.min_ms = Some(value.parse().map_err(|_| {
                            GpuError::usage(format!("--min-ms is `{value}`, not a number"))
                        })?);
                    }
                    _ => flags.shapes = Some(value.clone()),
                }
            }
        }
    }
    Ok((command, flags))
}

/// The shapes `--shapes` names (a comma-separated list of labels), or all of them.
fn selected_shapes(flags: &Flags) -> Result<Vec<Shape>, GpuError> {
    let Some(list) = &flags.shapes else {
        return Ok(SHAPES.to_vec());
    };
    let mut chosen = Vec::new();
    for label in list.split(',') {
        let shape = SHAPES.iter().find(|s| s.label == label).ok_or_else(|| {
            let known: Vec<&str> = SHAPES.iter().map(|s| s.label).collect();
            GpuError::usage(format!(
                "--shapes names `{label}`, which is not one of {}",
                known.join(", ")
            ))
        })?;
        if !chosen.contains(shape) {
            chosen.push(*shape);
        }
    }
    Ok(chosen)
}

fn text(s: &str) -> Value {
    Value::String(s.to_string())
}

fn report(command: &str, ok: bool, fields: Vec<(String, Value)>) -> Value {
    let mut members = vec![
        ("schema".to_string(), Value::Int(SCHEMA)),
        ("command".to_string(), text(command)),
        ("ok".to_string(), Value::Bool(ok)),
    ];
    members.extend(fields);
    Value::Object(members)
}

fn emit(out: &mut dyn Write, value: &Value) -> Result<(), GpuError> {
    writeln!(out, "{}", to_json(value))
        .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))
}

/// Runs the command line `args` (without the program name) and returns the exit code.
///
/// Text goes to `out` (or with `--json` one JSON document on one line); progress and errors go
/// to `err`.
pub fn run(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let json_asked = args.iter().any(|a| a == "--json");
    let (command, flags) = match parse(args) {
        Ok(parsed) => parsed,
        Err(e) => return fail("gpu", json_asked, &e, out, err),
    };
    let result = match command {
        Command::Help => help(flags.json, out).map(|()| 0),
        Command::Version => version(flags.json, out).map(|()| 0),
        Command::Probe => probe(&flags, out, err),
    };
    match result {
        Ok(code) => code,
        Err(e) => fail(command.name(), flags.json, &e, out, err),
    }
}

fn fail(
    command: &str,
    json: bool,
    error: &GpuError,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> u8 {
    if json {
        let body = Value::Object(vec![
            ("kind".to_string(), text(error.kind)),
            ("message".to_string(), text(&error.message)),
        ]);
        let value = report(command, false, vec![("error".to_string(), body)]);
        let _ = writeln!(out, "{}", to_json(&value));
    } else {
        let _ = writeln!(err, "midman-gpu {command}: {}", error.message);
    }
    error.code
}

fn help(json: bool, out: &mut dyn Write) -> Result<(), GpuError> {
    if json {
        let commands = Value::Array(
            [
                ("probe", "time hand-written CUDA matrix-product kernels against the CPU kernel"),
                ("help", "this page"),
                ("version", "print the version"),
            ]
            .iter()
            .map(|(name, what)| {
                Value::Object(vec![
                    ("name".to_string(), text(name)),
                    ("what".to_string(), text(what)),
                ])
            })
            .collect(),
        );
        return emit(out, &report("help", true, vec![("commands".to_string(), commands)]));
    }
    let mut page = String::from("midman-gpu: what is a free GPU worth to MidMan?\n\nUsage: midman-gpu <command> [flags]\n\nCommands:\n");
    page.push_str("  probe    time hand-written CUDA matrix-product kernels on the matrices of MidMan's models\n");
    page.push_str("           and compare them with the CPU kernel (needs a build with --features cuda and an NVIDIA GPU)\n");
    page.push_str("  help     this page\n  version  print the version\n\n");
    page.push_str("probe flags:\n");
    page.push_str("  --shapes A,B    only these shapes (");
    page.push_str(&SHAPES.iter().map(|s| s.label).collect::<Vec<_>>().join(", "));
    page.push_str("); default all\n");
    page.push_str("  --min-ms N      time each measurement for at least this many milliseconds (default 300)\n");
    page.push_str("  --skip-cpu      do not time the CPU kernel\n");
    page.push_str("  --json          one JSON document on one line\n\n");
    page.push_str(
        "Exit codes: 0 done, 1 a kernel gave a wrong answer, 2 usage error, 3 no CUDA or no GPU.\n",
    );
    out.write_all(page.as_bytes())
        .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))
}

fn version(json: bool, out: &mut dyn Write) -> Result<(), GpuError> {
    let version = env!("CARGO_PKG_VERSION");
    if json {
        return emit(out, &report("version", true, vec![("version".to_string(), text(version))]));
    }
    writeln!(out, "midman-gpu {version}")
        .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))
}

fn probe(flags: &Flags, out: &mut dyn Write, err: &mut dyn Write) -> Result<u8, GpuError> {
    let min_ms = flags.min_ms.unwrap_or(MIN_MS);
    if !(min_ms.is_finite() && (1.0..=60_000.0).contains(&min_ms)) {
        return Err(GpuError::usage(format!("--min-ms is {min_ms}, not from 1 to 60000")));
    }
    let shapes = selected_shapes(flags)?;
    probe_with_cuda(flags, min_ms, &shapes, out, err)
}

#[cfg(not(feature = "cuda"))]
fn probe_with_cuda(
    _flags: &Flags,
    _min_ms: f64,
    _shapes: &[Shape],
    _out: &mut dyn Write,
    _err: &mut dyn Write,
) -> Result<u8, GpuError> {
    Err(GpuError::environment(
        "midman-gpu was built without the cuda feature: build it with `cargo build --release -p midman-gpu --features cuda`",
    ))
}

#[cfg(feature = "cuda")]
fn probe_with_cuda(
    flags: &Flags,
    min_ms: f64,
    shapes: &[Shape],
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<u8, GpuError> {
    use crate::probe::{cpu_gflops, Findings};
    let gpu = crate::gpu::open().map_err(GpuError::environment)?;
    let device = gpu.name().map_err(GpuError::environment)?;
    let capability = gpu.capability().map_err(GpuError::environment)?;
    if !flags.json {
        let _ = writeln!(
            err,
            "device: {device} (compute capability {}.{}), {} kernels",
            capability.0,
            capability.1,
            KERNELS.len()
        );
    }
    let mut findings = Findings { device, capability, rows: Vec::new(), cpu: Vec::new() };
    for shape in shapes {
        let rows = crate::gpu::run_shape(&gpu, shape, min_ms).map_err(GpuError::failed)?;
        findings.rows.extend(rows);
        if !flags.skip_cpu {
            let cpu = cpu_gflops(shape).map_err(GpuError::failed)?;
            findings.cpu.push((shape.label, cpu));
        }
        if !flags.json {
            let _ = writeln!(err, "{} done", shape.label);
        }
    }
    let ok = findings.all_correct();
    if flags.json {
        let mut fields = match findings.json() {
            Value::Object(members) => members,
            other => vec![("findings".to_string(), other)],
        };
        fields.push(("min_ms".to_string(), Value::Float(min_ms)));
        emit(out, &report("probe", ok, fields))?;
    } else {
        out.write_all(findings.text().as_bytes())
            .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))?;
        if !ok {
            let _ =
                writeln!(err, "midman-gpu probe: a kernel gave a wrong answer (see WRONG above)");
        }
    }
    Ok(u8::from(!ok))
}

#[cfg(not(feature = "cuda"))]
#[allow(dead_code)]
fn kernel_count() -> usize {
    KERNELS.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(list: &[&str]) -> Vec<String> {
        list.iter().map(|a| (*a).to_string()).collect()
    }

    #[test]
    fn commands_and_flags_are_read_and_mistakes_are_named() {
        assert_eq!(parse(&args(&[])).unwrap().0, Command::Help);
        assert_eq!(parse(&args(&["--version"])).unwrap().0, Command::Version);
        let (command, flags) = parse(&args(&[
            "probe",
            "--json",
            "--skip-cpu",
            "--min-ms",
            "50",
            "--shapes",
            "mini_up,square_1024",
        ]))
        .unwrap();
        assert_eq!(command, Command::Probe);
        assert_eq!(
            flags,
            Flags {
                json: true,
                skip_cpu: true,
                min_ms: Some(50.0),
                shapes: Some("mini_up,square_1024".to_string())
            }
        );
        let message = |list: &[&str]| parse(&args(list)).unwrap_err().message;
        assert!(message(&["frobnicate"]).contains("unknown command `frobnicate`"));
        assert!(message(&["probe", "stray"]).contains("unexpected argument `stray`"));
        assert!(message(&["version", "--skip-cpu"]).contains("`version` does not take --skip-cpu"));
        assert!(message(&["probe", "--min-ms"]).contains("--min-ms needs a value"));
        assert!(
            message(&["probe", "--min-ms", "soon"]).contains("--min-ms is `soon`, not a number")
        );
        assert_eq!(parse(&args(&["probe", "--bogus"])).unwrap_err().code, 2);
    }

    #[test]
    fn shapes_are_chosen_by_label_once_each_and_unknown_ones_are_refused() {
        let all = selected_shapes(&Flags::default()).unwrap();
        assert_eq!(all.len(), SHAPES.len());
        let flags = Flags {
            shapes: Some("square_1024,mini_up,square_1024".to_string()),
            ..Flags::default()
        };
        let chosen = selected_shapes(&flags).unwrap();
        assert_eq!(chosen.iter().map(|s| s.label).collect::<Vec<_>>(), ["square_1024", "mini_up"]);
        let flags = Flags { shapes: Some("mini_up,nothing".to_string()), ..Flags::default() };
        let error = selected_shapes(&flags).unwrap_err();
        assert!(
            error.message.contains("`nothing`") && error.message.contains("mini_head"),
            "{}",
            error.message
        );
        assert_eq!(error.code, 2);
    }

    #[test]
    fn the_kernel_count_is_what_the_help_and_probe_talk_about() {
        assert_eq!(KERNELS.len(), 3);
    }
}
