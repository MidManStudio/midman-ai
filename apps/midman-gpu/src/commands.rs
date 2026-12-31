// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "commands.rs"
// ============================================================================
//! The command line: `probe`, `step`, `train`, `help`, `version`, parsed by hand like the other programs
//! (`docs/mid-cli.md` of mid-engine): `--json` gives one JSON document on one line with
//! `schema`, `command` and `ok`; exit codes are 0 done, 1 the thing asked failed (a kernel gave
//! a wrong answer), 2 usage, 3 environment (no CUDA, no card).

use crate::check::Spec;
use crate::kernels::KERNELS;
use crate::probe::{Shape, SHAPES};
use midman_model_config::Preset;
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
    pub(crate) fn usage(message: impl Into<String>) -> GpuError {
        GpuError { code: 2, kind: "usage", message: message.into() }
    }

    pub(crate) fn environment(message: impl Into<String>) -> GpuError {
        GpuError { code: 3, kind: "environment", message: message.into() }
    }

    pub(crate) fn failed(message: impl Into<String>) -> GpuError {
        GpuError { code: 1, kind: "failed", message: message.into() }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Command {
    Help,
    Version,
    Probe,
    Step,
}

impl Command {
    fn name(&self) -> &'static str {
        match self {
            Command::Help => "help",
            Command::Version => "version",
            Command::Probe => "probe",
            Command::Step => "step",
        }
    }
}

#[derive(Debug, Default, PartialEq)]
struct Flags {
    json: bool,
    skip_cpu: bool,
    min_ms: Option<f64>,
    shapes: Option<String>,
    preset: Option<String>,
    vocab: Option<usize>,
    batch: Option<usize>,
    seq: Option<usize>,
    steps: Option<usize>,
    profile_steps: Option<usize>,
    seed: Option<u64>,
    lr: Option<f32>,
}

fn parse(args: &[String]) -> Result<(Command, Flags), GpuError> {
    let Some(first) = args.first() else {
        return Ok((Command::Help, Flags::default()));
    };
    let command = match first.as_str() {
        "help" | "--help" | "-h" => Command::Help,
        "version" | "--version" => Command::Version,
        "probe" => Command::Probe,
        "step" => Command::Step,
        other => {
            return Err(GpuError::usage(format!(
                "unknown command `{other}`; try `midman-gpu help`"
            )))
        }
    };
    let allowed: &[&str] = match command {
        Command::Probe => &["json", "skip-cpu", "min-ms", "shapes"],
        Command::Step => {
            &["json", "preset", "vocab", "batch", "seq", "steps", "profile-steps", "seed", "lr"]
        }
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
                    "shapes" => flags.shapes = Some(value.clone()),
                    "preset" => flags.preset = Some(value.clone()),
                    "vocab" => flags.vocab = Some(number(name, value)?),
                    "batch" => flags.batch = Some(number(name, value)?),
                    "seq" => flags.seq = Some(number(name, value)?),
                    "steps" => flags.steps = Some(number(name, value)?),
                    "profile-steps" => flags.profile_steps = Some(number(name, value)?),
                    "seed" => flags.seed = Some(number(name, value)?),
                    _ => flags.lr = Some(number(name, value)?),
                }
            }
        }
    }
    Ok((command, flags))
}

/// A number flag's value, or a usage error naming the flag.
fn number<T: std::str::FromStr>(name: &str, value: &str) -> Result<T, GpuError> {
    value.parse().map_err(|_| GpuError::usage(format!("--{name} is `{value}`, not a number")))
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
    if args.first().map(String::as_str) == Some("train") {
        return match train(&args[1..], out, err) {
            Ok(code) => code,
            Err(e) => fail("train", json_asked, &e, out, err),
        };
    }
    let (command, flags) = match parse(args) {
        Ok(parsed) => parsed,
        Err(e) => return fail("gpu", json_asked, &e, out, err),
    };
    let result = match command {
        Command::Help => help(flags.json, out).map(|()| 0),
        Command::Version => version(flags.json, out).map(|()| 0),
        Command::Probe => probe(&flags, out, err),
        Command::Step => step(&flags, out, err),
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
                ("probe", "time our CUDA matrix-product kernels against NVIDIA's and the CPU's"),
                (
                    "step",
                    "check a whole training step on the GPU against the CPU model, and time it",
                ),
                ("train", "train a model on the GPU over token shards, as the CPU trainer does"),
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
    page.push_str("  probe    time hand-written CUDA matrix-product kernels on the products of a Mini training step,\n");
    page.push_str("           beside NVIDIA's cuBLAS and the CPU kernel (needs a build with --features cuda and an NVIDIA GPU)\n");
    page.push_str("  step     run MidMan's whole training step on the GPU: compare the loss, the gradient norm and the\n");
    page.push_str("           gradient of every parameter with the CPU model's, then time steps (needs --features cuda)\n");
    page.push_str("  train    train a model on the GPU over token shards: the CPU trainer's data, schedule, state file\n");
    page.push_str(
        "           and weights, so a run can move between the two (needs --features cuda)\n",
    );
    page.push_str("  help     this page\n  version  print the version\n\n");
    page.push_str("probe flags:\n");
    page.push_str("  --shapes A,B    only these shapes (");
    page.push_str(&SHAPES.iter().map(|s| s.label).collect::<Vec<_>>().join(", "));
    page.push_str("); default all\n");
    page.push_str("  --min-ms N      time each measurement for at least this many milliseconds (default 300)\n");
    page.push_str("  --skip-cpu      do not time the CPU kernel\n");
    page.push_str("  --json          one JSON document on one line\n\n");
    page.push_str("step flags:\n");
    page.push_str("  --preset NAME   the model: smoke, tiny, mini or small (default mini)\n");
    page.push_str("  --vocab N       the vocabulary (default the preset's)\n");
    page.push_str("  --batch N       sequences in a batch (default 8)\n");
    page.push_str("  --seq N         tokens in a sequence (default 256)\n");
    page.push_str("  --steps N       steps to time after the compared one (default 20)\n");
    page.push_str("  --profile-steps N  steps run afterwards with a wait after every launch, to say where the\n");
    page.push_str("                  time goes, kernel by kernel (default 3, 0 for none)\n");
    page.push_str("  --lr X          learning rate of the timed steps (default 0.003)\n");
    page.push_str("  --seed N        seed of the weights and the batch (default 1)\n");
    page.push_str("  --json          one JSON document on one line\n\n");
    page.push_str("train flags (see `midman-training`'s train example, which they copy):\n");
    page.push_str(
        "  --shards DIR --out DIR --preset NAME --steps N --batch N --seq N   required\n",
    );
    page.push_str(
        "  --eval-shards DIR, --eval-set NAME=DIR   held-out data; --eval-every, --eval-batches\n",
    );
    page.push_str("  --minutes M      stop after saving when this many minutes have passed\n");
    page.push_str("  --resume         continue the run in --out; with --anneal-steps N finish it with a decay\n");
    page.push_str("  --seed, --max-lr, --min-lr, --warmup, --weight-decay, --clip, --save-every, --log-every, --json\n\n");
    page.push_str(
        "Exit codes: 0 done, 1 a kernel or the step gave a wrong answer or the run failed, 2 usage error, 3 no CUDA or no GPU.\n",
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
    let notes = gpu.without_cublas().map(str::to_string).into_iter().collect();
    let mut findings = Findings { device, capability, rows: Vec::new(), cpu: Vec::new(), notes };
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

/// The check's settings from the flags, or a usage error.
fn step_spec(flags: &Flags) -> Result<Spec, GpuError> {
    let preset = match &flags.preset {
        Some(name) => name
            .parse::<Preset>()
            .map_err(|e| GpuError::usage(format!("--preset is `{name}`: {e}")))?,
        None => Preset::Mini,
    };
    if !matches!(preset, Preset::Smoke | Preset::Tiny | Preset::Mini | Preset::Small) {
        return Err(GpuError::usage(format!(
            "--preset {} is too big for the check, which also builds the model on the CPU: smoke, tiny, mini or small",
            preset.name()
        )));
    }
    let defaults = Spec::default();
    let spec = Spec {
        preset,
        vocab: flags.vocab,
        batch: flags.batch.unwrap_or(defaults.batch),
        seq: flags.seq.unwrap_or(defaults.seq),
        steps: flags.steps.unwrap_or(defaults.steps),
        seed: flags.seed.unwrap_or(defaults.seed),
        lr: flags.lr.unwrap_or(defaults.lr),
        profile_steps: flags.profile_steps.unwrap_or(defaults.profile_steps),
    };
    spec.validate().map_err(|e| GpuError::usage(e.to_string()))?;
    Ok(spec)
}

fn step(flags: &Flags, out: &mut dyn Write, err: &mut dyn Write) -> Result<u8, GpuError> {
    let spec = step_spec(flags)?;
    step_with_cuda(flags, &spec, out, err)
}

#[cfg(not(feature = "cuda"))]
fn step_with_cuda(
    _flags: &Flags,
    _spec: &Spec,
    _out: &mut dyn Write,
    _err: &mut dyn Write,
) -> Result<u8, GpuError> {
    Err(GpuError::environment(
        "midman-gpu was built without the cuda feature: build it with `cargo build --release -p midman-gpu --features cuda`",
    ))
}

#[cfg(feature = "cuda")]
fn step_with_cuda(
    flags: &Flags,
    spec: &Spec,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<u8, GpuError> {
    let device = crate::cuda_device::CudaDevice::open().map_err(GpuError::environment)?;
    let name = device.name().to_string();
    let capability = device.capability();
    if !flags.json {
        let _ = writeln!(
            err,
            "device: {name} (compute capability {}.{}); building the model and running the check",
            capability.0, capability.1
        );
    }
    let findings =
        crate::check::run(device, &name, spec).map_err(|e| GpuError::failed(e.to_string()))?;
    let ok = findings.correct();
    if flags.json {
        let mut fields = findings.json();
        fields.push((
            "capability".to_string(),
            Value::Object(vec![
                ("major".to_string(), Value::Int(i64::from(capability.0))),
                ("minor".to_string(), Value::Int(i64::from(capability.1))),
            ]),
        ));
        emit(out, &report("step", ok, fields))?;
    } else {
        out.write_all(findings.text().as_bytes())
            .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))?;
        if !ok {
            let _ = writeln!(
                err,
                "midman-gpu step: the device does not train the model right (see WRONG above)"
            );
        }
    }
    Ok(u8::from(!ok))
}

/// `midman-gpu train`: reads the flags, then runs on the card.
fn train(args: &[String], out: &mut dyn Write, err: &mut dyn Write) -> Result<u8, GpuError> {
    let parsed = crate::train::parse_args(args)?;
    train_with_cuda(&parsed, out, err)
}

#[cfg(not(feature = "cuda"))]
fn train_with_cuda(
    _args: &crate::train::TrainArgs,
    _out: &mut dyn Write,
    _err: &mut dyn Write,
) -> Result<u8, GpuError> {
    Err(GpuError::environment(
        "midman-gpu was built without the cuda feature: build it with `cargo build --release -p midman-gpu --features cuda`",
    ))
}

#[cfg(feature = "cuda")]
fn train_with_cuda(
    args: &crate::train::TrainArgs,
    out: &mut dyn Write,
    err: &mut dyn Write,
) -> Result<u8, GpuError> {
    let mut devices = Vec::with_capacity(args.devices);
    for index in 0..args.devices {
        devices.push(
            crate::cuda_device::CudaDevice::open_index(index).map_err(GpuError::environment)?,
        );
    }
    let name = device_names(&devices);
    for (index, device) in devices.iter().enumerate() {
        let capability = device.capability();
        let _ = writeln!(
            err,
            "device {index}: {} (compute capability {}.{})",
            device.name(),
            capability.0,
            capability.1
        );
    }
    let summary = crate::train::run_on(devices, &name, args, err)?;
    let tokens_per_step = args.batch * args.seq;
    if args.json {
        emit(out, &report("train", true, summary.json(tokens_per_step)))?;
    } else {
        out.write_all(summary.text(tokens_per_step).as_bytes())
            .map_err(|e| GpuError::environment(format!("cannot write the output: {e}")))?;
    }
    Ok(0)
}

/// The cards' names for the report: the name once if they are all the same card, with the
/// number (`Tesla T4 x 2`), and the names one after the other otherwise.
#[cfg(feature = "cuda")]
fn device_names(devices: &[crate::cuda_device::CudaDevice]) -> String {
    let names: Vec<&str> = devices.iter().map(|d| d.name()).collect();
    names_text(&names)
}

/// See `device_names`.
#[cfg(any(feature = "cuda", test))]
fn names_text(names: &[&str]) -> String {
    if names.len() > 1 && names.iter().all(|n| *n == names[0]) {
        format!("{} x {}", names[0], names.len())
    } else {
        names.join(" + ")
    }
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
    fn the_cards_are_named_once_with_their_number_when_they_are_the_same() {
        assert_eq!(names_text(&["Tesla T4"]), "Tesla T4");
        assert_eq!(names_text(&["Tesla T4", "Tesla T4"]), "Tesla T4 x 2");
        assert_eq!(names_text(&["Tesla T4", "Tesla T4", "Tesla T4"]), "Tesla T4 x 3");
        assert_eq!(names_text(&["Tesla T4", "Tesla P100"]), "Tesla T4 + Tesla P100");
        assert_eq!(names_text(&["A", "B", "A"]), "A + B + A");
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
                shapes: Some("mini_up,square_1024".to_string()),
                ..Flags::default()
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
    fn the_step_command_reads_its_own_flags_and_refuses_the_probes() {
        let (command, flags) = parse(&args(&[
            "step",
            "--preset",
            "small",
            "--vocab",
            "500",
            "--batch",
            "4",
            "--seq",
            "128",
            "--steps",
            "7",
            "--profile-steps",
            "2",
            "--seed",
            "9",
            "--lr",
            "0.01",
            "--json",
        ]))
        .unwrap();
        assert_eq!(command, Command::Step);
        assert_eq!(command.name(), "step");
        assert_eq!(
            flags,
            Flags {
                json: true,
                preset: Some("small".to_string()),
                vocab: Some(500),
                batch: Some(4),
                seq: Some(128),
                steps: Some(7),
                profile_steps: Some(2),
                seed: Some(9),
                lr: Some(0.01),
                ..Flags::default()
            }
        );
        let message = |list: &[&str]| parse(&args(list)).unwrap_err().message;
        assert!(message(&["step", "--shapes", "mini_up"]).contains("`step` does not take --shapes"));
        assert!(message(&["probe", "--batch", "2"]).contains("`probe` does not take --batch"));
        assert!(message(&["step", "--batch", "many"]).contains("--batch is `many`, not a number"));
        assert!(message(&["step", "--lr", "fast"]).contains("--lr is `fast`"));
        assert!(message(&["step", "--seed", "-1"]).contains("--seed is `-1`"));
        assert!(message(&["step", "--steps"]).contains("--steps needs a value"));
        assert!(message(&["step", "--profile-steps", "x"])
            .contains("--profile-steps is `x`, not a number"));
        assert!(message(&["probe", "--profile-steps", "1"])
            .contains("`probe` does not take --profile-steps"));
    }

    #[test]
    fn the_check_is_made_from_the_flags_and_every_mistake_is_a_usage_error() {
        let spec = step_spec(&Flags::default()).unwrap();
        assert_eq!(spec, Spec::default());
        assert_eq!((spec.preset, spec.batch, spec.seq, spec.steps), (Preset::Mini, 8, 256, 20));
        let flags = Flags {
            preset: Some("TINY".to_string()),
            vocab: Some(300),
            batch: Some(2),
            seq: Some(16),
            steps: Some(3),
            profile_steps: Some(0),
            seed: Some(5),
            lr: Some(0.5),
            ..Flags::default()
        };
        let spec = step_spec(&flags).unwrap();
        assert_eq!(
            spec,
            Spec {
                preset: Preset::Tiny,
                vocab: Some(300),
                batch: 2,
                seq: 16,
                steps: 3,
                seed: 5,
                lr: 0.5,
                profile_steps: 0,
            }
        );
        let refused = |flags: Flags, what: &str| {
            let error = step_spec(&flags).unwrap_err();
            assert_eq!(error.code, 2);
            assert!(error.message.contains(what), "{what}: {}", error.message);
        };
        refused(
            Flags { preset: Some("huge".to_string()), ..Flags::default() },
            "--preset is `huge`",
        );
        refused(
            Flags { preset: Some("base".to_string()), ..Flags::default() },
            "too big for the check",
        );
        refused(
            Flags { preset: Some("large".to_string()), ..Flags::default() },
            "too big for the check",
        );
        refused(Flags { batch: Some(0), ..Flags::default() }, "at least 1");
        refused(Flags { steps: Some(0), ..Flags::default() }, "timed steps is 0");
        refused(Flags { lr: Some(0.0), ..Flags::default() }, "learning rate");
        for name in ["smoke", "tiny", "mini", "small"] {
            assert!(
                step_spec(&Flags { preset: Some(name.to_string()), ..Flags::default() }).is_ok(),
                "{name}"
            );
        }
    }

    #[test]
    fn the_kernel_count_is_what_the_help_and_probe_talk_about() {
        assert_eq!(KERNELS.len(), 3);
    }
}
