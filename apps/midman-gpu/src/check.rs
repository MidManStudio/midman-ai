// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "check.rs"
// ============================================================================
//! The check that says whether a device trains a model right and how fast.
//!
//! [`run`] makes a model with the CPU model's own code, puts its weights on the device, and on
//! one batch compares the device with the CPU model: the loss before the step, the loss of the
//! step, the norm of the gradient and the gradient of every parameter. Then it trains on that
//! batch for a number of steps, timing them. A device that gets a kernel, a layout or a launch
//! wrong fails the comparison, and the timing says what a step costs. It is generic over
//! [`Device`], so the same function is tested on the CPU-backed device and run on a card.

use crate::device::Device;
use crate::step::{Hyper, Trainer, Weights};
use midman_foundation::{Error, Result, Rng};
use midman_model::MidManModel;
use midman_model_config::Preset;
use midman_nn::Module;
use midman_optim::{gather_gradients, global_norm};
use midman_tools::json::Value;
use std::time::Instant;

/// The optimiser settings of the check: those of the CPU trainer's usual run.
const HYPER: Hyper =
    Hyper { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, clip_norm: 1.0 };

/// The largest relative difference between the CPU's loss and the device's.
pub const LOSS_TOLERANCE: f32 = 1e-3;
/// The largest relative difference between the CPU's gradient norm and the device's.
pub const NORM_TOLERANCE: f32 = 1e-3;
/// The largest relative L2 difference, for any parameter, between the CPU's gradient and the
/// device's.
pub const GRADIENT_TOLERANCE: f32 = 2e-3;

/// What to check.
#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    /// The model's shape.
    pub preset: Preset,
    /// The vocabulary (the preset's own if `None`).
    pub vocab: Option<usize>,
    /// Sequences in a batch.
    pub batch: usize,
    /// Tokens in a sequence.
    pub seq: usize,
    /// Steps timed after the one that is compared.
    pub steps: usize,
    /// The seed of the weights and the batch.
    pub seed: u64,
    /// The learning rate of the timed steps.
    pub lr: f32,
}

impl Default for Spec {
    fn default() -> Spec {
        Spec {
            preset: Preset::Mini,
            vocab: None,
            batch: 8,
            seq: 256,
            steps: 20,
            seed: 1,
            lr: 0.003,
        }
    }
}

impl Spec {
    /// Checks the numbers.
    ///
    /// # Errors
    ///
    /// Returns an error naming the number that is not allowed.
    pub fn validate(&self) -> Result<()> {
        let bad = |what: String| Err(Error::invalid(format!("the step check: {what}")));
        if self.batch == 0 || self.seq == 0 {
            return bad("the batch and the sequence length must be at least 1".to_string());
        }
        if self.steps == 0 || self.steps > 100_000 {
            return bad(format!(
                "the number of timed steps is {}, not from 1 to 100000",
                self.steps
            ));
        }
        if !(self.lr.is_finite() && self.lr > 0.0) {
            return bad(format!("the learning rate {} is not above 0", self.lr));
        }
        if self.vocab == Some(0) {
            return bad("the vocabulary must be at least 1".to_string());
        }
        Ok(())
    }
}

/// What a check found.
#[derive(Debug, Clone, PartialEq)]
pub struct Findings {
    /// The device's name.
    pub device: String,
    /// The preset's name.
    pub preset: String,
    /// Parameters in the model.
    pub parameters: usize,
    /// The vocabulary.
    pub vocab: usize,
    /// Layers.
    pub layers: usize,
    /// Width of the model.
    pub d_model: usize,
    /// Query heads.
    pub heads: usize,
    /// Key/value heads.
    pub kv_heads: usize,
    /// Sequences in a batch.
    pub batch: usize,
    /// Tokens in a sequence.
    pub seq: usize,
    /// The loss of the CPU model on the first batch.
    pub loss_cpu: f32,
    /// The loss of the device on it, before any step.
    pub loss_gpu: f32,
    /// The loss the device's first step reported (the same batch, the same weights).
    pub loss_step: f32,
    /// The norm of the CPU's gradient.
    pub norm_cpu: f32,
    /// The norm of the device's gradient.
    pub norm_gpu: f32,
    /// The parameter whose gradient differs most, and the relative L2 difference.
    pub worst_gradient: (String, f32),
    /// Steps timed.
    pub steps: usize,
    /// Seconds the timed steps took in all.
    pub seconds: f64,
    /// The loss of the first step.
    pub first_loss: f32,
    /// The loss of the last timed step (the same batch every time, so it should fall).
    pub last_loss: f32,
}

/// `|a - b| / (1 + |b|)`.
fn relative(a: f32, b: f32) -> f32 {
    (a - b).abs() / (1.0 + b.abs())
}

impl Findings {
    /// Tokens in a batch.
    pub fn tokens_per_step(&self) -> usize {
        self.batch * self.seq
    }

    /// Milliseconds for one timed step.
    pub fn ms_per_step(&self) -> f64 {
        self.seconds * 1000.0 / self.steps as f64
    }

    /// Tokens trained on in a second.
    pub fn tokens_per_second(&self) -> f64 {
        (self.steps * self.tokens_per_step()) as f64 / self.seconds
    }

    /// An estimate of the arithmetic rate in GFLOP/s: six times the parameters times the tokens,
    /// over the time. It leaves out the attention's own products, so it is a little low.
    pub fn gflops(&self) -> f64 {
        6.0 * self.parameters as f64 * self.tokens_per_second() / 1e9
    }

    /// Whether the loss before the step and the loss of the step agree with the CPU's.
    pub fn losses_agree(&self) -> bool {
        relative(self.loss_gpu, self.loss_cpu) <= LOSS_TOLERANCE
            && relative(self.loss_step, self.loss_cpu) <= LOSS_TOLERANCE
    }

    /// Whether the norm of the gradient agrees.
    pub fn norms_agree(&self) -> bool {
        relative(self.norm_gpu, self.norm_cpu) <= NORM_TOLERANCE
    }

    /// Whether every gradient agrees.
    pub fn gradients_agree(&self) -> bool {
        self.worst_gradient.1 <= GRADIENT_TOLERANCE
    }

    /// Whether training on one batch brought its loss down (not asked of a single step).
    pub fn trains(&self) -> bool {
        self.last_loss.is_finite() && (self.steps < 2 || self.last_loss < self.first_loss)
    }

    /// Whether everything is right.
    pub fn correct(&self) -> bool {
        self.losses_agree() && self.norms_agree() && self.gradients_agree() && self.trains()
    }

    /// The findings as text for a person.
    pub fn text(&self) -> String {
        let mut out = format!("device: {}\n", self.device);
        out.push_str(&format!(
            "model: {}, {} parameters (vocabulary {}, {} layers, width {}, {} heads, {} key/value heads)\n",
            self.preset, self.parameters, self.vocab, self.layers, self.d_model, self.heads, self.kv_heads
        ));
        out.push_str(&format!(
            "batch: {} x {} = {} tokens\n\n",
            self.batch,
            self.seq,
            self.tokens_per_step()
        ));
        out.push_str("against the CPU model, on the first batch:\n");
        out.push_str(&format!(
            "  loss before the step  cpu {:.5}  device {:.5}  difference {:.1e} (limit {:.0e}){}\n",
            self.loss_cpu,
            self.loss_gpu,
            relative(self.loss_gpu, self.loss_cpu),
            LOSS_TOLERANCE,
            if self.losses_agree() { "" } else { "  WRONG" }
        ));
        out.push_str(&format!(
            "  loss of the step      cpu {:.5}  device {:.5}\n",
            self.loss_cpu, self.loss_step
        ));
        out.push_str(&format!(
            "  gradient norm         cpu {:.5}  device {:.5}  difference {:.1e} (limit {:.0e}){}\n",
            self.norm_cpu,
            self.norm_gpu,
            relative(self.norm_gpu, self.norm_cpu),
            NORM_TOLERANCE,
            if self.norms_agree() { "" } else { "  WRONG" }
        ));
        out.push_str(&format!(
            "  worst gradient        {} at {:.1e} (limit {:.0e}){}\n\n",
            self.worst_gradient.0,
            self.worst_gradient.1,
            GRADIENT_TOLERANCE,
            if self.gradients_agree() { "" } else { "  WRONG" }
        ));
        out.push_str(&format!(
            "timing: {} steps in {:.3} s: {:.1} ms a step, {:.0} tokens/s, about {:.0} GFLOP/s\n",
            self.steps,
            self.seconds,
            self.ms_per_step(),
            self.tokens_per_second(),
            self.gflops()
        ));
        out.push_str("  (six times the parameters times the tokens; the attention's own products are not counted)\n");
        out.push_str(&format!(
            "loss on the same batch every step: {:.4} -> {:.4}{}\n",
            self.first_loss,
            self.last_loss,
            if self.trains() { "" } else { "  DID NOT FALL" }
        ));
        out.push_str(&format!("result: {}\n", if self.correct() { "right" } else { "WRONG" }));
        out
    }

    /// The findings as a JSON object's members (the command adds `schema`, `command` and `ok`).
    pub fn json(&self) -> Vec<(String, Value)> {
        let int = |n: usize| Value::Int(i64::try_from(n).unwrap_or(i64::MAX));
        let float = |x: f32| Value::Float(f64::from(x));
        let object = |members: Vec<(&str, Value)>| {
            Value::Object(members.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
        };
        vec![
            ("device".to_string(), Value::String(self.device.clone())),
            (
                "model".to_string(),
                object(vec![
                    ("preset", Value::String(self.preset.clone())),
                    ("parameters", int(self.parameters)),
                    ("vocab", int(self.vocab)),
                    ("layers", int(self.layers)),
                    ("d_model", int(self.d_model)),
                    ("heads", int(self.heads)),
                    ("kv_heads", int(self.kv_heads)),
                ]),
            ),
            (
                "batch".to_string(),
                object(vec![
                    ("sequences", int(self.batch)),
                    ("tokens_each", int(self.seq)),
                    ("tokens", int(self.tokens_per_step())),
                ]),
            ),
            (
                "check".to_string(),
                object(vec![
                    ("loss_cpu", float(self.loss_cpu)),
                    ("loss_gpu", float(self.loss_gpu)),
                    ("loss_step", float(self.loss_step)),
                    ("loss_difference", float(relative(self.loss_gpu, self.loss_cpu))),
                    ("norm_cpu", float(self.norm_cpu)),
                    ("norm_gpu", float(self.norm_gpu)),
                    ("norm_difference", float(relative(self.norm_gpu, self.norm_cpu))),
                    ("worst_gradient", Value::String(self.worst_gradient.0.clone())),
                    ("worst_gradient_difference", float(self.worst_gradient.1)),
                    ("losses_agree", Value::Bool(self.losses_agree())),
                    ("norms_agree", Value::Bool(self.norms_agree())),
                    ("gradients_agree", Value::Bool(self.gradients_agree())),
                    ("trains", Value::Bool(self.trains())),
                ]),
            ),
            (
                "timing".to_string(),
                object(vec![
                    ("steps", int(self.steps)),
                    ("seconds", Value::Float(self.seconds)),
                    ("ms_per_step", Value::Float(self.ms_per_step())),
                    ("tokens_per_second", Value::Float(self.tokens_per_second())),
                    ("gflops_estimate", Value::Float(self.gflops())),
                    ("first_loss", float(self.first_loss)),
                    ("last_loss", float(self.last_loss)),
                ]),
            ),
        ]
    }
}

/// The relative L2 difference of two gradients: `|a - b| / |b|`, with a floor under `|b|`.
fn relative_l2(a: &[f32], b: &[f32]) -> f32 {
    let (mut diff, mut size) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(b) {
        diff += f64::from(x - y).powi(2);
        size += f64::from(*y).powi(2);
    }
    (diff.sqrt() / size.sqrt().max(1e-12)) as f32
}

/// Runs the check on `device`, which is called `device_name` in the findings.
///
/// # Errors
///
/// Returns an error if the spec is not allowed, the model cannot be made or the device fails.
pub fn run<D: Device>(device: D, device_name: &str, spec: &Spec) -> Result<Findings> {
    spec.validate()?;
    let vocab = spec.vocab.unwrap_or_else(|| spec.preset.default_vocab_size());
    let config = spec.preset.config(vocab);
    let mut cpu = MidManModel::new(&config, &mut Rng::seed_from_u64(spec.seed))?;
    let mut gpu = {
        let weights: Vec<Weights<'_>> = cpu
            .parameters()
            .into_iter()
            .map(|p| Weights { name: p.name(), shape: p.shape(), data: p.data() })
            .collect();
        Trainer::new(device, &config, HYPER, spec.batch, spec.seq, &weights)?
    };
    // One batch of random tokens, shifted by one for the targets.
    let mut rng = Rng::seed_from_u64(spec.seed ^ 0x9e37_79b9);
    let tokens: Vec<usize> = (0..spec.batch * spec.seq + 1).map(|_| rng.below(vocab)).collect();
    let (mut inputs, mut targets) = (Vec::new(), Vec::new());
    for s in 0..spec.batch {
        inputs.extend(&tokens[s * spec.seq..(s + 1) * spec.seq]);
        targets.extend(&tokens[s * spec.seq + 1..(s + 1) * spec.seq + 1]);
    }

    // The CPU model: the loss and the gradient of every parameter.
    let loss = cpu.loss(&inputs, &targets, spec.batch, spec.seq)?;
    let loss_cpu = loss.item()?;
    let mut grads = loss.backward()?;
    let params = cpu.parameters_mut();
    let gradients = gather_gradients(&params, &mut grads)?;
    let names: Vec<String> = params.iter().map(|p| p.name().to_string()).collect();
    let norm_cpu = global_norm(&gradients);

    // The device: the loss alone, then one step on the same batch.
    let loss_gpu = gpu.loss(&inputs, &targets)?;
    let first = gpu.step(&inputs, &targets, spec.lr)?;
    let mut worst = (String::new(), 0.0f32);
    for (name, _, got) in gpu.gradients()? {
        let at = names.iter().position(|n| *n == name).ok_or_else(|| {
            Error::invalid(format!(
                "the step check: the device has a parameter {name} the CPU model does not"
            ))
        })?;
        let difference = relative_l2(&got, &gradients[at]);
        if difference > worst.1 || worst.0.is_empty() {
            worst = (name, difference);
        }
    }

    // The timed steps, on the same batch.
    let started = Instant::now();
    let mut last_loss = first.loss;
    for _ in 0..spec.steps {
        last_loss = gpu.step(&inputs, &targets, spec.lr)?.loss;
    }
    let seconds = started.elapsed().as_secs_f64().max(1e-9);
    Ok(Findings {
        device: device_name.to_string(),
        preset: spec.preset.name().to_string(),
        parameters: cpu.num_parameters(),
        vocab,
        layers: config.n_layers,
        d_model: config.d_model,
        heads: config.n_heads,
        kv_heads: config.n_kv_heads,
        batch: spec.batch,
        seq: spec.seq,
        loss_cpu,
        loss_gpu,
        loss_step: first.loss,
        norm_cpu,
        norm_gpu: first.grad_norm,
        worst_gradient: worst,
        steps: spec.steps,
        seconds,
        first_loss: first.loss,
        last_loss,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn found() -> Findings {
        Findings {
            device: "Test Card".to_string(),
            preset: "mini".to_string(),
            parameters: 1_000_000,
            vocab: 4096,
            layers: 6,
            d_model: 192,
            heads: 6,
            kv_heads: 6,
            batch: 8,
            seq: 256,
            loss_cpu: 8.3,
            loss_gpu: 8.3001,
            loss_step: 8.3002,
            norm_cpu: 2.0,
            norm_gpu: 2.0005,
            worst_gradient: ("blocks.0.attn.q_proj.weight".to_string(), 5e-4),
            steps: 10,
            seconds: 2.0,
            first_loss: 8.3,
            last_loss: 3.0,
        }
    }

    #[test]
    fn the_spec_is_checked_number_by_number() {
        assert!(Spec::default().validate().is_ok());
        let said = |spec: Spec, what: &str| {
            let error = spec.validate().unwrap_err().to_string();
            assert!(error.contains(what), "{what}: {error}");
        };
        said(Spec { batch: 0, ..Spec::default() }, "at least 1");
        said(Spec { seq: 0, ..Spec::default() }, "at least 1");
        said(Spec { steps: 0, ..Spec::default() }, "timed steps is 0");
        said(Spec { steps: 100_001, ..Spec::default() }, "timed steps is 100001");
        said(Spec { lr: 0.0, ..Spec::default() }, "learning rate");
        said(Spec { lr: f32::NAN, ..Spec::default() }, "learning rate");
        said(Spec { vocab: Some(0), ..Spec::default() }, "vocabulary");
        assert!(Spec { steps: 100_000, ..Spec::default() }.validate().is_ok());
    }

    #[test]
    fn the_rates_are_worked_out_from_the_steps_the_tokens_and_the_time() {
        let f = found();
        assert_eq!(f.tokens_per_step(), 2048);
        assert!((f.ms_per_step() - 200.0).abs() < 1e-9);
        assert!((f.tokens_per_second() - 10_240.0).abs() < 1e-9);
        // 6 x 1e6 parameters x 10,240 tokens a second = 61.44 GFLOP/s.
        assert!((f.gflops() - 61.44).abs() < 1e-9);
    }

    #[test]
    fn each_agreement_has_its_own_limit_and_all_must_hold() {
        assert!(found().correct());
        let wrong_loss = Findings { loss_gpu: 8.4, ..found() };
        assert!(!wrong_loss.losses_agree() && !wrong_loss.correct());
        let wrong_step_loss = Findings { loss_step: 8.4, ..found() };
        assert!(!wrong_step_loss.losses_agree());
        let wrong_norm = Findings { norm_gpu: 2.1, ..found() };
        assert!(wrong_norm.losses_agree() && !wrong_norm.norms_agree() && !wrong_norm.correct());
        let wrong_gradient = Findings { worst_gradient: ("w".to_string(), 0.01), ..found() };
        assert!(!wrong_gradient.gradients_agree() && !wrong_gradient.correct());
        // Each limit is where it is said to be: a loss that is 1.07e-3 off, a norm 3.3e-3 off and a
        // gradient 5e-3 off are wrong, and ones just inside (8.6e-4, 6.7e-4, 1.5e-3) are right.
        assert!(!Findings { loss_gpu: 8.31, ..found() }.losses_agree());
        assert!(Findings { loss_gpu: 8.308, ..found() }.losses_agree());
        assert!(!Findings { loss_step: 8.31, ..found() }.losses_agree());
        assert!(!Findings { norm_gpu: 2.01, ..found() }.norms_agree());
        assert!(Findings { norm_gpu: 2.002, ..found() }.norms_agree());
        assert!(!Findings { worst_gradient: ("w".to_string(), 5e-3), ..found() }.gradients_agree());
        assert!(Findings { worst_gradient: ("w".to_string(), 1.5e-3), ..found() }.gradients_agree());
        // Training alone can make the whole wrong, with everything else right.
        let only_training = Findings { last_loss: 9.0, ..found() };
        assert!(
            only_training.losses_agree()
                && only_training.norms_agree()
                && only_training.gradients_agree()
        );
        assert!(!only_training.correct());
        // Right at each limit is still right.
        assert!(Findings { worst_gradient: ("w".to_string(), GRADIENT_TOLERANCE), ..found() }
            .gradients_agree());
        // Training: the loss has to fall over several steps, and not be a number that is lost.
        assert!(!Findings { last_loss: 8.3, ..found() }.trains());
        assert!(!Findings { last_loss: f32::NAN, ..found() }.trains());
        assert!(Findings { steps: 1, last_loss: 9.0, ..found() }.trains());
    }

    #[test]
    fn the_text_names_every_number_and_every_wrong_thing() {
        let good = found().text();
        for want in [
            "device: Test Card",
            "mini, 1000000 parameters (vocabulary 4096, 6 layers, width 192, 6 heads, 6 key/value heads)",
            "batch: 8 x 256 = 2048 tokens",
            "loss before the step  cpu 8.30000  device 8.30010",
            "gradient norm         cpu 2.00000  device 2.00050",
            "worst gradient        blocks.0.attn.q_proj.weight at 5.0e-4",
            "10 steps in 2.000 s: 200.0 ms a step, 10240 tokens/s, about 61 GFLOP/s",
            "8.3000 -> 3.0000",
            "result: right",
        ] {
            assert!(good.contains(want), "{want}\n{good}");
        }
        assert!(!good.contains("WRONG") && !good.contains("DID NOT FALL"), "{good}");
        let bad = Findings {
            loss_gpu: 9.0,
            norm_gpu: 5.0,
            last_loss: 9.0,
            worst_gradient: ("w".into(), 0.5),
            ..found()
        }
        .text();
        assert_eq!(bad.matches("WRONG").count(), 4, "{bad}");
        assert!(bad.contains("DID NOT FALL") && bad.contains("result: WRONG"), "{bad}");
    }

    #[test]
    fn the_json_has_the_same_numbers_and_verdicts() {
        let members = found().json();
        let get =
            |name: &str| members.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone()).unwrap();
        assert_eq!(get("device"), Value::String("Test Card".to_string()));
        let model = get("model");
        assert_eq!(model.get("parameters").and_then(Value::as_i64), Some(1_000_000));
        assert_eq!(model.get("kv_heads").and_then(Value::as_i64), Some(6));
        let check = get("check");
        assert_eq!(check.get("losses_agree"), Some(&Value::Bool(true)));
        assert_eq!(
            check.get("worst_gradient").and_then(Value::as_str),
            Some("blocks.0.attn.q_proj.weight")
        );
        assert!(
            (check.get("norm_difference").and_then(Value::as_f64).unwrap() - 0.5e-3 / 3.0).abs()
                < 1e-6
        );
        let timing = get("timing");
        assert!(
            (timing.get("gflops_estimate").and_then(Value::as_f64).unwrap() - 61.44).abs() < 1e-9
        );
        assert_eq!(get("batch").get("tokens").and_then(Value::as_i64), Some(2048));
        let verdicts = |f: Findings| {
            let members = f.json();
            let check = members.iter().find(|(k, _)| k == "check").unwrap().1.clone();
            ["losses_agree", "norms_agree", "gradients_agree", "trains"]
                .map(|name| check.get(name) == Some(&Value::Bool(true)))
        };
        assert_eq!(verdicts(found()), [true, true, true, true]);
        assert_eq!(verdicts(Findings { loss_gpu: 9.0, ..found() }), [false, true, true, true]);
        assert_eq!(verdicts(Findings { norm_gpu: 9.0, ..found() }), [true, false, true, true]);
        assert_eq!(
            verdicts(Findings { worst_gradient: ("w".into(), 0.5), ..found() }),
            [true, true, false, true]
        );
        assert_eq!(verdicts(Findings { last_loss: 9.0, ..found() }), [true, true, true, false]);
    }

    #[test]
    fn the_relative_l2_difference_is_zero_for_equal_arrays_and_scales_with_the_error() {
        assert_eq!(relative_l2(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        let d = relative_l2(&[1.1, 2.0], &[1.0, 2.0]);
        assert!((d - 0.1 / 5.0f32.sqrt()).abs() < 1e-6, "{d}");
        // An array of zeros is not divided by.
        assert!(relative_l2(&[0.0], &[0.0]) == 0.0 && relative_l2(&[1.0], &[0.0]).is_finite());
        assert!((relative(1.0, 3.0) - 0.5).abs() < 1e-7);
    }
}
