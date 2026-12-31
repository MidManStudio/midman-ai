// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/parallel_host.rs"
// ============================================================================
//! A step spread over several devices, run on devices that execute the kernels on the CPU.
//!
//! The things to be sure of are that the mean of the shares' gradients is the gradient of the
//! whole batch, that several devices then take the step of one device on the whole batch, that
//! the copies of the model stay equal to the last bit, that each device works on a thread of its
//! own, and that a device that fails before the update leaves every copy as it was. The halves of
//! the step (`forward_backward`, `apply_gradients`) are tested on one trainer first, so that a
//! mistake in them is not looked for in the threads.
//!
//! The tests need a C++ compiler and skip where there is none.

use midman_foundation::{Error, Rng};
use midman_gpu::device::{Arg, Device, Kernel};
use midman_gpu::ops::Launch;
use midman_gpu::parallel::{Replicas, MAX_DEVICES};
use midman_gpu::step::{Hyper, Report, SavedMoments, SavedRun, Trainer, Weights};
use midman_model::MidManModel;
use midman_model_config::ModelConfig;
use midman_nn::Module;
use std::sync::{Arc, Mutex};
use std::thread::{self, ThreadId};

#[path = "support/host.rs"]
mod host;
use host::{HostBuffer, HostDevice};

fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.uniform(-scale, scale)).collect()
}

fn config() -> ModelConfig {
    ModelConfig {
        vocab_size: 40,
        d_model: 16,
        n_layers: 2,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 24,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: true,
    }
}

fn model(config: &ModelConfig, seed: u64) -> MidManModel {
    let mut model = MidManModel::new(config, &mut Rng::seed_from_u64(seed)).unwrap();
    for (i, p) in model.parameters_mut().into_iter().enumerate() {
        let values: Vec<f32> = if p.name().contains("norm") {
            random(p.numel(), 100 + i as u64, 0.4).iter().map(|v| v + 1.0).collect()
        } else {
            random(p.numel(), 100 + i as u64, 0.25)
        };
        p.set_data(&values).unwrap();
    }
    model
}

fn tokens(config: &ModelConfig, b: usize, t: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let all: Vec<usize> = (0..b * t + 1).map(|_| rng.below(config.vocab_size)).collect();
    let (mut inputs, mut targets) = (Vec::new(), Vec::new());
    for s in 0..b {
        inputs.extend(&all[s * t..(s + 1) * t]);
        targets.extend(&all[s * t + 1..(s + 1) * t + 1]);
    }
    (inputs, targets)
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: {} numbers, wanted {}", got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs() / (1.0 + w.abs());
        assert!(err <= tol, "{what}: difference {err:e} at {i} (got {g}, wanted {w})");
    }
}

/// A clipping norm well below the model's gradient norm, so that the clipping is used.
const HYPER: Hyper =
    Hyper { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, clip_norm: 0.05 };
const SEQ: usize = 8;

fn weights_of(model: &MidManModel) -> Vec<Weights<'_>> {
    model
        .parameters()
        .into_iter()
        .map(|p| Weights { name: p.name(), shape: p.shape(), data: p.data() })
        .collect()
}

fn hosts(n: usize) -> Option<Vec<HostDevice>> {
    (0..n).map(|_| HostDevice::start()).collect()
}

fn single(model: &MidManModel, batch: usize) -> Option<Trainer<HostDevice>> {
    let device = HostDevice::start()?;
    Some(Trainer::new(device, &config(), HYPER, batch, SEQ, &weights_of(model)).unwrap())
}

fn replicas(model: &MidManModel, n: usize, batch: usize) -> Option<Replicas<HostDevice>> {
    let devices = hosts(n)?;
    Some(Replicas::new(devices, &config(), HYPER, batch, SEQ, &weights_of(model)).unwrap())
}

// ---------------------------------------------------------------------------------------------
// The two halves of a step on one trainer
// ---------------------------------------------------------------------------------------------

#[test]
fn forward_backward_leaves_the_gradients_and_changes_nothing_else() {
    let model = model(&config(), 5);
    let (Some(mut a), Some(mut b)) = (single(&model, 4), single(&model, 4)) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 4, SEQ, 1);
    let before = a.parameters().unwrap();
    let loss = a.forward_backward(&inputs, &targets).unwrap();
    assert_eq!(a.step_count(), 0);
    assert_eq!(a.parameters().unwrap(), before, "a weight changed");
    assert!(a.moments().unwrap().iter().all(|(_, m, v)| m.iter().chain(v).all(|x| *x == 0.0)));
    // The same loss as `loss`, and the gradients `step` goes on from.
    assert_eq!(loss, b.loss(&inputs, &targets).unwrap());
    let report = b.step(&inputs, &targets, 0.01).unwrap();
    assert_eq!(loss, report.loss);
    // Not bit for bit: the embedding gradient is summed with atomics, in the order the threads
    // arrive.
    let (ga, gb) = (a.gradients().unwrap(), b.gradients().unwrap());
    assert_eq!(ga.len(), gb.len());
    for ((name, _, x), (_, _, y)) in ga.iter().zip(&gb) {
        close(name, x, y, 1e-5);
    }
    assert!(ga.iter().any(|(_, _, g)| g.iter().any(|x| *x != 0.0)));
}

#[test]
fn a_loss_that_is_not_a_number_stops_forward_backward_with_the_step_in_the_message() {
    let mut bad = model(&config(), 5);
    for p in bad.parameters_mut() {
        if p.name().contains("embed") {
            p.set_data(&vec![f32::NAN; p.numel()]).unwrap();
        }
    }
    let Some(mut t) = single(&bad, 2) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 2, SEQ, 1);
    let e = t.forward_backward(&inputs, &targets).unwrap_err().to_string();
    assert!(e.contains("loss at step 1") && e.contains("not a number"), "{e}");
}

#[test]
fn the_gradients_come_back_into_arrays_that_are_kept() {
    let model = model(&config(), 5);
    let Some(mut t) = single(&model, 2) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 2, SEQ, 1);
    t.forward_backward(&inputs, &targets).unwrap();
    let mut out: Vec<Vec<f32>> = vec![vec![9.0; 3]];
    t.download_gradients(&mut out).unwrap();
    let named = t.gradients().unwrap();
    assert_eq!(out.len(), named.len());
    for (got, (name, _, want)) in out.iter().zip(&named) {
        assert_eq!(got, want, "{name}");
    }
    let pointers: Vec<*const f32> = out.iter().map(|v| v.as_ptr()).collect();
    t.forward_backward(&inputs, &targets).unwrap();
    t.download_gradients(&mut out).unwrap();
    let again: Vec<*const f32> = out.iter().map(|v| v.as_ptr()).collect();
    assert_eq!(pointers, again, "the second copy back allocated again");
}

#[test]
fn a_step_made_of_the_two_halves_is_the_step() {
    let model = model(&config(), 5);
    let (Some(mut whole), Some(mut halves)) = (single(&model, 4), single(&model, 4)) else {
        return;
    };
    for k in 0..3u64 {
        let (inputs, targets) = tokens(&config(), 4, SEQ, 10 + k);
        let report = whole.step(&inputs, &targets, 0.01).unwrap();
        let loss = halves.forward_backward(&inputs, &targets).unwrap();
        let mut grads = Vec::new();
        halves.download_gradients(&mut grads).unwrap();
        let sumsq: f64 = grads.iter().flatten().map(|x| f64::from(*x) * f64::from(*x)).sum();
        let norm = halves.apply_gradients(&grads, sumsq, 0.01).unwrap();
        close("loss", &[loss], &[report.loss], 1e-6);
        close("norm", &[norm], &[report.grad_norm], 1e-5);
        assert!(norm > HYPER.clip_norm, "the clipping was not used at step {k}");
        assert_eq!(halves.step_count(), whole.step_count());
        for ((name, _, x), (_, _, y)) in
            halves.parameters().unwrap().iter().zip(whole.parameters().unwrap().iter())
        {
            close(name, x, y, 1e-5);
        }
    }
}

#[test]
fn gradients_that_cannot_be_applied_are_refused_and_change_nothing() {
    let model = model(&config(), 5);
    let Some(mut t) = single(&model, 2) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 2, SEQ, 1);
    t.forward_backward(&inputs, &targets).unwrap();
    let mut grads = Vec::new();
    t.download_gradients(&mut grads).unwrap();
    let before = t.parameters().unwrap();
    let sumsq: f64 = grads.iter().flatten().map(|x| f64::from(*x) * f64::from(*x)).sum();
    let mut short = grads.clone();
    short.pop();
    let mut shorter = grads.clone();
    shorter[1].pop();
    let cases: Vec<(&str, Result<f32, Error>, &str)> = vec![
        (
            "lr is NaN",
            t.apply_gradients(&grads, sumsq, f32::NAN),
            "learning rate NaN is not allowed",
        ),
        (
            "lr is negative",
            t.apply_gradients(&grads, sumsq, -0.5),
            "learning rate -0.5 is not allowed",
        ),
        ("a gradient is missing", t.apply_gradients(&short, sumsq, 0.01), "parameters, "),
        ("a gradient is short", t.apply_gradients(&shorter, sumsq, 0.01), " numbers, the weight "),
        (
            "the sum is below 0",
            t.apply_gradients(&grads, -1.0, 0.01),
            "the sum of squares -1 is below 0",
        ),
        (
            "the sum is NaN",
            t.apply_gradients(&grads, f64::NAN, 0.01),
            "gradient norm at step 1 is NaN, not a number",
        ),
        (
            "the sum is infinite",
            t.apply_gradients(&grads, f64::INFINITY, 0.01),
            "gradient norm at step 1",
        ),
    ];
    for (what, result, wanted) in cases {
        let e = result.unwrap_err().to_string();
        assert!(e.contains(wanted), "{what}: `{wanted}` not in `{e}`");
        assert_eq!(t.step_count(), 0, "{what}");
        assert_eq!(t.parameters().unwrap(), before, "{what}: a refused step changed a weight");
    }
    // A learning rate of 0 is allowed and moves no weight (the decay is 1 - 0 and the step 0).
    t.apply_gradients(&grads, sumsq, 0.0).unwrap();
    assert_eq!(t.step_count(), 1);
}

// ---------------------------------------------------------------------------------------------
// Several devices
// ---------------------------------------------------------------------------------------------

#[test]
fn the_mean_of_the_shares_gradients_is_the_gradient_of_the_whole_batch() {
    let model = model(&config(), 5);
    let (Some(mut whole), Some(mut a), Some(mut b)) =
        (single(&model, 4), single(&model, 2), single(&model, 2))
    else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 4, SEQ, 7);
    let half = inputs.len() / 2;
    let loss = whole.forward_backward(&inputs, &targets).unwrap();
    let la = a.forward_backward(&inputs[..half], &targets[..half]).unwrap();
    let lb = b.forward_backward(&inputs[half..], &targets[half..]).unwrap();
    close("loss", &[(la + lb) / 2.0], &[loss], 1e-5);
    let (g, ga, gb) = (whole.gradients().unwrap(), a.gradients().unwrap(), b.gradients().unwrap());
    let mut differing = 0;
    for (((name, _, want), (_, _, x)), (_, _, y)) in g.iter().zip(&ga).zip(&gb) {
        let mean: Vec<f32> = x.iter().zip(y).map(|(p, q)| (p + q) / 2.0).collect();
        close(name, &mean, want, 1e-4);
        if x != y {
            differing += 1;
        }
    }
    assert!(differing > 0, "the two shares had the same gradients: the test proves nothing");
}

#[test]
fn several_devices_take_the_step_of_one_device_on_the_whole_batch() {
    let model = model(&config(), 5);
    let (Some(mut one), Some(mut two)) = (single(&model, 4), replicas(&model, 2, 4)) else {
        return;
    };
    assert_eq!((two.len(), two.is_empty()), (2, false));
    for k in 0..3u64 {
        let (inputs, targets) = tokens(&config(), 4, SEQ, 20 + k);
        let want = one.step(&inputs, &targets, 0.01).unwrap();
        let got = two.step(&inputs, &targets, 0.01).unwrap();
        close("loss", &[got.loss], &[want.loss], 1e-4);
        close("norm", &[got.grad_norm], &[want.grad_norm], 1e-4);
        assert!(got.grad_norm > HYPER.clip_norm, "the clipping was not used at step {k}");
        assert_eq!(two.step_count(), k + 1);
        // Weights only to the size of one step: where a gradient is nearly 0 the sign of the
        // update, and so the weight, can differ by the step.
        for ((name, _, x), (_, _, y)) in
            two.parameters().unwrap().iter().zip(one.parameters().unwrap().iter())
        {
            close(name, x, y, 0.03);
        }
    }
}

#[test]
fn the_copies_of_the_model_stay_equal_to_the_last_bit() {
    let model = model(&config(), 5);
    for (devices, batch) in [(2usize, 4usize), (3, 6)] {
        let Some(mut r) = replicas(&model, devices, batch) else {
            return;
        };
        let start = r.parameters().unwrap();
        for k in 0..4u64 {
            let (inputs, targets) = tokens(&config(), batch, SEQ, 30 + k);
            r.step(&inputs, &targets, 0.01).unwrap();
            let (first, first_moments) = (r.parameters().unwrap(), r.moments().unwrap());
            for i in 1..devices {
                assert_eq!(
                    r.replica(i).parameters().unwrap(),
                    first,
                    "{devices} devices, step {k}, device {i}"
                );
                assert_eq!(
                    r.replica(i).moments().unwrap(),
                    first_moments,
                    "{devices} devices, step {k}, device {i}"
                );
            }
        }
        assert_ne!(r.parameters().unwrap(), start, "nothing was trained");
    }
}

// Two runs of the same steps, made separately, agree to a few units in the last place and not bit
// for bit: the embedding gradient is summed with atomics, in the order the threads arrive.

fn same_report(a: Report, b: Report) {
    close("the loss", &[a.loss], &[b.loss], 1e-5);
    close("the gradient norm", &[a.grad_norm], &[b.grad_norm], 1e-5);
}

type Named = Vec<(String, Vec<usize>, Vec<f32>)>;

fn same_parameters(a: &Named, b: &Named) {
    assert_eq!(a.len(), b.len());
    for ((name, shape, x), (other, their_shape, y)) in a.iter().zip(b) {
        assert_eq!((name, shape), (other, their_shape));
        close(name, x, y, 1e-5);
    }
}

type Moments = Vec<(String, Vec<f32>, Vec<f32>)>;

fn same_moments(a: &Moments, b: &Moments) {
    assert_eq!(a.len(), b.len());
    for ((name, m, v), (other, their_m, their_v)) in a.iter().zip(b) {
        assert_eq!(name, other);
        close(name, m, their_m, 1e-5);
        close(name, v, their_v, 1e-5);
    }
}

#[test]
fn one_device_takes_exactly_the_step_of_a_trainer() {
    let model = model(&config(), 5);
    let (Some(mut t), Some(mut r)) = (single(&model, 2), replicas(&model, 1, 2)) else {
        return;
    };
    for k in 0..2u64 {
        let (inputs, targets) = tokens(&config(), 2, SEQ, 40 + k);
        same_report(
            t.step(&inputs, &targets, 0.01).unwrap(),
            r.step(&inputs, &targets, 0.01).unwrap(),
        );
        let loss = |l: midman_foundation::Result<f32>| [l.unwrap()];
        close(
            "the loss after it",
            &loss(t.loss(&inputs, &targets)),
            &loss(r.loss(&inputs, &targets)),
            1e-5,
        );
    }
    same_parameters(&t.parameters().unwrap(), &r.parameters().unwrap());
    same_moments(&t.moments().unwrap(), &r.moments().unwrap());
}

#[test]
fn the_loss_of_several_devices_is_the_loss_of_the_whole_batch_and_changes_nothing() {
    let model = model(&config(), 5);
    let (Some(mut one), Some(mut two)) = (single(&model, 4), replicas(&model, 2, 4)) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 4, SEQ, 50);
    let before = two.parameters().unwrap();
    close(
        "loss",
        &[two.loss(&inputs, &targets).unwrap()],
        &[one.loss(&inputs, &targets).unwrap()],
        1e-5,
    );
    assert_eq!(two.step_count(), 0);
    assert_eq!(two.parameters().unwrap(), before);
    let e = two.loss(&inputs[1..], &targets).unwrap_err().to_string();
    assert!(e.contains("a batch is 32 tokens (4 x 8), not 31 inputs and 32 targets"), "{e}");
}

#[test]
fn a_saved_run_is_put_on_every_device_and_the_next_step_is_the_same_as_without_the_save() {
    let model = model(&config(), 5);
    let (Some(mut first), Some(mut second)) = (replicas(&model, 2, 4), replicas(&model, 2, 4))
    else {
        return;
    };
    for k in 0..2u64 {
        let (inputs, targets) = tokens(&config(), 4, SEQ, 60 + k);
        first.step(&inputs, &targets, 0.01).unwrap();
    }
    let params = first.parameters().unwrap();
    let moments = first.moments().unwrap();
    let w: Vec<Weights<'_>> =
        params.iter().map(|(n, s, d)| Weights { name: n, shape: s, data: d }).collect();
    let m: Vec<SavedMoments<'_>> =
        moments.iter().map(|(n, m, v)| SavedMoments { name: n, m, v }).collect();
    second.restore(&SavedRun { step: 2, weights: &w, moments: &m }).unwrap();
    assert_eq!(second.step_count(), 2);
    for i in 0..2 {
        assert_eq!(second.replica(i).parameters().unwrap(), params, "device {i}");
        assert_eq!(second.replica(i).moments().unwrap(), moments, "device {i}");
    }
    let (inputs, targets) = tokens(&config(), 4, SEQ, 62);
    let (a, b) = (
        first.step(&inputs, &targets, 0.01).unwrap(),
        second.step(&inputs, &targets, 0.01).unwrap(),
    );
    same_report(a, b);
    same_parameters(&first.parameters().unwrap(), &second.parameters().unwrap());
    // A saved run that is refused is refused before any device is changed.
    let bad = SavedRun { step: 1, weights: &w, moments: &[] };
    let before = second.replica(1).parameters().unwrap();
    assert!(second.restore(&bad).is_err());
    assert_eq!(second.replica(1).parameters().unwrap(), before);
}

#[test]
fn a_run_that_cannot_be_set_up_or_stepped_is_refused_in_words() {
    let model = model(&config(), 5);
    let make = |devices: Vec<HostDevice>, batch: usize| {
        Replicas::new(devices, &config(), HYPER, batch, SEQ, &weights_of(&model))
            .err()
            .map(|e| e.to_string())
    };
    let Some(none) = hosts(0) else { return };
    let Some(nine) = hosts(MAX_DEVICES + 1) else { return };
    assert!(make(none, 2).unwrap().contains("0 devices, not from 1 to 8"));
    assert!(make(nine, 18).unwrap().contains("9 devices, not from 1 to 8"));
    assert!(make(hosts(2).unwrap(), 3)
        .unwrap()
        .contains("a batch of 3 sequences does not divide among 2 devices"));
    assert!(make(hosts(MAX_DEVICES).unwrap(), 16).is_none(), "8 devices are allowed");
    let mut r = replicas(&model, 2, 4).unwrap();
    let (inputs, targets) = tokens(&config(), 4, SEQ, 1);
    let launches = |r: &mut Replicas<HostDevice>| {
        (r.replica(0).device().launches, r.replica(1).device().launches)
    };
    let before = launches(&mut r);
    for (what, result, wanted) in [
        ("lr NaN", r.step(&inputs, &targets, f32::NAN), "learning rate NaN is not allowed"),
        ("lr negative", r.step(&inputs, &targets, -1.0), "learning rate -1 is not allowed"),
        (
            "a short batch",
            r.step(&inputs[1..], &targets, 0.01),
            "a batch is 32 tokens (4 x 8), not 31 inputs and 32 targets",
        ),
        ("short targets", r.step(&inputs, &targets[1..], 0.01), "not 32 inputs and 31 targets"),
    ] {
        let e = result.unwrap_err().to_string();
        assert!(e.contains(wanted), "{what}: `{wanted}` not in `{e}`");
    }
    let mut bad = inputs.clone();
    bad[3] = 40;
    let e = r.step(&bad, &targets, 0.01).unwrap_err().to_string();
    assert!(e.contains("token 40 is not in a vocabulary of 40"), "{e}");
    assert_eq!(r.step_count(), 0);
    assert_eq!(launches(&mut r).0, before.0, "device 0 worked on a step that was refused up front");
}

// ---------------------------------------------------------------------------------------------
// Threads, and a device that fails
// ---------------------------------------------------------------------------------------------

type Log = Arc<Mutex<Vec<(&'static str, ThreadId)>>>;

/// A host device that notes the thread of each launch and can be made to fail after some.
struct Spy {
    inner: HostDevice,
    label: &'static str,
    log: Log,
    fail_after: Option<usize>,
    launched: usize,
    /// Reports a norm of twice the size when the clipping result is copied back.
    bend_norm: bool,
}

impl Spy {
    fn new(inner: HostDevice, label: &'static str, log: &Log, fail_after: Option<usize>) -> Spy {
        Spy { inner, label, log: Arc::clone(log), fail_after, launched: 0, bend_norm: false }
    }

    fn bending_the_norm(mut self) -> Spy {
        self.bend_norm = true;
        self
    }
}

impl Device for Spy {
    type Buffer = HostBuffer;

    fn alloc_f32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_f32(n)
    }

    fn alloc_i32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_i32(n)
    }

    fn alloc_f64(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.inner.alloc_f64(n)
    }

    fn upload_f32(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[f32],
    ) -> midman_foundation::Result<()> {
        self.inner.upload_f32(buffer, data)
    }

    fn upload_i32(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[i32],
    ) -> midman_foundation::Result<()> {
        self.inner.upload_i32(buffer, data)
    }

    fn upload_f64(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[f64],
    ) -> midman_foundation::Result<()> {
        self.inner.upload_f64(buffer, data)
    }

    fn download_f32(
        &mut self,
        buffer: &HostBuffer,
        out: &mut [f32],
    ) -> midman_foundation::Result<()> {
        self.inner.download_f32(buffer, out)?;
        // The clipping result is the only buffer of two numbers a step copies back.
        if self.bend_norm && out.len() == 2 && buffer.elements == 2 {
            out[1] *= 2.0;
        }
        Ok(())
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, HostBuffer>],
    ) -> midman_foundation::Result<()> {
        self.log.lock().unwrap().push((self.label, thread::current().id()));
        if self.fail_after.is_some_and(|n| self.launched >= n) {
            return Err(Error::invalid(format!("{} was made to fail", self.label)));
        }
        self.launched += 1;
        self.inner.launch(kernel, launch, args)
    }
}

fn spies(model: &MidManModel, fails: [Option<usize>; 2], log: &Log) -> Option<Replicas<Spy>> {
    let (a, b) = (HostDevice::start()?, HostDevice::start()?);
    let devices =
        vec![Spy::new(a, "device0", log, fails[0]), Spy::new(b, "device1", log, fails[1])];
    Some(Replicas::new(devices, &config(), HYPER, 4, SEQ, &weights_of(model)).unwrap())
}

#[test]
fn every_device_works_on_a_thread_of_its_own() {
    let model = model(&config(), 5);
    let log: Log = Arc::default();
    let Some(mut r) = spies(&model, [None, None], &log) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 4, SEQ, 70);
    r.step(&inputs, &targets, 0.01).unwrap();
    r.loss(&inputs, &targets).unwrap();
    let log = log.lock().unwrap();
    let main = thread::current().id();
    let of = |label: &str| -> Vec<ThreadId> {
        let mut ids: Vec<ThreadId> =
            log.iter().filter(|(l, _)| *l == label).map(|(_, t)| *t).collect();
        ids.dedup();
        ids
    };
    let (d0, d1) = (of("device0"), of("device1"));
    assert!(!d0.is_empty() && !d1.is_empty(), "a device did no work");
    for id in d0.iter().chain(&d1) {
        assert_ne!(*id, main, "a launch ran on the calling thread");
    }
    for id in &d0 {
        assert!(!d1.contains(id), "two devices shared a thread");
    }
}

#[test]
fn a_device_that_fails_before_the_update_leaves_every_copy_as_it_was() {
    let model = model(&config(), 5);
    let log: Log = Arc::default();
    // Device 1 fails in its forward pass; device 0 has finished its backward pass by then.
    let Some(mut r) = spies(&model, [None, Some(5)], &log) else {
        return;
    };
    let before = r.parameters().unwrap();
    let (inputs, targets) = tokens(&config(), 4, SEQ, 80);
    let e = r.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(e.contains("device1 was made to fail"), "{e}");
    assert_eq!(r.step_count(), 0);
    for i in 0..2 {
        assert_eq!(r.replica(i).parameters().unwrap(), before, "device {i}");
        assert!(r
            .replica(i)
            .moments()
            .unwrap()
            .iter()
            .all(|(_, m, v)| m.iter().chain(v).all(|x| *x == 0.0)));
    }
}

#[test]
fn when_several_devices_fail_the_first_one_is_named() {
    let model = model(&config(), 5);
    let log: Log = Arc::default();
    let Some(mut r) = spies(&model, [Some(3), Some(1)], &log) else {
        return;
    };
    let (inputs, targets) = tokens(&config(), 4, SEQ, 81);
    let e = r.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(e.contains("device0 was made to fail"), "{e}");
    let e = r.loss(&inputs, &targets).unwrap_err().to_string();
    assert!(e.contains("device0 was made to fail"), "{e}");
}

#[test]
fn a_device_whose_thread_panics_is_an_error_not_a_crash() {
    let model = model(&config(), 5);
    let log: Log = Arc::default();
    let Some(mut r) = spies(&model, [None, None], &log) else {
        return;
    };
    // Poisoning the log makes the second device's first launch panic on its own thread.
    let poison = Arc::clone(&log);
    let _ = thread::spawn(move || {
        let _guard = poison.lock().unwrap();
        panic!("poisoned on purpose");
    })
    .join();
    let (inputs, targets) = tokens(&config(), 4, SEQ, 82);
    let e = r.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(e.contains("the thread of device 0 panicked"), "{e}");
    assert_eq!(r.step_count(), 0);
}

#[test]
fn devices_that_disagree_on_the_norm_end_the_step_and_say_so() {
    let model = model(&config(), 5);
    let log: Log = Arc::default();
    let (Some(a), Some(b)) = (HostDevice::start(), HostDevice::start()) else {
        return;
    };
    let devices = vec![
        Spy::new(a, "device0", &log, None),
        Spy::new(b, "device1", &log, None).bending_the_norm(),
    ];
    let mut r = Replicas::new(devices, &config(), HYPER, 4, SEQ, &weights_of(&model)).unwrap();
    let (inputs, targets) = tokens(&config(), 4, SEQ, 90);
    let e = r.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(e.contains("the devices disagree on the norm of the gradient"), "{e}");
    // The same devices without the bend agree and the step goes through.
    let (Some(c), Some(d)) = (HostDevice::start(), HostDevice::start()) else {
        return;
    };
    let devices = vec![Spy::new(c, "device0", &log, None), Spy::new(d, "device1", &log, None)];
    let mut ok = Replicas::new(devices, &config(), HYPER, 4, SEQ, &weights_of(&model)).unwrap();
    ok.step(&inputs, &targets, 0.01).unwrap();
}
