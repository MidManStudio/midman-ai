// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/step_host.rs"
// ============================================================================
//! The whole training step of `step.rs` run on a device that executes the kernels on the CPU,
//! and compared with the CPU model.
//!
//! `HostDevice` is a small C++ program (built from the kernel source with the macros of
//! `ops_host.rs`) that owns the buffers and runs each launch, thread by thread, as it is told
//! over a pipe. Its argument dispatcher is not written by hand: it is generated from the
//! parameter lists that `device::parameters` reads out of the kernel source, so a launch is
//! unpacked exactly as the kernel declares it. The step is then run for several batches and
//! compared, number by number, with `MidManModel::loss`, the autograd, `clip_global_norm` and
//! `AdamW`: the loss, the norm of the gradient, every weight after each step and the optimiser's
//! moments. A launch in the wrong order, a gradient that is not added or is added twice, a
//! layout that is transposed, a wrong stride or a mistake in tying the embeddings fails here.
//!
//! The test needs a C++ compiler and skips, saying so, where there is none.

use midman_foundation::Rng;
use midman_gpu::check::{run as run_check, Spec};
use midman_gpu::device::{Arg, Device, Kernel};
use midman_gpu::ops::{self, Launch};
use midman_gpu::step::{Hyper, SavedMoments, SavedRun, Trainer, Weights};
use midman_model::MidManModel;
use midman_model_config::{ModelConfig, Preset};
use midman_nn::Module;
use midman_optim::{clip_global_norm, gather_gradients, AdamW};

#[path = "support/host.rs"]
mod host;
use host::{HostBuffer, HostDevice};

fn random(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.uniform(-scale, scale)).collect()
}

fn config(tied: bool, heads: usize, kv_heads: usize) -> ModelConfig {
    ModelConfig {
        vocab_size: 40,
        d_model: 16,
        n_layers: 2,
        n_heads: heads,
        n_kv_heads: kv_heads,
        d_ff: 24,
        max_seq_len: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-5,
        tie_embeddings: tied,
    }
}

/// A CPU model with every weight, the norms' too, set to something that is not the default.
fn cpu_model(config: &ModelConfig, seed: u64) -> MidManModel {
    let mut model = MidManModel::new(config, &mut Rng::seed_from_u64(seed)).unwrap();
    for (i, p) in model.parameters_mut().into_iter().enumerate() {
        let norm = p.name().contains("norm");
        let values: Vec<f32> = if norm {
            random(p.numel(), 100 + i as u64, 0.4).iter().map(|v| v + 1.0).collect()
        } else {
            random(p.numel(), 100 + i as u64, 0.25)
        };
        p.set_data(&values).unwrap();
    }
    model
}

fn batch(config: &ModelConfig, b: usize, t: usize, seed: u64) -> (Vec<usize>, Vec<usize>) {
    let mut rng = Rng::seed_from_u64(seed);
    let tokens: Vec<usize> = (0..b * t + 1).map(|_| rng.below(config.vocab_size)).collect();
    let (mut inputs, mut targets) = (Vec::new(), Vec::new());
    for s in 0..b {
        inputs.extend(&tokens[s * t..(s + 1) * t]);
        targets.extend(&tokens[s * t + 1..(s + 1) * t + 1]);
    }
    (inputs, targets)
}

fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: {} numbers, wanted {}", got.len(), want.len());
    let mut worst = (0.0f32, 0usize);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs() / (1.0 + w.abs());
        if err.is_nan() || err > worst.0 {
            worst = (if err.is_nan() { f32::INFINITY } else { err }, i);
        }
    }
    assert!(
        worst.0 <= tol,
        "{what}: worst difference {:e} at {} (got {}, wanted {})",
        worst.0,
        worst.1,
        got[worst.1],
        want[worst.1]
    );
}

const HYPER: Hyper =
    Hyper { beta1: 0.9, beta2: 0.95, eps: 1e-8, weight_decay: 0.1, clip_norm: 1.0 };

fn weights_of(model: &MidManModel) -> Vec<Weights<'_>> {
    model
        .parameters()
        .into_iter()
        .map(|p| Weights { name: p.name(), shape: p.shape(), data: p.data() })
        .collect()
}

/// Runs `steps` training steps on the CPU model and on a trainer on the host device and compares
/// the loss, the norm of the gradient, every weight and the optimiser's moments after each.
fn compare(
    config: &ModelConfig,
    hyper: Hyper,
    batch_size: usize,
    seq: usize,
    steps: usize,
    expect_clipping: bool,
) {
    compare_with(config, hyper, batch_size, seq, steps, expect_clipping, 2e-4);
}

/// `compare`, with the weights after a step allowed `weight_tol` (relative). An AdamW step moves a
/// weight by about the learning rate times the sign of its gradient, so a weight whose gradient is
/// about 1e-9 (the keys' projections of a long sequence have many) can come out a few thousandths
/// from the CPU's; the gradients themselves, compared to 1e-3 of their norm, are the real check.
fn compare_with(
    config: &ModelConfig,
    hyper: Hyper,
    batch_size: usize,
    seq: usize,
    steps: usize,
    expect_clipping: bool,
    weight_tol: f32,
) {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let mut cpu = cpu_model(config, 1);
    let mut optimiser =
        AdamW::new(hyper.beta1, hyper.beta2, hyper.eps, hyper.weight_decay).unwrap();
    let mut gpu = Trainer::new(device, config, hyper, batch_size, seq, &weights_of(&cpu)).unwrap();

    // The loss alone, before anything changes.
    let (inputs, targets) = batch(config, batch_size, seq, 7);
    let want = cpu.loss(&inputs, &targets, batch_size, seq).unwrap().item().unwrap();
    let got = gpu.loss(&inputs, &targets).unwrap();
    close("the loss before any step", &[got], &[want], 1e-4);

    let mut clipped = 0;
    for step in 0..steps {
        let lr = [0.02f32, 0.01, 0.03, 0.005][step % 4];
        let (inputs, targets) = batch(config, batch_size, seq, 20 + step as u64);
        let loss = cpu.loss(&inputs, &targets, batch_size, seq).unwrap();
        let want_loss = loss.item().unwrap();
        let mut grads = loss.backward().unwrap();
        let mut params = cpu.parameters_mut();
        let mut gradients = gather_gradients(&params, &mut grads).unwrap();
        // The gradients as the CPU model has them, before clipping.
        let raw: Vec<(String, Vec<f32>)> =
            params.iter().map(|p| p.name().to_string()).zip(gradients.iter().cloned()).collect();
        let want_norm = clip_global_norm(&mut gradients, hyper.clip_norm).unwrap();
        optimiser.step(&mut params, &gradients, lr).unwrap();
        clipped += usize::from(want_norm > hyper.clip_norm);

        let report = gpu.step(&inputs, &targets, lr).unwrap();
        close(&format!("loss at step {step}"), &[report.loss], &[want_loss], 1e-4);
        close(&format!("gradient norm at step {step}"), &[report.grad_norm], &[want_norm], 2e-4);
        for (name, _, got) in gpu.gradients().unwrap() {
            let want = &raw.iter().find(|(n, _)| *n == name).unwrap().1;
            let (mut diff, mut size) = (0.0f64, 0.0f64);
            for (g, w) in got.iter().zip(want) {
                diff += f64::from(g - w).powi(2);
                size += f64::from(*w).powi(2);
            }
            let relative = (diff.sqrt() / size.sqrt().max(1e-12)) as f32;
            assert!(
                relative <= 1e-3,
                "gradient of {name} at step {step}: relative error {relative:e}"
            );
        }
        for (name, shape, data) in gpu.parameters().unwrap() {
            let p = cpu.parameters().into_iter().find(|p| p.name() == name).unwrap();
            assert_eq!(shape, p.shape(), "{name}");
            close(&format!("{name} after step {step}"), &data, p.data(), weight_tol);
        }
        assert_eq!(gpu.step_count(), step as u64 + 1);
    }
    for (name, m, v) in gpu.moments().unwrap() {
        let (_, cm, cv) = optimiser.moments().find(|(n, _, _)| *n == name).unwrap();
        close(&format!("first moment of {name}"), &m, cm, 2e-4);
        close(&format!("second moment of {name}"), &v, cv, 2e-3);
    }
    assert_eq!(clipped > 0, expect_clipping, "the gradient was clipped {clipped} times");
    assert!(gpu.device().guards_intact(), "a kernel wrote past the end of a buffer");
}

#[test]
fn a_tied_model_with_grouped_heads_trains_as_the_cpu_model_does_and_is_clipped() {
    compare(&config(true, 4, 2), Hyper { clip_norm: 0.2, ..HYPER }, 2, 6, 3, true);
}

#[test]
fn an_untied_model_with_one_key_value_head_for_each_query_head_trains_as_the_cpu_model_does() {
    compare(&config(false, 2, 2), Hyper { clip_norm: 1.0e3, ..HYPER }, 2, 5, 3, false);
}

#[test]
fn a_single_sequence_with_all_the_heads_sharing_one_key_value_head_trains_as_the_cpu_model_does() {
    compare(&config(true, 4, 1), Hyper { clip_norm: 0.3, ..HYPER }, 1, 9, 2, true);
}

#[test]
fn a_batch_that_needs_several_blocks_for_every_kernel_trains_as_the_cpu_model_does() {
    // Every kernel bounds-checks its own threads, so a launch with too few threads is seen only
    // when the work is more than one block of 256 threads: here the attention has 512 threads for
    // the queries and 512 for the keys, and the activations have 1,024 numbers or more.
    compare(&config(false, 8, 8), Hyper { clip_norm: 0.5, ..HYPER }, 4, 16, 2, true);
}

#[test]
fn a_step_whose_products_are_cut_along_k_trains_as_the_cpu_model_does() {
    // A feed-forward width of 512 makes the sums through it long enough to be cut into two layers
    // of blocks, which only add into c. Those products start a scratch buffer that still holds
    // the step before, so the step has to zero it: the second step is wrong if it does not.
    let config = ModelConfig { d_ff: 512, ..config(true, 2, 2) };
    let cut = |k, beta| {
        let (launch, zero_first) = ops::matmul(config.d_model, k, config.d_model, beta);
        (launch.grid.2, zero_first)
    };
    assert_eq!((cut(512, 1.0), cut(512, 0.0)), ((2, false), (2, true)));
    compare(&config, Hyper { clip_norm: 1.0e3, ..HYPER }, 2, 8, 3, false);
}

/// A model with a head of `hd` numbers and times up to 80, for the tiled attention.
fn wide(hd: usize, heads: usize, kv_heads: usize) -> ModelConfig {
    ModelConfig { d_model: hd * heads, d_ff: 48, max_seq_len: 80, ..config(true, heads, kv_heads) }
}

#[test]
fn a_model_whose_heads_are_tiled_trains_as_the_cpu_model_does_over_times_of_several_blocks() {
    // Heads of 16, 32 and 64 numbers take the tiled attention kernels, which stage the keys, values,
    // queries and gradients of a tile in shared memory; a time of 70 is a block of 64 and six
    // more, so that the second block has a few threads and the tiles are crossed more than
    // once. The head of 16 shares each key/value head between two query heads.
    compare_with(&wide(16, 4, 2), Hyper { clip_norm: 0.5, ..HYPER }, 1, 70, 2, true, 3e-2);
    compare_with(&wide(32, 2, 1), Hyper { clip_norm: 1.0e3, ..HYPER }, 1, 70, 2, false, 3e-2);
    compare_with(&wide(64, 2, 2), Hyper { clip_norm: 1.0e3, ..HYPER }, 1, 66, 2, false, 3e-2);
}

#[test]
fn the_loss_is_the_same_for_any_batch_and_changes_nothing() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let config = config(true, 4, 2);
    let cpu = cpu_model(&config, 2);
    let mut gpu = Trainer::new(device, &config, HYPER, 2, 4, &weights_of(&cpu)).unwrap();
    let before = gpu.parameters().unwrap();
    for seed in 0..3 {
        let (inputs, targets) = batch(&config, 2, 4, seed);
        let want = cpu.loss(&inputs, &targets, 2, 4).unwrap().item().unwrap();
        close("loss", &[gpu.loss(&inputs, &targets).unwrap()], &[want], 1e-4);
    }
    assert_eq!(gpu.step_count(), 0);
    assert_eq!(gpu.parameters().unwrap(), before, "asking for the loss changed a weight");
    assert!(gpu.moments().unwrap().iter().all(|(_, m, v)| m.iter().chain(v).all(|&x| x == 0.0)));
}

#[test]
fn a_step_that_fails_changes_no_weight_and_every_mistake_is_refused_with_its_reason() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let config = config(true, 4, 2);
    let mut cpu = cpu_model(&config, 3);
    // An embedding that is not a number: the logits, and so the loss, are not numbers.
    for p in cpu.parameters_mut() {
        if p.name() == "embed_tokens.weight" {
            p.set_data(&vec![f32::NAN; p.numel()]).unwrap();
        }
    }
    let mut gpu = Trainer::new(device, &config, HYPER, 2, 4, &weights_of(&cpu)).unwrap();
    // Compared as bits: NaN is not equal to itself.
    let bits = |gpu: &mut Trainer<HostDevice>| -> Vec<Vec<u32>> {
        gpu.parameters()
            .unwrap()
            .iter()
            .map(|(_, _, d)| d.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    let before = bits(&mut gpu);
    let (inputs, targets) = batch(&config, 2, 4, 1);
    let error = gpu.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(error.contains("loss at step 1") && error.contains("not a number"), "{error}");
    assert_eq!(bits(&mut gpu), before, "a failed step changed a weight");
    assert_eq!(gpu.step_count(), 0);
    assert!(gpu.moments().unwrap().iter().all(|(_, m, v)| m.iter().chain(v).all(|&x| x == 0.0)));

    let cases: [(&[usize], &[usize], f32, &str); 4] = [
        (&inputs[..5], &targets[..5], 0.01, "a batch is 8 tokens"),
        (&[99, 0, 0, 0, 0, 0, 0, 0], &targets, 0.01, "token 99 is not in a vocabulary of 40"),
        (&inputs, &[0, 0, 0, 0, 0, 0, 0, 40], 0.01, "token 40"),
        (&inputs, &targets, -1.0, "learning rate"),
    ];
    for (i, t, lr, message) in cases {
        let error = gpu.step(i, t, lr).unwrap_err().to_string();
        assert!(error.contains(message), "{message}: {error}");
    }
    assert!(gpu.loss(&inputs[..3], &targets[..3]).is_err());
}

#[test]
fn a_trainer_is_refused_for_every_wrong_size_setting_or_weight() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let config = config(true, 4, 2);
    let cpu = cpu_model(&config, 4);
    let weights = weights_of(&cpu);
    let make = |config: &ModelConfig, hyper: Hyper, b: usize, t: usize, w: &[Weights<'_>]| {
        Trainer::new(HostDevice::start().unwrap(), config, hyper, b, t, w)
            .err()
            .map(|e| e.to_string())
    };
    assert!(make(&config, HYPER, 2, 4, &weights).is_none());
    let said = |got: Option<String>, what: &str| {
        let got = got.unwrap_or_else(|| panic!("{what}: was not refused"));
        assert!(got.contains(what), "{what}: {got}");
    };
    said(make(&config, HYPER, 0, 4, &weights), "at least 1");
    said(make(&config, HYPER, 2, 17, &weights), "above the model's 16");
    // Four heads in a batch of 16,384 are 65,536 rows of blocks, one more than a grid has in y.
    said(
        make(&config, HYPER, 16_384, 4, &weights),
        "batch x heads is 65536, above the 65535 the attention launches can have in y",
    );
    said(
        make(&ModelConfig { n_heads: 3, ..config.clone() }, HYPER, 2, 4, &weights),
        "d_model must be divisible by the number of heads",
    );
    said(
        make(&ModelConfig { n_kv_heads: 3, ..config.clone() }, HYPER, 2, 4, &weights),
        "the number of heads must be divisible by the number of key/value heads",
    );
    // No heads at all: refused with the same words, not a division by zero.
    said(
        make(&ModelConfig { n_heads: 0, ..config.clone() }, HYPER, 2, 4, &weights),
        "d_model must be divisible by the number of heads",
    );
    said(
        make(
            &ModelConfig { d_model: 20, n_heads: 2, n_kv_heads: 2, ..config.clone() },
            HYPER,
            2,
            4,
            &weights[..0],
        ),
        "parameters",
    );
    said(
        make(&config, Hyper { clip_norm: 0.0, ..HYPER }, 2, 4, &weights),
        "settings are not allowed",
    );
    said(make(&config, Hyper { beta1: 1.0, ..HYPER }, 2, 4, &weights), "settings are not allowed");
    said(make(&config, Hyper { eps: 0.0, ..HYPER }, 2, 4, &weights), "settings are not allowed");
    said(make(&config, HYPER, 2, 4, &weights[1..]), "parameters");
    // The last weight is replaced by a second copy of the first, so nothing else is missing.
    let mut twice = weights.clone();
    let last = twice.len() - 1;
    twice[last] = twice[0];
    said(make(&config, HYPER, 2, 4, &twice), "is given twice");
    let mut missing = weights.clone();
    missing[1].name = "blocks.9.attn_norm.weight";
    said(make(&config, HYPER, 2, 4, &missing), "is missing");
    let short = vec![0.0f32; 3];
    let mut wrong = weights.clone();
    wrong[0] = Weights { name: weights[0].name, shape: &[40, 15], data: &short };
    said(make(&config, HYPER, 2, 4, &wrong), "has shape");
    // The right number of numbers in the wrong shape (the embedding turned on its side).
    let mut turned = weights.clone();
    turned[0] = Weights { shape: &[16, 40], ..weights[0] };
    said(make(&config, HYPER, 2, 4, &turned), "has shape");
    drop(device);
}

#[test]
fn the_host_device_refuses_a_launch_that_does_not_match_the_kernel_and_counts_what_it_runs() {
    let Some(mut device) = HostDevice::start() else {
        return;
    };
    let mut a = device.alloc_f32(4).unwrap();
    let error = device
        .launch(Kernel::ZeroF, ops::linear(4), &[Arg::Buffer(&a), Arg::I32(4)])
        .unwrap_err()
        .to_string();
    assert!(error.contains("zero_f: argument 1") && error.contains("I32"), "{error}");
    assert_eq!(device.launches, 0, "a refused launch must not reach the device");
    device.upload_f32(&mut a, &[1.0, 2.0, 3.0, 4.0]).unwrap();
    device.launch(Kernel::ZeroF, ops::linear(4), &[Arg::Buffer(&a), Arg::I64(4)]).unwrap();
    let mut out = [9.0f32; 4];
    device.download_f32(&a, &mut out).unwrap();
    assert_eq!(out, [0.0; 4]);
    assert_eq!(device.launches, 1);
    assert!(device.guards_intact());
}

/// A device that is another one with something wrong with it: the two numbers of the clipping
/// result, when they are copied back, say the norm of the gradient is not a number (`nan_norm`),
/// the launches of one kernel are dropped (`skip`), and the norm is twice what it is (`double`).
struct Tamper {
    inner: HostDevice,
    nan_norm: bool,
    double_norm: bool,
    skip: Option<Kernel>,
    /// How many launches of `skip` to drop (all of them if `None`).
    skip_times: Option<usize>,
}

impl Tamper {
    fn nan_norm(inner: HostDevice) -> Tamper {
        Tamper { inner, nan_norm: true, double_norm: false, skip: None, skip_times: None }
    }

    fn skipping(inner: HostDevice, kernel: Kernel) -> Tamper {
        Tamper { inner, nan_norm: false, double_norm: false, skip: Some(kernel), skip_times: None }
    }

    /// Drops only the first `times` launches of `kernel`: the first forward pass, say.
    fn skipping_first(inner: HostDevice, kernel: Kernel, times: usize) -> Tamper {
        Tamper {
            inner,
            nan_norm: false,
            double_norm: false,
            skip: Some(kernel),
            skip_times: Some(times),
        }
    }

    fn doubling_the_norm(inner: HostDevice) -> Tamper {
        Tamper { inner, nan_norm: false, double_norm: true, skip: None, skip_times: None }
    }
}

impl Device for Tamper {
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
        // The clipping result is the only buffer of two numbers the step copies back.
        if out.len() == 2 && buffer.elements == 2 {
            if self.nan_norm {
                out[1] = f32::NAN;
            }
            if self.double_norm {
                out[1] *= 2.0;
            }
        }
        Ok(())
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, HostBuffer>],
    ) -> midman_foundation::Result<()> {
        if self.skip == Some(kernel) {
            match &mut self.skip_times {
                None => return Ok(()),
                Some(left) if *left > 0 => {
                    *left -= 1;
                    return Ok(());
                }
                Some(_) => {}
            }
        }
        self.inner.launch(kernel, launch, args)
    }
}

#[test]
fn a_gradient_norm_that_is_not_a_number_stops_the_step_before_any_weight_changes() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let config = config(true, 4, 2);
    let cpu = cpu_model(&config, 5);
    let mut gpu =
        Trainer::new(Tamper::nan_norm(device), &config, HYPER, 2, 4, &weights_of(&cpu)).unwrap();
    let before = gpu.parameters().unwrap();
    let (inputs, targets) = batch(&config, 2, 4, 1);
    let error = gpu.step(&inputs, &targets, 0.01).unwrap_err().to_string();
    assert!(error.contains("gradient norm at step 1") && error.contains("not a number"), "{error}");
    assert_eq!(gpu.parameters().unwrap(), before, "a refused step changed a weight");
    assert_eq!(gpu.step_count(), 0);
}

#[test]
fn the_edges_of_what_is_allowed_are_where_they_are_said_to_be() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let config = config(true, 4, 2);
    let cpu = cpu_model(&config, 6);
    let weights = weights_of(&cpu);
    let make = |config: &ModelConfig, hyper: Hyper, b: usize, t: usize| {
        Trainer::new(
            HostDevice::start().unwrap(),
            config,
            hyper,
            b,
            t,
            &weights_of(&cpu_model(config, 6)),
        )
        .err()
        .map(|e| e.to_string())
    };
    // The longest sequence the model takes is allowed, and one more is not.
    assert!(make(&config, HYPER, 1, 16).is_none());
    assert!(make(&config, HYPER, 1, 17).is_some());
    // A head of odd size or above the registers is refused (d_model 12 with 4 heads: size 3;
    // 260 with 2 heads: size 130).
    let odd = ModelConfig { d_model: 12, n_heads: 4, n_kv_heads: 2, d_ff: 8, ..config.clone() };
    // The CPU model refuses these configurations too, so there are no weights to give: the sizes
    // are checked before the weights are looked at.
    let refused = |config: &ModelConfig, t: usize| {
        Trainer::new(HostDevice::start().unwrap(), config, HYPER, 1, t, &[])
            .err()
            .unwrap()
            .to_string()
    };
    assert!(refused(&odd, 4).contains("must be even"));
    let wide = ModelConfig {
        d_model: 260,
        n_heads: 2,
        n_kv_heads: 1,
        d_ff: 8,
        vocab_size: 8,
        n_layers: 1,
        ..config.clone()
    };
    assert!(refused(&wide, 2).contains("at most 128"));
    // Every optimiser setting is checked on its own.
    for hyper in [
        Hyper { beta1: -0.1, ..HYPER },
        Hyper { beta2: 1.0, ..HYPER },
        Hyper { beta2: -0.5, ..HYPER },
        Hyper { eps: f32::NAN, ..HYPER },
        Hyper { weight_decay: -0.1, ..HYPER },
        Hyper { weight_decay: f32::INFINITY, ..HYPER },
        Hyper { clip_norm: f32::INFINITY, ..HYPER },
    ] {
        assert!(
            make(&config, hyper, 1, 4).unwrap().contains("settings are not allowed"),
            "{hyper:?}"
        );
    }
    assert!(
        make(&config, Hyper { beta1: 0.0, beta2: 0.0, weight_decay: 0.0, ..HYPER }, 1, 4).is_none()
    );
    // Right shape and wrong amount of data, and a missing batch size.
    let mut short = weights.clone();
    let few = vec![0.0f32; 5];
    short[0] = Weights { data: &few, ..weights[0] };
    let error = Trainer::new(device, &config, HYPER, 2, 4, &short).err().unwrap().to_string();
    assert!(error.contains("has shape") && error.contains("5 numbers"), "{error}");
    // A learning rate of 0 is allowed and leaves the weights as they are, apart from nothing.
    let mut gpu =
        Trainer::new(HostDevice::start().unwrap(), &config, HYPER, 2, 4, &weights).unwrap();
    let before = gpu.parameters().unwrap();
    let (inputs, targets) = batch(&config, 2, 4, 3);
    gpu.step(&inputs, &targets, 0.0).unwrap();
    assert_eq!(gpu.parameters().unwrap(), before, "a learning rate of 0 changed a weight");
    // Only the targets of the wrong length, and only the inputs.
    assert!(gpu
        .step(&inputs, &targets[..7], 0.01)
        .unwrap_err()
        .to_string()
        .contains("a batch is 8 tokens"));
    assert!(gpu
        .step(&inputs[..7], &targets, 0.01)
        .unwrap_err()
        .to_string()
        .contains("a batch is 8 tokens"));
}

fn smoke_spec() -> Spec {
    Spec {
        preset: Preset::Smoke,
        vocab: None,
        batch: 2,
        seq: 8,
        steps: 2,
        seed: 3,
        lr: 0.02,
        profile_steps: 2,
    }
}

#[test]
fn the_check_runs_a_model_on_a_right_device_and_finds_everything_right() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let found = run_check(device, "the host", &smoke_spec()).unwrap();
    assert!(found.correct(), "{}", found.text());
    assert_eq!((found.device.as_str(), found.preset.as_str()), ("the host", "smoke"));
    assert_eq!((found.batch, found.seq, found.steps, found.tokens_per_step()), (2, 8, 2, 16));
    assert!(found.parameters > 0 && found.seconds > 0.0 && found.gflops() > 0.0);
    assert!(found.last_loss < found.first_loss, "{} -> {}", found.first_loss, found.last_loss);
    assert!(found.worst_gradient.1 <= 2e-3 && !found.worst_gradient.0.is_empty());
    assert!(found.text().contains("result: right"));
    // The device's numbers are its own: not the CPU's copied over.
    assert_eq!(found.loss_step, found.first_loss);
}

#[test]
fn the_profile_of_a_real_run_lists_every_kernel_a_step_launches_the_same_number_of_times_each_step()
{
    let Some(device) = HostDevice::start() else {
        return;
    };
    let found = run_check(device, "the host", &smoke_spec()).unwrap();
    assert_eq!(found.profile_steps, 2);
    assert!(found.profile_seconds > 0.0 && found.profile_ms_per_step() > 0.0);
    // Every launch of a step is in the table, and every step launches the same ones.
    let kernels: Vec<_> = found.profile.iter().filter(|l| !l.name.starts_with('(')).collect();
    for line in &found.profile {
        assert!(line.launches % 2 == 0 && line.launches > 0, "{line:?}");
        assert!(line.seconds > 0.0, "{line:?}");
        let known = line.name.starts_with('(') || Kernel::ALL.iter().any(|k| k.name() == line.name);
        assert!(known, "{}", line.name);
    }
    for name in
        ["matmul", "attn_fwd", "attn_bwd_dq", "ce_fwd_bwd", "adamw", "rmsnorm_fwd", "embed_fwd"]
    {
        assert!(kernels.iter().any(|l| l.name == name), "{name} missing from {:?}", found.profile);
    }
    // The matmul runs more often than anything else in a step. The copies are three uploads a
    // step (the batch's inputs and targets, and the zero the sum of squares starts from) and two
    // reads (the loss and the norm).
    let most = kernels.iter().max_by_key(|l| l.launches).unwrap();
    assert_eq!(most.name, "matmul");
    let copies = |name: &str| found.profile.iter().find(|l| l.name == name).map(|l| l.launches);
    assert_eq!(copies("(upload)"), Some(6), "{:?}", found.profile);
    assert_eq!(copies("(download)"), Some(4), "{:?}", found.profile);
    assert!(found.profile.windows(2).all(|w| w[0].seconds >= w[1].seconds));
    assert!(found.matmul_gflops().unwrap() > 0.0);
    assert!(found.text().contains("where a step's time goes"));
    // Taking no profile leaves the table empty and the check as it was.
    let device = HostDevice::start().unwrap();
    let plain = run_check(device, "the host", &Spec { profile_steps: 0, ..smoke_spec() }).unwrap();
    assert!(plain.profile.is_empty() && plain.profile_seconds == 0.0 && plain.correct());
    assert!(!plain.text().contains("where a step's time goes"));
}

#[test]
fn the_check_finds_a_device_that_leaves_a_kernel_out_and_names_what_is_wrong() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    // Without the turn back of the queries' and keys' gradients, those gradients are wrong
    // (and the embedding's, which they reach), while the loss itself is still right.
    let found =
        run_check(Tamper::skipping(device, Kernel::RopeBwd), "broken", &smoke_spec()).unwrap();
    assert!(found.losses_agree(), "the forward pass was not touched");
    assert!(!found.gradients_agree() && !found.correct(), "{}", found.text());
    assert!(found.text().contains("WRONG") && found.text().contains("result: WRONG"));
    let worst = &found.worst_gradient.0;
    assert!(
        worst.contains("q_proj")
            || worst.contains("k_proj")
            || worst.contains("embed")
            || worst.contains("attn_norm"),
        "{worst}"
    );
    // A device whose forward pass is wrong is found too, and by the gradients: at the weights a
    // model starts with, the MLP adds so little that the loss moves by less than its limit (5.7e-4
    // here, against 1e-3), which is why the check looks at every gradient and not only the loss.
    let Some(device) = HostDevice::start() else {
        return;
    };
    let broken =
        run_check(Tamper::skipping(device, Kernel::SwigluFwd), "broken", &smoke_spec()).unwrap();
    assert!(!broken.gradients_agree() && !broken.correct(), "{}", broken.text());
    // And one that does not even embed the tokens gives another loss from the start.
    let Some(device) = HostDevice::start() else {
        return;
    };
    let blind =
        run_check(Tamper::skipping(device, Kernel::EmbedFwd), "blind", &smoke_spec()).unwrap();
    assert!(!blind.losses_agree() && !blind.correct(), "{}", blind.text());

    assert!(broken.text().contains("WRONG"));
}

#[test]
fn the_check_compares_the_loss_before_the_step_on_its_own() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    // Only the first forward pass (the one for the loss alone) does not embed the tokens: the
    // step's own forward pass, and so its loss and gradients, are right.
    let found =
        run_check(Tamper::skipping_first(device, Kernel::EmbedFwd, 1), "once", &smoke_spec())
            .unwrap();
    assert!(
        (found.loss_step - found.loss_cpu).abs() / (1.0 + found.loss_cpu.abs()) < 1e-3,
        "the step's loss should be right: {}",
        found.text()
    );
    assert!(found.gradients_agree() && found.norms_agree(), "{}", found.text());
    assert!(!found.losses_agree() && !found.correct(), "{}", found.text());
}

#[test]
fn the_check_finds_a_wrong_norm_by_itself_when_the_loss_and_every_gradient_are_right() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let found = run_check(Tamper::doubling_the_norm(device), "norm", &smoke_spec()).unwrap();
    assert!(found.losses_agree() && found.gradients_agree() && found.trains(), "{}", found.text());
    assert!(!found.norms_agree() && !found.correct(), "{}", found.text());
    assert!(found.text().contains("gradient norm") && found.text().contains("WRONG"));
}

#[test]
fn the_check_stops_with_an_error_when_the_device_cannot_train() {
    let Some(device) = HostDevice::start() else {
        return;
    };
    let error = run_check(Tamper::nan_norm(device), "nan", &smoke_spec()).unwrap_err().to_string();
    assert!(error.contains("gradient norm") && error.contains("not a number"), "{error}");
    let Some(device) = HostDevice::start() else {
        return;
    };
    let error = run_check(device, "x", &Spec { batch: 0, ..smoke_spec() }).unwrap_err().to_string();
    assert!(error.contains("at least 1"), "{error}");
}

/// A trainer on a new host device, with the weights of `model`, for a batch of 2 x 8.
fn fresh(config: &ModelConfig, model: &MidManModel) -> Option<Trainer<HostDevice>> {
    let device = HostDevice::start()?;
    Some(Trainer::new(device, config, HYPER, 2, 8, &weights_of(model)).unwrap())
}

#[test]
fn a_saved_run_is_put_on_the_device_at_its_step_and_goes_on_as_the_run_it_was_saved_from() {
    let config = config(true, 2, 1);
    let model = cpu_model(&config, 3);
    let Some(mut first) = fresh(&config, &model) else {
        return;
    };
    let mut second = fresh(&config, &model).unwrap();
    let (inputs, targets) = batch(&config, 2, 8, 9);
    first.step(&inputs, &targets, 0.01).unwrap();
    first.step(&inputs, &targets, 0.01).unwrap();
    let (params, moments) = (first.parameters().unwrap(), first.moments().unwrap());
    let w: Vec<Weights<'_>> =
        params.iter().map(|(n, s, d)| Weights { name: n, shape: s, data: d }).collect();
    let m: Vec<SavedMoments<'_>> =
        moments.iter().map(|(n, m, v)| SavedMoments { name: n, m, v }).collect();
    second.restore(&SavedRun { step: 2, weights: &w, moments: &m }).unwrap();
    assert_eq!(second.step_count(), 2);
    // Both take the third step: the same loss, the same norm, and the same weights and moments
    // after it, which they only do if the step count (the bias correction) and the moments came.
    let (a, b) = (
        first.step(&inputs, &targets, 0.01).unwrap(),
        second.step(&inputs, &targets, 0.01).unwrap(),
    );
    close("loss", &[b.loss], &[a.loss], 1e-5);
    close("norm", &[b.grad_norm], &[a.grad_norm], 1e-4);
    assert_eq!((first.step_count(), second.step_count()), (3, 3));
    for ((name, _, x), (_, _, y)) in
        first.parameters().unwrap().iter().zip(second.parameters().unwrap().iter())
    {
        close(name, y, x, 1e-5);
    }
    for ((name, m1, v1), (_, m2, v2)) in
        first.moments().unwrap().iter().zip(second.moments().unwrap().iter())
    {
        close(&format!("{name} m"), m2, m1, 1e-5);
        close(&format!("{name} v"), v2, v1, 1e-5);
    }
}

#[test]
fn a_run_saved_before_any_step_puts_its_weights_on_the_device_and_nothing_else() {
    let config = config(true, 2, 1);
    let model = cpu_model(&config, 3);
    let other = cpu_model(&config, 4);
    let Some(mut trainer) = fresh(&config, &model) else {
        return;
    };
    let w = weights_of(&other);
    trainer.restore(&SavedRun { step: 0, weights: &w, moments: &[] }).unwrap();
    assert_eq!(trainer.step_count(), 0);
    for ((name, _, got), want) in trainer.parameters().unwrap().iter().zip(&w) {
        assert_eq!(name, want.name);
        assert_eq!(got.as_slice(), want.data, "{name}");
    }
    assert!(trainer
        .moments()
        .unwrap()
        .iter()
        .all(|(_, m, v)| m.iter().chain(v).all(|x| *x == 0.0)));
}

#[test]
fn a_saved_run_with_anything_wrong_in_it_is_refused_by_name_and_changes_nothing() {
    let config = config(true, 2, 1);
    let model = cpu_model(&config, 3);
    let other = cpu_model(&config, 4);
    let Some(mut stepped) = fresh(&config, &model) else {
        return;
    };
    let (inputs, targets) = batch(&config, 2, 8, 9);
    stepped.step(&inputs, &targets, 0.01).unwrap();
    let (params, moments) = (stepped.parameters().unwrap(), stepped.moments().unwrap());
    let good_w: Vec<Weights<'_>> = weights_of(&other);
    let good_m: Vec<SavedMoments<'_>> =
        moments.iter().map(|(n, m, v)| SavedMoments { name: n, m, v }).collect();
    // The trainer that has taken a step cannot be restored.
    let e = stepped.restore(&SavedRun { step: 1, weights: &good_w, moments: &good_m }).unwrap_err();
    assert!(e.to_string().contains("only a trainer that has taken no step can be restored"), "{e}");
    assert_eq!(stepped.parameters().unwrap(), params, "a refused restore changed a weight");

    let last = good_w.len() - 1;
    let broken = |what: &str,
                  w: &[Weights<'_>],
                  step: u64,
                  m: &[SavedMoments<'_>],
                  wanted: &str| {
        let mut trainer = fresh(&config, &model).unwrap();
        let before = trainer.parameters().unwrap();
        let e = trainer.restore(&SavedRun { step, weights: w, moments: m }).unwrap_err();
        assert!(e.to_string().contains(wanted), "{what}: `{wanted}` not in `{e}`");
        assert_eq!(trainer.step_count(), 0, "{what}");
        assert_eq!(
            trainer.parameters().unwrap(),
            before,
            "{what}: a refused restore changed a weight"
        );
        assert!(
            trainer.moments().unwrap().iter().all(|(_, m, v)| m.iter().chain(v).all(|x| *x == 0.0)),
            "{what}: a refused restore changed a moment"
        );
    };
    let n = good_w.len();
    broken(
        "too few weights",
        &good_w[..last],
        0,
        &[],
        &format!("the model has {n} parameters, a saved run has {last} weights"),
    );
    let mut renamed = good_w.clone();
    renamed[2].name = "nonsense";
    broken(
        "a weight missing",
        &renamed,
        0,
        &[],
        &format!("the saved weight {} is missing", good_w[2].name),
    );
    let mut twice = good_w.clone();
    twice[last].name = good_w[0].name;
    broken(
        "a weight twice",
        &twice,
        0,
        &[],
        &format!("the saved weight {} is given twice", good_w[0].name),
    );
    let wrong = [1usize];
    let mut shaped = good_w.clone();
    shaped[1].shape = &wrong;
    broken(
        "a shape",
        &shaped,
        0,
        &[],
        &format!("the saved weight {} has shape [1]", good_w[1].name),
    );
    let short = vec![0.0f32; good_w[1].data.len() - 1];
    let mut cut = good_w.clone();
    cut[1].data = &short;
    broken("a short weight", &cut, 0, &[], "numbers, not");
    let mut nan = good_w[3].data.to_vec();
    nan[0] = f32::NAN;
    let mut poisoned = good_w.clone();
    poisoned[3].data = &nan;
    broken(
        "a weight that is NaN",
        &poisoned,
        0,
        &[],
        &format!("saved weight {} holds a number that is not finite", good_w[3].name),
    );

    broken("moments at step 0", &good_w, 0, &good_m, "a run saved at step 0 has no moments");
    broken(
        "one moment at step 0",
        &good_w,
        0,
        &good_m[..1],
        "a run saved at step 0 has no moments",
    );
    let mn = good_m.len();
    broken(
        "too few moments",
        &good_w,
        1,
        &good_m[..mn - 1],
        &format!("the model has {n} parameters, a saved run has moments for {}", mn - 1),
    );
    let mut gone = good_m.clone();
    gone[4].name = "nonsense";
    broken(
        "moments missing",
        &good_w,
        1,
        &gone,
        &format!("the saved moments of {} are missing", good_m[4].name),
    );
    let mut dup = good_m.clone();
    dup[mn - 1].name = good_m[0].name;
    broken(
        "moments twice",
        &good_w,
        1,
        &dup,
        &format!("the saved moments of {} are given twice", good_m[0].name),
    );
    let few = vec![0.0f32; good_m[2].m.len() - 1];
    let mut thin = good_m.clone();
    thin[2].m = &few;
    broken("a short first moment", &good_w, 1, &thin, "numbers, not");
    let mut thin = good_m.clone();
    thin[2].v = &few;
    broken("a short second moment", &good_w, 1, &thin, "numbers, not");
    let mut bad_m = good_m[5].m.to_vec();
    bad_m[0] = f32::INFINITY;
    let mut inf = good_m.clone();
    inf[5].m = &bad_m;
    broken("an infinite first moment", &good_w, 1, &inf, "hold a number that is not allowed");
    let mut bad_v = good_m[5].v.to_vec();
    bad_v[0] = -1e-3;
    let mut neg = good_m.clone();
    neg[5].v = &bad_v;
    broken("a negative second moment", &good_w, 1, &neg, "hold a number that is not allowed");
    let mut bad_v = good_m[5].v.to_vec();
    bad_v[0] = f32::INFINITY;
    let mut infv = good_m.clone();
    infv[5].v = &bad_v;
    broken("an infinite second moment", &good_w, 1, &infv, "hold a number that is not allowed");
    let mut bad_v = good_m[5].v.to_vec();
    bad_v[0] = f32::NAN;
    let mut nanv = good_m.clone();
    nanv[5].v = &bad_v;
    broken("a NaN second moment", &good_w, 1, &nanv, "hold a number that is not allowed");
    // A second moment of exactly 0 is allowed (a weight that has had no gradient).
    let zero_v = vec![0.0f32; good_m[5].v.len()];
    let mut zero = good_m.clone();
    zero[5].v = &zero_v;
    let mut ok = fresh(&config, &model).unwrap();
    ok.restore(&SavedRun { step: 1, weights: &good_w, moments: &zero }).unwrap();
    assert_eq!(ok.step_count(), 1);
}
