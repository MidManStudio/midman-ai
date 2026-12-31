// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "step.rs"
// ============================================================================
//! A whole MidMan training step on a device: forward pass, loss, backward pass, gradient norm,
//! clipping and AdamW, with the weights, the gradients and the optimiser's moments on the
//! device and nothing leaving it but the loss and the gradient norm.
//!
//! It is the model of `midman-model` written out as launches of the kernels of `ops.rs`: the
//! same order of operations, the same layout of every weight (`[in, out]`), the same names of
//! the parameters. It is written once, over [`Device`], and `tests/step_host.rs` compares it,
//! run on a device that executes the kernel source on the CPU, with the CPU model's loss, its
//! gradients, its clipping and its optimiser over several steps.

use crate::device::{Arg, Device, Kernel};
use crate::ops::{self, MAX_GRID_Y, MAX_HEAD};
use midman_foundation::{Error, Result};
use midman_model_config::ModelConfig;
use midman_nn::RotaryTables;

/// The optimiser's settings, which do not change during a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hyper {
    /// The decay of the first moment.
    pub beta1: f32,
    /// The decay of the second moment.
    pub beta2: f32,
    /// Added under the square root of the second moment.
    pub eps: f32,
    /// Decay of the weights of matrices and embeddings.
    pub weight_decay: f32,
    /// The largest norm of the whole gradient.
    pub clip_norm: f32,
}

/// Whether `b` is not 0 and divides `a` exactly.
fn is_divisible(a: usize, b: usize) -> bool {
    b != 0 && (a / b) * b == a
}

/// Whether every optimiser setting is allowed: the decays in `[0, 1)`, `eps` and the clipping
/// norm above 0, the weight decay not below 0, and all of them numbers.
fn hyper_allowed(h: &Hyper) -> bool {
    (0.0..1.0).contains(&h.beta1)
        && (0.0..1.0).contains(&h.beta2)
        && h.eps > 0.0
        && h.eps.is_finite()
        && h.weight_decay >= 0.0
        && h.weight_decay.is_finite()
        && h.clip_norm > 0.0
        && h.clip_norm.is_finite()
}

/// A weight copied back from the device: its name, its shape and its numbers.
pub type NamedWeights = Vec<(String, Vec<usize>, Vec<f32>)>;

/// One named array of weights, in the model's layout.
#[derive(Debug, Clone, Copy)]
pub struct Weights<'a> {
    /// The name, as the model names it (`blocks.0.attn.q_proj.weight`).
    pub name: &'a str,
    /// The shape.
    pub shape: &'a [usize],
    /// The numbers, row-major.
    pub data: &'a [f32],
}

/// What a step reports.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Report {
    /// The mean cross-entropy of the batch.
    pub loss: f32,
    /// The norm of the whole gradient before clipping.
    pub grad_norm: f32,
}

/// The two moments of one parameter, as a saved run holds them.
#[derive(Debug, Clone, Copy)]
pub struct SavedMoments<'a> {
    /// The parameter's name.
    pub name: &'a str,
    /// The first moment, row-major like the parameter.
    pub m: &'a [f32],
    /// The second moment, row-major like the parameter.
    pub v: &'a [f32],
}

/// A run saved at some step: the weights and the optimiser's moments at that step.
#[derive(Debug, Clone, Copy)]
pub struct SavedRun<'a> {
    /// Optimiser steps taken when it was saved.
    pub step: u64,
    /// Every weight.
    pub weights: &'a [Weights<'a>],
    /// The moments of every parameter; none at step 0, all after it.
    pub moments: &'a [SavedMoments<'a>],
}

/// The sizes of one run, checked once.
#[derive(Debug, Clone, Copy)]
struct Sizes {
    batch: usize,
    seq: usize,
    /// Rows of every activation: `batch * seq`.
    n: usize,
    d: usize,
    kv: usize,
    f: usize,
    v: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    eps: f32,
}

impl Sizes {
    fn new(config: &ModelConfig, batch: usize, seq: usize) -> Result<Sizes> {
        let bad = |what: &str| Err(Error::invalid(format!("the GPU step: {what}")));
        if batch == 0 || seq == 0 {
            return bad("batch and sequence length must be at least 1");
        }
        if seq > config.max_seq_len {
            return bad(&format!(
                "sequence length {seq} is above the model's {}",
                config.max_seq_len
            ));
        }
        if !is_divisible(config.d_model, config.n_heads) {
            return bad("d_model must be divisible by the number of heads");
        }
        if !is_divisible(config.n_heads, config.n_kv_heads) {
            return bad("the number of heads must be divisible by the number of key/value heads");
        }
        let hd = config.d_model / config.n_heads;
        if !is_divisible(hd, 2) || hd > MAX_HEAD {
            return bad(&format!("the head size {hd} must be even and at most {MAX_HEAD}"));
        }
        let n = batch
            .checked_mul(seq)
            .ok_or_else(|| Error::invalid("the GPU step: batch x sequence overflows"))?;
        let kv = config.n_kv_heads * hd;
        let widest = [n, config.d_model, kv, config.d_ff, config.vocab_size, n * config.n_heads];
        if widest.iter().any(|&x| x == 0 || i32::try_from(x).is_err()) {
            return bad("a size is zero or does not fit in 32 bits");
        }
        if batch.saturating_mul(config.n_heads) > MAX_GRID_Y {
            return bad(&format!(
                "batch x heads is {}, above the {MAX_GRID_Y} the attention launches can have in y",
                batch.saturating_mul(config.n_heads)
            ));
        }
        Ok(Sizes {
            batch,
            seq,
            n,
            d: config.d_model,
            kv,
            f: config.d_ff,
            v: config.vocab_size,
            heads: config.n_heads,
            kv_heads: config.n_kv_heads,
            hd,
            eps: config.norm_eps,
        })
    }
}

/// The names and shapes of every parameter of the model, in the model's order.
fn expected(config: &ModelConfig, s: &Sizes) -> Vec<(String, Vec<usize>)> {
    let mut all = vec![("embed_tokens.weight".to_string(), vec![s.v, s.d])];
    for i in 0..config.n_layers {
        let b = format!("blocks.{i}");
        all.push((format!("{b}.attn_norm.weight"), vec![s.d]));
        all.push((format!("{b}.attn.q_proj.weight"), vec![s.d, s.d]));
        all.push((format!("{b}.attn.k_proj.weight"), vec![s.d, s.kv]));
        all.push((format!("{b}.attn.v_proj.weight"), vec![s.d, s.kv]));
        all.push((format!("{b}.attn.o_proj.weight"), vec![s.d, s.d]));
        all.push((format!("{b}.mlp_norm.weight"), vec![s.d]));
        all.push((format!("{b}.mlp.gate_proj.weight"), vec![s.d, s.f]));
        all.push((format!("{b}.mlp.up_proj.weight"), vec![s.d, s.f]));
        all.push((format!("{b}.mlp.down_proj.weight"), vec![s.f, s.d]));
    }
    all.push(("final_norm.weight".to_string(), vec![s.d]));
    if !config.tie_embeddings {
        all.push(("lm_head.weight".to_string(), vec![s.d, s.v]));
    }
    all
}

/// A parameter with its gradient and the optimiser's two moments.
struct Param<B> {
    name: String,
    shape: Vec<usize>,
    w: B,
    g: B,
    m: B,
    v: B,
}

impl<B> Param<B> {
    fn len(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Where the weights of a layer are in the list of parameters.
#[derive(Debug, Clone, Copy)]
struct Layer {
    attn_norm: usize,
    q: usize,
    k: usize,
    v: usize,
    o: usize,
    mlp_norm: usize,
    gate: usize,
    up: usize,
    down: usize,
}

/// What a layer's forward pass keeps for the backward pass.
struct Acts<B> {
    n1: B,
    inv1: B,
    q: B,
    k: B,
    v: B,
    attn: B,
    lse: B,
    h: B,
    n2: B,
    inv2: B,
    gate: B,
    up: B,
    act: B,
}

/// Buffers that live only inside a pass.
struct Scratch<B> {
    proj: B,
    mlp_out: B,
    nf: B,
    invf: B,
    logits: B,
    dlogits: B,
    row_loss: B,
    loss: B,
    dx: B,
    dh: B,
    dn: B,
    dnf: B,
    dact: B,
    dgate: B,
    dup: B,
    dattn: B,
    dq: B,
    dk: B,
    dv: B,
    dsum: B,
    acc: B,
    clip: B,
}

/// The launches, one method for each kernel, so the step reads as the model does.
struct Gpu<'a, D: Device> {
    dev: &'a mut D,
}

/// A size as the `int` a kernel takes (every size was checked to fit in `Sizes::new`).
fn int(n: usize) -> i32 {
    n as i32
}

impl<D: Device> Gpu<'_, D> {
    /// `c = a' x b' (+ beta c)`, `a'` being `m x k` and `b'` `k x n`; `a_t` says `a` is stored
    /// `k x m` (so `a'` is its transpose) and `b_t` that `b` is stored `n x k`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &mut self,
        a: &D::Buffer,
        b: &D::Buffer,
        c: &D::Buffer,
        (m, k, n): (usize, usize, usize),
        a_t: bool,
        b_t: bool,
        beta: f32,
    ) -> Result<()> {
        let (a_rs, a_cs) = if a_t { (1, m) } else { (k, 1) };
        let (b_rs, b_cs) = if b_t { (1, k) } else { (n, 1) };
        let (launch, zero_first) = ops::matmul(m, k, n, beta);
        if zero_first {
            self.zero(c, m * n)?;
        }
        self.dev.launch(
            Kernel::Matmul,
            launch,
            &[
                Arg::Buffer(a),
                Arg::Buffer(b),
                Arg::Buffer(c),
                Arg::I32(int(m)),
                Arg::I32(int(k)),
                Arg::I32(int(n)),
                Arg::I32(int(a_rs)),
                Arg::I32(int(a_cs)),
                Arg::I32(int(b_rs)),
                Arg::I32(int(b_cs)),
                Arg::F32(beta),
            ],
        )
    }

    fn norm_fwd(
        &mut self,
        x: &D::Buffer,
        w: &D::Buffer,
        y: &D::Buffer,
        inv: &D::Buffer,
        s: &Sizes,
    ) -> Result<()> {
        self.dev.launch(
            Kernel::RmsnormFwd,
            ops::linear(s.n),
            &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(y),
                Arg::Buffer(inv),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.d)),
                Arg::F32(s.eps),
            ],
        )
    }

    /// Adds the gradient through a norm to `dx` and that of its weight to `dw`.
    #[allow(clippy::too_many_arguments)]
    fn norm_bwd(
        &mut self,
        x: &D::Buffer,
        w: &D::Buffer,
        dy: &D::Buffer,
        inv: &D::Buffer,
        dx: &D::Buffer,
        dw: &D::Buffer,
        s: &Sizes,
    ) -> Result<()> {
        self.dev.launch(
            Kernel::RmsnormBwdDx,
            ops::linear(s.n),
            &[
                Arg::Buffer(x),
                Arg::Buffer(w),
                Arg::Buffer(dy),
                Arg::Buffer(inv),
                Arg::Buffer(dx),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.d)),
            ],
        )?;
        self.dev.launch(
            Kernel::RmsnormBwdDw,
            ops::linear(s.d),
            &[
                Arg::Buffer(x),
                Arg::Buffer(dy),
                Arg::Buffer(inv),
                Arg::Buffer(dw),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.d)),
            ],
        )
    }

    /// Turns the heads of `x` (`heads` of them in every row) by the rotary tables, or back.
    fn rope(
        &mut self,
        back: bool,
        x: &D::Buffer,
        tables: (&D::Buffer, &D::Buffer),
        heads: usize,
        s: &Sizes,
    ) -> Result<()> {
        let kernel = if back { Kernel::RopeBwd } else { Kernel::RopeFwd };
        self.dev.launch(
            kernel,
            ops::linear(s.n * heads * (s.hd / 2)),
            &[
                Arg::Buffer(x),
                Arg::Buffer(tables.0),
                Arg::Buffer(tables.1),
                Arg::I32(int(s.n)),
                Arg::I32(int(heads)),
                Arg::I32(int(s.hd)),
                Arg::I32(int(s.seq)),
            ],
        )
    }

    fn add(&mut self, a: &D::Buffer, b: &D::Buffer, c: &D::Buffer, n: usize) -> Result<()> {
        self.dev.launch(
            Kernel::Add,
            ops::linear(n),
            &[Arg::Buffer(a), Arg::Buffer(b), Arg::Buffer(c), Arg::I64(n as i64)],
        )
    }

    fn copy(&mut self, src: &D::Buffer, dst: &D::Buffer, n: usize) -> Result<()> {
        self.dev.launch(
            Kernel::CopyF,
            ops::linear(n),
            &[Arg::Buffer(src), Arg::Buffer(dst), Arg::I64(n as i64)],
        )
    }

    fn zero(&mut self, a: &D::Buffer, n: usize) -> Result<()> {
        self.dev.launch(Kernel::ZeroF, ops::linear(n), &[Arg::Buffer(a), Arg::I64(n as i64)])
    }
}

/// A training run on a device.
pub struct Trainer<D: Device> {
    dev: D,
    config: ModelConfig,
    hyper: Hyper,
    s: Sizes,
    params: Vec<Param<D::Buffer>>,
    embed: usize,
    final_norm: usize,
    head: Option<usize>,
    layers: Vec<Layer>,
    /// The stream of the residual: the embedding, then the output of every layer.
    streams: Vec<D::Buffer>,
    acts: Vec<Acts<D::Buffer>>,
    scratch: Scratch<D::Buffer>,
    ids: D::Buffer,
    targets: D::Buffer,
    cos: D::Buffer,
    sin: D::Buffer,
    step: u64,
}

impl<D: Device> Trainer<D> {
    /// Puts a model's weights on the device and makes room for a step on `batch` sequences of
    /// `seq` tokens. The optimiser starts with empty moments, at step 0.
    ///
    /// # Errors
    ///
    /// Returns an error if a size or a setting is not allowed, a weight is missing, repeated, of
    /// another shape than the model's or not named by the model, or the device refuses.
    pub fn new(
        mut dev: D,
        config: &ModelConfig,
        hyper: Hyper,
        batch: usize,
        seq: usize,
        weights: &[Weights<'_>],
    ) -> Result<Trainer<D>> {
        if !hyper_allowed(&hyper) {
            return Err(Error::invalid("the GPU step: the optimiser settings are not allowed"));
        }
        let s = Sizes::new(config, batch, seq)?;
        let wanted = expected(config, &s);
        if weights.len() != wanted.len() {
            return Err(Error::invalid(format!(
                "the GPU step: the model has {} parameters, {} were given",
                wanted.len(),
                weights.len()
            )));
        }
        let mut params = Vec::with_capacity(wanted.len());
        for (name, shape) in &wanted {
            let mut found = weights.iter().filter(|w| w.name == name);
            let w = found.next().ok_or_else(|| {
                Error::invalid(format!("the GPU step: the weight {name} is missing"))
            })?;
            if found.next().is_some() {
                return Err(Error::invalid(format!(
                    "the GPU step: the weight {name} is given twice"
                )));
            }
            let len: usize = shape.iter().product();
            if w.shape != shape.as_slice() || w.data.len() != len {
                return Err(Error::invalid(format!(
                    "the GPU step: the weight {name} has shape {:?} and {} numbers, not {shape:?}",
                    w.shape,
                    w.data.len()
                )));
            }
            let (mut wb, gb, mb, vb) = (
                dev.alloc_f32(len)?,
                dev.alloc_f32(len)?,
                dev.alloc_f32(len)?,
                dev.alloc_f32(len)?,
            );
            dev.upload_f32(&mut wb, w.data)?;
            params.push(Param {
                name: name.clone(),
                shape: shape.clone(),
                w: wb,
                g: gb,
                m: mb,
                v: vb,
            });
        }
        let index = |name: &str| {
            params.iter().position(|p| p.name == name).expect("names come from the same list")
        };
        let layers: Vec<Layer> = (0..config.n_layers)
            .map(|i| {
                let b = format!("blocks.{i}");
                Layer {
                    attn_norm: index(&format!("{b}.attn_norm.weight")),
                    q: index(&format!("{b}.attn.q_proj.weight")),
                    k: index(&format!("{b}.attn.k_proj.weight")),
                    v: index(&format!("{b}.attn.v_proj.weight")),
                    o: index(&format!("{b}.attn.o_proj.weight")),
                    mlp_norm: index(&format!("{b}.mlp_norm.weight")),
                    gate: index(&format!("{b}.mlp.gate_proj.weight")),
                    up: index(&format!("{b}.mlp.up_proj.weight")),
                    down: index(&format!("{b}.mlp.down_proj.weight")),
                }
            })
            .collect();
        let (embed, final_norm) = (index("embed_tokens.weight"), index("final_norm.weight"));
        let head = if config.tie_embeddings { None } else { Some(index("lm_head.weight")) };

        let mut f32s = |n: usize| dev.alloc_f32(n);
        let (nd, nkv, nf, nh) = (s.n * s.d, s.n * s.kv, s.n * s.f, s.n * s.heads);
        let streams = (0..=config.n_layers).map(|_| f32s(nd)).collect::<Result<Vec<_>>>()?;
        let acts = (0..config.n_layers)
            .map(|_| {
                Ok(Acts {
                    n1: f32s(nd)?,
                    inv1: f32s(s.n)?,
                    q: f32s(nd)?,
                    k: f32s(nkv)?,
                    v: f32s(nkv)?,
                    attn: f32s(nd)?,
                    lse: f32s(nh)?,
                    h: f32s(nd)?,
                    n2: f32s(nd)?,
                    inv2: f32s(s.n)?,
                    gate: f32s(nf)?,
                    up: f32s(nf)?,
                    act: f32s(nf)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch = Scratch {
            proj: f32s(nd)?,
            mlp_out: f32s(nd)?,
            nf: f32s(nd)?,
            invf: f32s(s.n)?,
            logits: f32s(s.n * s.v)?,
            dlogits: f32s(s.n * s.v)?,
            row_loss: f32s(s.n)?,
            loss: f32s(1)?,
            dx: f32s(nd)?,
            dh: f32s(nd)?,
            dn: f32s(nd)?,
            dnf: f32s(nd)?,
            dact: f32s(nf)?,
            dgate: f32s(nf)?,
            dup: f32s(nf)?,
            dattn: f32s(nd)?,
            dq: f32s(nd)?,
            dk: f32s(nkv)?,
            dv: f32s(nkv)?,
            dsum: f32s(nh)?,
            acc: dev.alloc_f64(1)?,
            clip: dev.alloc_f32(2)?,
        };
        let (ids, targets) = (dev.alloc_i32(s.n)?, dev.alloc_i32(s.n)?);
        let rope = RotaryTables::new(s.hd, config.max_seq_len, config.rope_theta)?;
        let used = s.seq * (s.hd / 2);
        let (mut cos, mut sin) = (dev.alloc_f32(used)?, dev.alloc_f32(used)?);
        dev.upload_f32(&mut cos, &rope.cos().data()[..used])?;
        dev.upload_f32(&mut sin, &rope.sin().data()[..used])?;
        Ok(Trainer {
            dev,
            config: config.clone(),
            hyper,
            s,
            params,
            embed,
            final_norm,
            head,
            layers,
            streams,
            acts,
            scratch,
            ids,
            targets,
            cos,
            sin,
            step: 0,
        })
    }

    /// The number of optimiser steps taken.
    pub fn step_count(&self) -> u64 {
        self.step
    }

    /// The device, for what a caller needs besides the step (its name, its memory).
    pub fn device(&mut self) -> &mut D {
        &mut self.dev
    }

    /// The mean cross-entropy of the model on one batch, with nothing changed.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has the wrong size or a token the model does not have, or
    /// the device fails.
    pub fn loss(&mut self, inputs: &[usize], targets: &[usize]) -> Result<f32> {
        self.load_batch(inputs, targets)?;
        self.forward()?;
        self.cross_entropy()
    }

    /// One training step on a batch with learning rate `lr`: the loss, the gradients, their
    /// norm, the clipping and the AdamW update, all on the device. If the loss or the norm of
    /// the gradient is not a number, nothing has been changed and an error says so.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has the wrong size or a token the model does not have, the
    /// loss or the gradient norm is not finite, or the device fails.
    pub fn step(&mut self, inputs: &[usize], targets: &[usize], lr: f32) -> Result<Report> {
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(Error::invalid(format!(
                "the GPU step: the learning rate {lr} is not allowed"
            )));
        }
        let loss = self.forward_backward(inputs, targets)?;
        let grad_norm = self.clip()?;
        self.take_step(lr, grad_norm)?;
        Ok(Report { loss, grad_norm })
    }

    /// The first half of a step: the loss on a batch and the gradient of every parameter, left on
    /// the device, not clipped. Nothing else changes: not a weight, not a moment, not the step
    /// count. `step` is this, the clipping and the update; a run over several devices does this
    /// on each, averages the gradients on the host (see `parallel.rs`) and then calls
    /// [`Trainer::apply_gradients`] on each.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has the wrong size or a token the model does not have, the
    /// loss is not finite, or the device fails.
    pub fn forward_backward(&mut self, inputs: &[usize], targets: &[usize]) -> Result<f32> {
        self.load_batch(inputs, targets)?;
        self.forward()?;
        let loss = self.cross_entropy()?;
        if !loss.is_finite() {
            return Err(Error::invalid(format!(
                "the loss at step {} is {loss}, not a number",
                self.step + 1
            )));
        }
        self.backward()?;
        Ok(loss)
    }

    /// The second half of a step with the gradients given: they replace the device's gradients,
    /// `sumsq` (the sum of their squares, taken by the caller in `f64`) gives the norm that the
    /// clipping reads, and AdamW updates every weight. Two trainers given the same gradients and
    /// the same sum take the same step to the last bit, which is what keeps the copies of a model
    /// on several devices equal. Returns the norm of the gradient before clipping. If it is not
    /// a number nothing has been changed and an error says so.
    ///
    /// # Errors
    ///
    /// Returns an error if the learning rate is not allowed, the gradients are not one array of
    /// the right length for each parameter, `sumsq` is below 0, the norm is not finite, or the
    /// device fails.
    pub fn apply_gradients(&mut self, grads: &[Vec<f32>], sumsq: f64, lr: f32) -> Result<f32> {
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(Error::invalid(format!(
                "the GPU step: the learning rate {lr} is not allowed"
            )));
        }
        if grads.len() != self.params.len() {
            return Err(Error::invalid(format!(
                "the GPU step: the model has {} parameters, {} gradients were given",
                self.params.len(),
                grads.len()
            )));
        }
        for (p, g) in self.params.iter().zip(grads) {
            if g.len() != p.len() {
                return Err(Error::invalid(format!(
                    "the GPU step: the gradient of {} has {} numbers, the weight {}",
                    p.name,
                    g.len(),
                    p.len()
                )));
            }
        }
        if sumsq < 0.0 {
            return Err(Error::invalid(format!(
                "the GPU step: the sum of squares {sumsq} is below 0"
            )));
        }
        let Trainer { dev, params, scratch, .. } = self;
        for (p, g) in params.iter_mut().zip(grads) {
            dev.upload_f32(&mut p.g, g)?;
        }
        dev.upload_f64(&mut scratch.acc, &[sumsq])?;
        let grad_norm = self.clip_factor()?;
        self.take_step(lr, grad_norm)?;
        Ok(grad_norm)
    }

    /// Every gradient from the last backward pass, copied back to the host into `out`, one array
    /// for each parameter in the model's order. `out` is made the right shape, and what it had
    /// room for is kept, so a run that does this every step does not allocate every step.
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    pub fn download_gradients(&mut self, out: &mut Vec<Vec<f32>>) -> Result<()> {
        out.resize_with(self.params.len(), Vec::new);
        for (p, data) in self.params.iter().zip(out.iter_mut()) {
            data.resize(p.len(), 0.0);
            self.dev.download_f32(&p.g, data)?;
        }
        Ok(())
    }

    /// The end of a step: the norm is checked, AdamW runs on the clipped gradients and the step
    /// is counted. Nothing is changed unless the norm is a number.
    fn take_step(&mut self, lr: f32, grad_norm: f32) -> Result<()> {
        if !grad_norm.is_finite() {
            return Err(Error::invalid(format!(
                "the gradient norm at step {} is {grad_norm}, not a number",
                self.step + 1
            )));
        }
        self.update(lr)?;
        self.step += 1;
        Ok(())
    }

    /// Every weight, copied back to the host, in the model's order.
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    pub fn parameters(&mut self) -> Result<NamedWeights> {
        let mut all = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let mut data = vec![0.0; p.len()];
            self.dev.download_f32(&p.w, &mut data)?;
            all.push((p.name.clone(), p.shape.clone(), data));
        }
        Ok(all)
    }

    /// The gradient of every parameter from the last step, before clipping, copied back to the
    /// host, in the model's order. It is whatever the last `step` left there: `loss` does not
    /// touch it, and before the first step it is zero.
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    pub fn gradients(&mut self) -> Result<NamedWeights> {
        let mut all = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let mut data = vec![0.0; p.len()];
            self.dev.download_f32(&p.g, &mut data)?;
            all.push((p.name.clone(), p.shape.clone(), data));
        }
        Ok(all)
    }

    /// The optimiser's two moments of every parameter, copied back to the host, in the model's
    /// order: the name, the first moment and the second.
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    #[allow(clippy::type_complexity)]
    pub fn moments(&mut self) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
        let mut all = Vec::with_capacity(self.params.len());
        for p in &self.params {
            let (mut m, mut v) = (vec![0.0; p.len()], vec![0.0; p.len()]);
            self.dev.download_f32(&p.m, &mut m)?;
            self.dev.download_f32(&p.v, &mut v)?;
            all.push((p.name.clone(), m, v));
        }
        Ok(all)
    }

    /// Puts a saved run on the device: the weights, the moments and the step count. The next
    /// step is then the one after the saved step, with the bias correction of that step. Only a
    /// trainer that has taken no step can be restored, and nothing changes unless everything in
    /// `saved` is acceptable.
    ///
    /// # Errors
    ///
    /// Returns an error if the trainer has taken a step, a weight is missing, repeated, of
    /// another shape or not a number, the saved step is 0 and there are moments, or it is above
    /// 0 and a parameter's moments are missing, repeated, of another length, not numbers or
    /// (the second moment) below 0, or the device fails.
    pub fn restore(&mut self, saved: &SavedRun<'_>) -> Result<()> {
        if self.step != 0 {
            return Err(Error::invalid(
                "the GPU step: only a trainer that has taken no step can be restored",
            ));
        }
        let Trainer { dev, params, step, .. } = self;
        if saved.weights.len() != params.len() {
            return Err(Error::invalid(format!(
                "the GPU step: the model has {} parameters, a saved run has {} weights",
                params.len(),
                saved.weights.len()
            )));
        }
        let mut weights = Vec::with_capacity(params.len());
        for p in params.iter() {
            let mut found = saved.weights.iter().filter(|w| w.name == p.name);
            let w = found.next().ok_or_else(|| {
                Error::invalid(format!("the GPU step: the saved weight {} is missing", p.name))
            })?;
            if found.next().is_some() {
                return Err(Error::invalid(format!(
                    "the GPU step: the saved weight {} is given twice",
                    p.name
                )));
            }
            if w.shape != p.shape.as_slice() || w.data.len() != p.len() {
                return Err(Error::invalid(format!(
                    "the GPU step: the saved weight {} has shape {:?} and {} numbers, not {:?}",
                    p.name,
                    w.shape,
                    w.data.len(),
                    p.shape
                )));
            }
            if !w.data.iter().all(|x| x.is_finite()) {
                return Err(Error::invalid(format!(
                    "the GPU step: the saved weight {} holds a number that is not finite",
                    p.name
                )));
            }
            weights.push(w.data);
        }
        let mut moments = Vec::new();
        if saved.step == 0 {
            if !saved.moments.is_empty() {
                return Err(Error::invalid(
                    "the GPU step: a run saved at step 0 has no moments, but some were given",
                ));
            }
        } else {
            if saved.moments.len() != params.len() {
                return Err(Error::invalid(format!(
                    "the GPU step: the model has {} parameters, a saved run has moments for {}",
                    params.len(),
                    saved.moments.len()
                )));
            }
            for p in params.iter() {
                let mut found = saved.moments.iter().filter(|m| m.name == p.name);
                let m = found.next().ok_or_else(|| {
                    Error::invalid(format!(
                        "the GPU step: the saved moments of {} are missing",
                        p.name
                    ))
                })?;
                if found.next().is_some() {
                    return Err(Error::invalid(format!(
                        "the GPU step: the saved moments of {} are given twice",
                        p.name
                    )));
                }
                if m.m.len() != p.len() || m.v.len() != p.len() {
                    return Err(Error::invalid(format!(
                        "the GPU step: the saved moments of {} hold {} and {} numbers, not {}",
                        p.name,
                        m.m.len(),
                        m.v.len(),
                        p.len()
                    )));
                }
                if !m.m.iter().all(|x| x.is_finite())
                    || !m.v.iter().all(|x| x.is_finite() && *x >= 0.0)
                {
                    return Err(Error::invalid(format!(
                        "the GPU step: the saved moments of {} hold a number that is not allowed",
                        p.name
                    )));
                }
                moments.push(*m);
            }
        }
        for (i, p) in params.iter_mut().enumerate() {
            dev.upload_f32(&mut p.w, weights[i])?;
            if let Some(m) = moments.get(i) {
                dev.upload_f32(&mut p.m, m.m)?;
                dev.upload_f32(&mut p.v, m.v)?;
            }
        }
        *step = saved.step;
        Ok(())
    }

    fn load_batch(&mut self, inputs: &[usize], targets: &[usize]) -> Result<()> {
        let n = self.s.n;
        if inputs.len() != n || targets.len() != n {
            return Err(Error::invalid(format!(
                "the GPU step: a batch is {n} tokens ({} x {}), not {} inputs and {} targets",
                self.s.batch,
                self.s.seq,
                inputs.len(),
                targets.len()
            )));
        }
        let convert = |tokens: &[usize]| -> Result<Vec<i32>> {
            tokens
                .iter()
                .map(|&t| {
                    if t < self.s.v {
                        Ok(int(t))
                    } else {
                        Err(Error::invalid(format!(
                            "the GPU step: token {t} is not in a vocabulary of {}",
                            self.s.v
                        )))
                    }
                })
                .collect()
        };
        let (ids, targets) = (convert(inputs)?, convert(targets)?);
        self.dev.upload_i32(&mut self.ids, &ids)?;
        self.dev.upload_i32(&mut self.targets, &targets)
    }

    /// The forward pass, up to the logits, keeping what the backward pass reads.
    fn forward(&mut self) -> Result<()> {
        let Trainer {
            dev,
            s,
            params,
            embed,
            final_norm,
            head,
            layers,
            streams,
            acts,
            scratch,
            ids,
            cos,
            sin,
            ..
        } = self;
        let s = *s;
        let mut g = Gpu { dev };
        let w = |i: usize| &params[i].w;
        g.dev.launch(
            Kernel::EmbedFwd,
            ops::linear(s.n * s.d),
            &[
                Arg::Buffer(w(*embed)),
                Arg::Buffer(&*ids),
                Arg::Buffer(&streams[0]),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.d)),
            ],
        )?;
        for (l, layer) in layers.iter().enumerate() {
            let (x_in, x_out, a) = (&streams[l], &streams[l + 1], &acts[l]);
            g.norm_fwd(x_in, w(layer.attn_norm), &a.n1, &a.inv1, &s)?;
            g.gemm(&a.n1, w(layer.q), &a.q, (s.n, s.d, s.d), false, false, 0.0)?;
            g.gemm(&a.n1, w(layer.k), &a.k, (s.n, s.d, s.kv), false, false, 0.0)?;
            g.gemm(&a.n1, w(layer.v), &a.v, (s.n, s.d, s.kv), false, false, 0.0)?;
            g.rope(false, &a.q, (&*cos, &*sin), s.heads, &s)?;
            g.rope(false, &a.k, (&*cos, &*sin), s.kv_heads, &s)?;
            g.dev.launch(
                Kernel::AttnFwd,
                ops::attention(s.batch * s.heads, s.seq),
                &[
                    Arg::Buffer(&a.q),
                    Arg::Buffer(&a.k),
                    Arg::Buffer(&a.v),
                    Arg::Buffer(&a.attn),
                    Arg::Buffer(&a.lse),
                    Arg::I32(int(s.batch)),
                    Arg::I32(int(s.seq)),
                    Arg::I32(int(s.heads)),
                    Arg::I32(int(s.kv_heads)),
                    Arg::I32(int(s.hd)),
                ],
            )?;
            g.gemm(&a.attn, w(layer.o), &scratch.proj, (s.n, s.d, s.d), false, false, 0.0)?;
            g.add(x_in, &scratch.proj, &a.h, s.n * s.d)?;
            g.norm_fwd(&a.h, w(layer.mlp_norm), &a.n2, &a.inv2, &s)?;
            g.gemm(&a.n2, w(layer.gate), &a.gate, (s.n, s.d, s.f), false, false, 0.0)?;
            g.gemm(&a.n2, w(layer.up), &a.up, (s.n, s.d, s.f), false, false, 0.0)?;
            g.dev.launch(
                Kernel::SwigluFwd,
                ops::linear(s.n * s.f),
                &[
                    Arg::Buffer(&a.gate),
                    Arg::Buffer(&a.up),
                    Arg::Buffer(&a.act),
                    Arg::I64((s.n * s.f) as i64),
                ],
            )?;
            g.gemm(&a.act, w(layer.down), &scratch.mlp_out, (s.n, s.f, s.d), false, false, 0.0)?;
            g.add(&a.h, &scratch.mlp_out, x_out, s.n * s.d)?;
        }
        let last = &streams[layers.len()];
        g.norm_fwd(last, w(*final_norm), &scratch.nf, &scratch.invf, &s)?;
        match head {
            // Tied: the logits are nf x embedding^T, and the embedding is stored [vocab, d].
            None => {
                g.gemm(&scratch.nf, w(*embed), &scratch.logits, (s.n, s.d, s.v), false, true, 0.0)
            }
            Some(h) => {
                g.gemm(&scratch.nf, w(*h), &scratch.logits, (s.n, s.d, s.v), false, false, 0.0)
            }
        }
    }

    /// The loss and its gradient with respect to the logits; the loss is copied to the host.
    fn cross_entropy(&mut self) -> Result<f32> {
        let Trainer { dev, s, scratch, targets, .. } = self;
        dev.launch(
            Kernel::CeFwdBwd,
            ops::linear(s.n),
            &[
                Arg::Buffer(&scratch.logits),
                Arg::Buffer(&*targets),
                Arg::Buffer(&scratch.dlogits),
                Arg::Buffer(&scratch.row_loss),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.v)),
            ],
        )?;
        dev.launch(
            Kernel::MeanF,
            ops::single(),
            &[Arg::Buffer(&scratch.row_loss), Arg::Buffer(&scratch.loss), Arg::I32(int(s.n))],
        )?;
        let mut loss = [0.0f32];
        dev.download_f32(&scratch.loss, &mut loss)?;
        Ok(loss[0])
    }

    /// The backward pass: the gradient of every parameter, from the gradient of the logits.
    fn backward(&mut self) -> Result<()> {
        let Trainer {
            dev,
            s,
            params,
            embed,
            final_norm,
            head,
            layers,
            streams,
            acts,
            scratch,
            ids,
            cos,
            sin,
            ..
        } = self;
        let s = *s;
        let mut g = Gpu { dev };
        let (w, dw) = (|i: usize| &params[i].w, |i: usize| &params[i].g);
        // Every gradient starts at zero: the norms', the embedding's and the layers' weights' are
        // added to. (A weight gradient is a product the card cuts along the rows, and adding
        // saves zeroing it again.)
        for p in params.iter() {
            g.zero(&p.g, p.len())?;
        }
        let sc = &*scratch;
        // The output projection and the final norm.
        let last = &streams[layers.len()];
        match head {
            None => {
                g.gemm(&sc.dlogits, &sc.nf, dw(*embed), (s.v, s.n, s.d), true, false, 0.0)?;
                g.gemm(&sc.dlogits, w(*embed), &sc.dnf, (s.n, s.v, s.d), false, false, 0.0)?;
            }
            Some(h) => {
                g.gemm(&sc.nf, &sc.dlogits, dw(*h), (s.d, s.n, s.v), true, false, 0.0)?;
                g.gemm(&sc.dlogits, w(*h), &sc.dnf, (s.n, s.v, s.d), false, true, 0.0)?;
            }
        }
        g.zero(&sc.dx, s.n * s.d)?;
        g.norm_bwd(last, w(*final_norm), &sc.dnf, &sc.invf, &sc.dx, dw(*final_norm), &s)?;
        for (l, layer) in layers.iter().enumerate().rev() {
            let (x_in, a) = (&streams[l], &acts[l]);
            // The MLP: out = h + down(silu(gate(n2)) * up(n2)).
            g.gemm(&a.act, &sc.dx, dw(layer.down), (s.f, s.n, s.d), true, false, 1.0)?;
            g.gemm(&sc.dx, w(layer.down), &sc.dact, (s.n, s.d, s.f), false, true, 0.0)?;
            g.dev.launch(
                Kernel::SwigluBwd,
                ops::linear(s.n * s.f),
                &[
                    Arg::Buffer(&a.gate),
                    Arg::Buffer(&a.up),
                    Arg::Buffer(&sc.dact),
                    Arg::Buffer(&sc.dgate),
                    Arg::Buffer(&sc.dup),
                    Arg::I64((s.n * s.f) as i64),
                ],
            )?;
            g.gemm(&a.n2, &sc.dgate, dw(layer.gate), (s.d, s.n, s.f), true, false, 1.0)?;
            g.gemm(&a.n2, &sc.dup, dw(layer.up), (s.d, s.n, s.f), true, false, 1.0)?;
            g.gemm(&sc.dgate, w(layer.gate), &sc.dn, (s.n, s.f, s.d), false, true, 0.0)?;
            g.gemm(&sc.dup, w(layer.up), &sc.dn, (s.n, s.f, s.d), false, true, 1.0)?;
            g.copy(&sc.dx, &sc.dh, s.n * s.d)?;
            g.norm_bwd(&a.h, w(layer.mlp_norm), &sc.dn, &a.inv2, &sc.dh, dw(layer.mlp_norm), &s)?;
            // Attention: h = x + o(attention(rope(q(n1)), rope(k(n1)), v(n1))).
            g.gemm(&a.attn, &sc.dh, dw(layer.o), (s.d, s.n, s.d), true, false, 1.0)?;
            g.gemm(&sc.dh, w(layer.o), &sc.dattn, (s.n, s.d, s.d), false, true, 0.0)?;
            g.dev.launch(
                Kernel::AttnBwdPrep,
                ops::linear(s.n * s.heads),
                &[
                    Arg::Buffer(&sc.dattn),
                    Arg::Buffer(&a.attn),
                    Arg::Buffer(&sc.dsum),
                    Arg::I32(int(s.n * s.heads)),
                    Arg::I32(int(s.hd)),
                ],
            )?;
            g.dev.launch(
                Kernel::AttnBwdDq,
                ops::attention(s.batch * s.heads, s.seq),
                &[
                    Arg::Buffer(&a.q),
                    Arg::Buffer(&a.k),
                    Arg::Buffer(&a.v),
                    Arg::Buffer(&sc.dattn),
                    Arg::Buffer(&a.lse),
                    Arg::Buffer(&sc.dsum),
                    Arg::Buffer(&sc.dq),
                    Arg::I32(int(s.batch)),
                    Arg::I32(int(s.seq)),
                    Arg::I32(int(s.heads)),
                    Arg::I32(int(s.kv_heads)),
                    Arg::I32(int(s.hd)),
                ],
            )?;
            g.dev.launch(
                Kernel::AttnBwdDkv,
                ops::attention(s.batch * s.kv_heads, s.seq),
                &[
                    Arg::Buffer(&a.q),
                    Arg::Buffer(&a.k),
                    Arg::Buffer(&a.v),
                    Arg::Buffer(&sc.dattn),
                    Arg::Buffer(&a.lse),
                    Arg::Buffer(&sc.dsum),
                    Arg::Buffer(&sc.dk),
                    Arg::Buffer(&sc.dv),
                    Arg::I32(int(s.batch)),
                    Arg::I32(int(s.seq)),
                    Arg::I32(int(s.heads)),
                    Arg::I32(int(s.kv_heads)),
                    Arg::I32(int(s.hd)),
                ],
            )?;
            g.rope(true, &sc.dq, (&*cos, &*sin), s.heads, &s)?;
            g.rope(true, &sc.dk, (&*cos, &*sin), s.kv_heads, &s)?;
            g.gemm(&a.n1, &sc.dq, dw(layer.q), (s.d, s.n, s.d), true, false, 1.0)?;
            g.gemm(&a.n1, &sc.dk, dw(layer.k), (s.d, s.n, s.kv), true, false, 1.0)?;
            g.gemm(&a.n1, &sc.dv, dw(layer.v), (s.d, s.n, s.kv), true, false, 1.0)?;
            g.gemm(&sc.dq, w(layer.q), &sc.dn, (s.n, s.d, s.d), false, true, 0.0)?;
            g.gemm(&sc.dk, w(layer.k), &sc.dn, (s.n, s.kv, s.d), false, true, 1.0)?;
            g.gemm(&sc.dv, w(layer.v), &sc.dn, (s.n, s.kv, s.d), false, true, 1.0)?;
            // The gradient of the layer's input: the one that went round it plus the one through the norm.
            g.copy(&sc.dh, &sc.dx, s.n * s.d)?;
            g.norm_bwd(x_in, w(layer.attn_norm), &sc.dn, &a.inv1, &sc.dx, dw(layer.attn_norm), &s)?;
        }
        g.dev.launch(
            Kernel::EmbedBwd,
            ops::linear(s.n * s.d),
            &[
                Arg::Buffer(&sc.dx),
                Arg::Buffer(&*ids),
                Arg::Buffer(dw(*embed)),
                Arg::I32(int(s.n)),
                Arg::I32(int(s.d)),
            ],
        )
    }

    /// The norm of the whole gradient and the factor that clips it, on the device; the norm is
    /// copied to the host. The factor stays where AdamW reads it.
    fn clip(&mut self) -> Result<f32> {
        let Trainer { dev, params, scratch, .. } = self;
        dev.upload_f64(&mut scratch.acc, &[0.0])?;
        for p in params.iter() {
            dev.launch(
                Kernel::Sumsq,
                ops::sum_of_squares(p.len()),
                &[Arg::Buffer(&p.g), Arg::I64(p.len() as i64), Arg::Buffer(&scratch.acc)],
            )?;
        }
        self.clip_factor()
    }

    /// The clipping factor from the sum of squares on the device, left where AdamW reads it; the
    /// norm is copied to the host.
    fn clip_factor(&mut self) -> Result<f32> {
        let Trainer { dev, scratch, hyper, .. } = self;
        dev.launch(
            Kernel::ClipFactor,
            ops::single(),
            &[Arg::Buffer(&scratch.acc), Arg::F32(hyper.clip_norm), Arg::Buffer(&scratch.clip)],
        )?;
        let mut out = [0.0f32; 2];
        dev.download_f32(&scratch.clip, &mut out)?;
        Ok(out[1])
    }

    /// AdamW on every parameter, reading the clipping factor from the device.
    fn update(&mut self, lr: f32) -> Result<()> {
        let Trainer { dev, params, scratch, hyper, step, .. } = self;
        let (step_size, bias2_sqrt) = ops::adamw_scalars(hyper.beta1, hyper.beta2, lr, *step + 1);
        for p in params.iter() {
            let decay = ops::decay_factor(lr, hyper.weight_decay, p.shape.len());
            dev.launch(
                Kernel::Adamw,
                ops::linear(p.len()),
                &[
                    Arg::Buffer(&p.w),
                    Arg::Buffer(&p.g),
                    Arg::Buffer(&p.m),
                    Arg::Buffer(&p.v),
                    Arg::I64(p.len() as i64),
                    Arg::Buffer(&scratch.clip),
                    Arg::F32(hyper.beta1),
                    Arg::F32(hyper.beta2),
                    Arg::F32(hyper.eps),
                    Arg::F32(decay),
                    Arg::F32(step_size),
                    Arg::F32(bias2_sqrt),
                ],
            )?;
        }
        Ok(())
    }

    /// The model's configuration.
    pub fn config(&self) -> &ModelConfig {
        &self.config
    }
}
