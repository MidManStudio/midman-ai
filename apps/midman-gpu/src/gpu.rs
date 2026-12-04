// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "gpu.rs"
// ============================================================================
//! The CUDA side, built only with the `cuda` feature: the card, the compiled kernels, and the
//! timing and checking of one kernel on one shape.
//!
//! This is the one place the crate opts out of the workspace's `unsafe_code = "deny"`: starting
//! a kernel is `unsafe` in `cudarc`, because the driver trusts the arguments to match the
//! kernel's signature. Each launch has the three matrices and the three sizes in the order the
//! kernels declare them, and the sizes are checked to fit the card's 32-bit ints first.
#![allow(unsafe_code)]

use crate::cpu;
use crate::kernels::{Kernel, KERNELS};
use crate::probe::{gflops, measure, Row, Shape};
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;

/// A card, a stream to put work on, and the kernels compiled for it.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    functions: Vec<(Kernel, CudaFunction)>,
}

impl Gpu {
    /// The card's name.
    ///
    /// # Errors
    ///
    /// The driver's message.
    pub fn name(&self) -> Result<String, String> {
        self.ctx.name().map_err(|e| format!("cannot read the device name: {e}"))
    }

    /// The card's compute capability, major and minor.
    ///
    /// # Errors
    ///
    /// The driver's message.
    pub fn capability(&self) -> Result<(i32, i32), String> {
        self.ctx
            .compute_capability()
            .map_err(|e| format!("cannot read the compute capability: {e}"))
    }
}

/// Opens card 0 and compiles every kernel for it. A driver that is not there can make the
/// loader panic instead of giving an error, so that is turned into an error too.
///
/// # Errors
///
/// A message that says whether the driver, the card or the compiler is the problem.
pub fn open() -> Result<Gpu, String> {
    let opened = std::panic::catch_unwind(|| {
        let ctx = CudaContext::new(0).map_err(|e| format!("no usable CUDA device: {e}"))?;
        let stream = ctx.default_stream();
        let mut functions = Vec::new();
        for kernel in KERNELS {
            let ptx = compile_ptx(kernel.source)
                .map_err(|e| format!("NVRTC could not compile the {} kernel: {e}", kernel.name))?;
            let module = ctx
                .load_module(ptx)
                .map_err(|e| format!("cannot load the {} kernel: {e}", kernel.name))?;
            let function = module.load_function(kernel.entry).map_err(|e| {
                format!("cannot find {} in the {} kernel: {e}", kernel.entry, kernel.name)
            })?;
            functions.push((kernel, function));
        }
        Ok(Gpu { ctx, stream, functions })
    });
    match opened {
        Ok(result) => result,
        Err(_) => Err("the CUDA driver or NVRTC could not be loaded (is there an NVIDIA driver and the CUDA toolkit?)".to_string()),
    }
}

/// Times every kernel on `shape` and checks each answer against the CPU's.
///
/// # Errors
///
/// The driver's message, or a message that the shape does not fit.
pub fn run_shape(gpu: &Gpu, shape: &Shape, min_ms: f64) -> Result<Vec<Row>, String> {
    let (m, k, n) = (shape.m, shape.k, shape.n);
    let to_i32 =
        |v: usize| i32::try_from(v).map_err(|_| format!("{} does not fit a 32-bit int", v));
    let (mi, ki, ni) = (to_i32(m)?, to_i32(k)?, to_i32(n)?);
    let a_host = cpu::random_matrix(1, m, k);
    let b_host = cpu::random_matrix(2, k, n);
    let rows = cpu::sample_rows(m);
    let want = cpu::rows_ref(&a_host, &b_host, k, n, &rows);
    let stream = &gpu.stream;
    let fail = |what: &str, e: cudarc::driver::DriverError| format!("{what}: {e}");
    let a_dev = stream.clone_htod(&a_host).map_err(|e| fail("cannot copy a to the card", e))?;
    let b_dev = stream.clone_htod(&b_host).map_err(|e| fail("cannot copy b to the card", e))?;
    let mut c_dev =
        stream.alloc_zeros::<f32>(m * n).map_err(|e| fail("cannot allocate c on the card", e))?;
    let mut out = Vec::new();
    for (kernel, function) in &gpu.functions {
        let (gx, gy) = kernel.grid(m, n);
        let cfg = LaunchConfig {
            grid_dim: (gx, gy, 1),
            block_dim: (kernel.block.0, kernel.block.1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = |count: usize| -> Result<(), String> {
            for _ in 0..count {
                let mut builder = stream.launch_builder(function);
                builder.arg(&a_dev).arg(&b_dev).arg(&mut c_dev).arg(&mi).arg(&ki).arg(&ni);
                // SAFETY: the kernel takes three float pointers and three ints, in this order;
                // `a` holds m * k floats, `b` k * n and `c` m * n, and the sizes were checked to fit.
                unsafe { builder.launch(cfg) }.map_err(|e| fail("launch failed", e))?;
            }
            stream.synchronize().map_err(|e| fail("the kernel did not finish", e))
        };
        let (seconds, _) = measure(min_ms, &mut launch)?;
        let c_host = stream.clone_dtoh(&c_dev).map_err(|e| fail("cannot copy c back", e))?;
        let mut got = Vec::with_capacity(rows.len() * n);
        for &r in &rows {
            got.extend_from_slice(&c_host[r * n..(r + 1) * n]);
        }
        out.push(Row {
            shape: shape.label,
            kernel: kernel.name,
            ms: seconds * 1000.0,
            gflops: gflops(shape.flops(), seconds),
            error: cpu::max_rel_err(&got, &want),
        });
    }
    Ok(out)
}
