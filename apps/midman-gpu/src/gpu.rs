// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "gpu.rs"
// ============================================================================
//! The CUDA side of the probe, built only with the `cuda` feature: the card, the compiled
//! kernels, NVIDIA's `cuBLAS` where the machine has it, and the timing and checking of each on
//! one shape.
//!
//! This is the one place the crate opts out of the workspace's `unsafe_code = "deny"`: starting
//! a kernel is `unsafe` in `cudarc`, because the driver trusts the arguments to match the
//! kernel's signature. Each launch has the three matrices, the three sizes, the four strides and
//! `beta` in the order the kernels declare them, and the sizes are checked to fit the card's
//! 32-bit ints first.
#![allow(unsafe_code)]

use crate::cpu;
use crate::kernels::{by_columns, strides, Kernel, KERNELS};
use crate::probe::{gflops, measure, Row, Shape};
use cudarc::cublas::safe::{Gemm, GemmConfig};
use cudarc::cublas::{sys::cublasOperation_t, CudaBlas};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::compile_ptx;
use std::sync::Arc;

/// A card, a stream to put work on, and the kernels compiled for it.
pub struct Gpu {
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    functions: Vec<(Kernel, CudaFunction)>,
    blas: Result<CudaBlas, String>,
}

impl Gpu {
    /// Why NVIDIA's product is not measured, if it is not.
    pub fn without_cublas(&self) -> Option<&str> {
        self.blas.as_ref().err().map(String::as_str)
    }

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

/// `cuBLAS` on this stream, or why it cannot be had. Like the driver, a library that is not
/// there makes the loader panic.
fn open_blas(stream: &Arc<CudaStream>) -> Result<CudaBlas, String> {
    let opened = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        CudaBlas::new(stream.clone()).map_err(|e| format!("cuBLAS would not start: {e:?}"))
    }));
    opened.unwrap_or_else(|_| Err("the cuBLAS library could not be loaded".to_string()))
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
        let blas = open_blas(&stream);
        Ok(Gpu { ctx, stream, functions, blas })
    });
    match opened {
        Ok(result) => result,
        Err(_) => Err("the CUDA driver or NVRTC could not be loaded (is there an NVIDIA driver and the CUDA toolkit?)".to_string()),
    }
}

/// One product on the card: the operands as the shape stores them, the result, and what the
/// CPU says four of its rows are.
struct Product<'a> {
    shape: &'a Shape,
    stream: &'a Arc<CudaStream>,
    a: CudaSlice<f32>,
    b: CudaSlice<f32>,
    c: CudaSlice<f32>,
    rows: Vec<usize>,
    want: Vec<f32>,
}

fn fail(what: &str, e: cudarc::driver::DriverError) -> String {
    format!("{what}: {e}")
}

fn to_i32(v: usize) -> Result<i32, String> {
    i32::try_from(v).map_err(|_| format!("{v} does not fit a 32-bit int"))
}

impl Product<'_> {
    /// Times `one`, which starts one product into `c`, and checks what it left there.
    fn time<F>(&mut self, name: &'static str, min_ms: f64, mut one: F) -> Result<Row, String>
    where
        F: FnMut(&mut Self) -> Result<(), String>,
    {
        // Each kernel starts from the same nothing, so none is checked against another's answer.
        self.stream.memset_zeros(&mut self.c).map_err(|e| fail("cannot clear c", e))?;
        let (seconds, _) = measure(min_ms, |count| {
            for _ in 0..count {
                one(self)?;
            }
            self.stream.synchronize().map_err(|e| fail("the kernel did not finish", e))
        })?;
        let c = self.stream.clone_dtoh(&self.c).map_err(|e| fail("cannot copy c back", e))?;
        let n = self.shape.n;
        let mut got = Vec::with_capacity(self.rows.len() * n);
        for &r in &self.rows {
            got.extend_from_slice(&c[r * n..(r + 1) * n]);
        }
        Ok(Row {
            shape: self.shape.label,
            kernel: name,
            ms: seconds * 1000.0,
            gflops: gflops(self.shape.flops(), seconds),
            error: cpu::max_rel_err(&got, &self.want),
        })
    }

    /// Starts one of our kernels: clears `c` first if the grid is cut along `k`, which is part
    /// of what the cut costs.
    fn launch(&mut self, kernel: &Kernel, function: &CudaFunction) -> Result<(), String> {
        let Shape { m, k, n, a_t, b_t, .. } = *self.shape;
        let grid = kernel.grid(m, k, n);
        if grid.2 > 1 {
            self.stream.memset_zeros(&mut self.c).map_err(|e| fail("cannot clear c", e))?;
        }
        let cfg = LaunchConfig {
            grid_dim: grid,
            block_dim: (kernel.block.0, kernel.block.1, 1),
            shared_mem_bytes: 0,
        };
        let (mi, ki, ni) = (to_i32(m)?, to_i32(k)?, to_i32(n)?);
        let [a_rs, a_cs, b_rs, b_cs] = strides(m, k, n, a_t, b_t);
        let (a_rs, a_cs, b_rs, b_cs) = (to_i32(a_rs)?, to_i32(a_cs)?, to_i32(b_rs)?, to_i32(b_cs)?);
        let beta = 0.0f32;
        let mut builder = self.stream.launch_builder(function);
        builder.arg(&self.a).arg(&self.b).arg(&mut self.c).arg(&mi).arg(&ki).arg(&ni);
        builder.arg(&a_rs).arg(&a_cs).arg(&b_rs).arg(&b_cs).arg(&beta);
        // SAFETY: every kernel takes three float pointers, seven ints and a float, in this order;
        // `a` holds m * k floats, `b` k * n and `c` m * n, the strides are those of how they were
        // filled, and the sizes were checked to fit.
        unsafe { builder.launch(cfg) }.map_err(|e| fail("launch failed", e))?;
        Ok(())
    }

    /// Starts NVIDIA's product.
    fn cublas(&mut self, blas: &CudaBlas) -> Result<(), String> {
        let Shape { m, k, n, a_t, b_t, .. } = *self.shape;
        let args = by_columns(m, k, n, a_t, b_t);
        let op = |transpose: bool| {
            if transpose {
                cublasOperation_t::CUBLAS_OP_T
            } else {
                cublasOperation_t::CUBLAS_OP_N
            }
        };
        let cfg = GemmConfig {
            transa: op(args.transpose_first),
            transb: op(args.transpose_second),
            m: to_i32(args.m)?,
            n: to_i32(args.n)?,
            k: to_i32(args.k)?,
            alpha: 1.0f32,
            lda: to_i32(args.lda)?,
            ldb: to_i32(args.ldb)?,
            beta: 0.0f32,
            ldc: to_i32(args.ldc)?,
        };
        // SAFETY: `by_columns` gives sizes and leading dimensions that stay inside `b` (k * n
        // floats, given first), `a` (m * k) and `c` (m * n).
        unsafe { blas.gemm(cfg, &self.b, &self.a, &mut self.c) }
            .map_err(|e| format!("cuBLAS failed: {e:?}"))
    }
}

/// Times every kernel, and `cuBLAS` if it is there, on `shape` and checks each answer against
/// the CPU's.
///
/// # Errors
///
/// The driver's message, or a message that the shape does not fit.
pub fn run_shape(gpu: &Gpu, shape: &Shape, min_ms: f64) -> Result<Vec<Row>, String> {
    let (m, k, n) = (shape.m, shape.k, shape.n);
    let a_host = cpu::random_matrix(1, m, k);
    let b_host = cpu::random_matrix(2, k, n);
    let rows = cpu::sample_rows(m);
    let want = cpu::rows_ref(&a_host, &b_host, k, n, &rows);
    let a_stored = if shape.a_t { cpu::transpose(&a_host, m, k) } else { a_host };
    let b_stored = if shape.b_t { cpu::transpose(&b_host, k, n) } else { b_host };
    let stream = &gpu.stream;
    let a = stream.clone_htod(&a_stored).map_err(|e| fail("cannot copy a to the card", e))?;
    let b = stream.clone_htod(&b_stored).map_err(|e| fail("cannot copy b to the card", e))?;
    let c = stream.alloc_zeros::<f32>(m * n).map_err(|e| fail("cannot allocate c", e))?;
    let mut product = Product { shape, stream, a, b, c, rows, want };
    let mut out = Vec::new();
    for (kernel, function) in &gpu.functions {
        out.push(product.time(kernel.name, min_ms, |p| p.launch(kernel, function))?);
    }
    if let Ok(blas) = &gpu.blas {
        out.push(product.time("cublas", min_ms, |p| p.cublas(blas))?);
    }
    Ok(out)
}
