// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "cuda_device.rs"
// ============================================================================
//! The device that runs the training kernels on a card, built only with the `cuda` feature.
//!
//! It owns one card (card 0, or the one `open_index` is given, for a run over several cards),
//! compiles `ops::SOURCE` once with NVRTC for the card's compute capability,
//! and implements [`Device`] with one stream, so calls run in order. Like `gpu.rs` it opts out of
//! the workspace's `unsafe_code = "deny"`: starting a kernel is `unsafe` in `cudarc`, because the
//! driver trusts the arguments to match the kernel's signature. Every launch is checked first
//! against the parameter list read out of the kernel's own source (`device::check_args`), and
//! the geometry comes from `ops.rs`, so what is left to trust is the sizes the step gives its
//! buffers, which `tests/step_host.rs` checks on the CPU device with a guard after every buffer.
#![allow(unsafe_code)]

use crate::device::{check_args, Arg, Device, Kernel};
use crate::ops::{self, Launch};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DriverError, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
use midman_foundation::{Error, Result};
use std::sync::Arc;

/// A block of memory on the card, of one of the three kinds the step uses.
pub enum CudaBuffer {
    /// `f32`.
    F32(CudaSlice<f32>),
    /// `i32`.
    I32(CudaSlice<i32>),
    /// `f64`.
    F64(CudaSlice<f64>),
}

impl CudaBuffer {
    fn len(&self) -> usize {
        match self {
            CudaBuffer::F32(s) => s.len(),
            CudaBuffer::I32(s) => s.len(),
            CudaBuffer::F64(s) => s.len(),
        }
    }

    fn kind(&self) -> &'static str {
        match self {
            CudaBuffer::F32(_) => "f32",
            CudaBuffer::I32(_) => "i32",
            CudaBuffer::F64(_) => "f64",
        }
    }
}

/// One card with every training kernel compiled for it.
pub struct CudaDevice {
    stream: Arc<CudaStream>,
    /// Indexed by `Kernel as usize`.
    functions: Vec<CudaFunction>,
    name: String,
    capability: (i32, i32),
}

fn driver(what: &str, e: DriverError) -> Error {
    Error::invalid(format!("CUDA: {what}: {e}"))
}

impl CudaDevice {
    /// Opens card 0 and compiles the training kernels for it (see [`CudaDevice::open_index`]).
    ///
    /// # Errors
    ///
    /// A message saying why there is no usable card, or that NVRTC refused the kernels.
    pub fn open() -> std::result::Result<CudaDevice, String> {
        CudaDevice::open_index(0)
    }

    /// Opens card `index` and compiles the training kernels for it. A driver that is not there
    /// can make the loading panic, which is caught and said in words. An index at or above the
    /// number of cards is refused saying how many there are.
    ///
    /// # Errors
    ///
    /// A message saying why there is no usable card, or that NVRTC refused the kernels.
    pub fn open_index(index: usize) -> std::result::Result<CudaDevice, String> {
        let opened = std::panic::catch_unwind(move || {
            let count =
                CudaContext::device_count().map_err(|e| format!("no usable CUDA device: {e}"))?;
            if index >= count.max(0) as usize {
                return Err(format!(
                    "no CUDA device {index}: the machine has {count} (they are numbered from 0)"
                ));
            }
            let ctx = CudaContext::new(index)
                .map_err(|e| format!("no usable CUDA device {index}: {e}"))?;
            let name = ctx.name().map_err(|e| format!("cannot read the device name: {e}"))?;
            let capability = ctx
                .compute_capability()
                .map_err(|e| format!("cannot read the compute capability: {e}"))?;
            let arch = ops::nvrtc_arch(capability.0, capability.1)?;
            let ptx = compile_ptx_with_opts(
                ops::SOURCE,
                CompileOptions { arch: Some(arch), ..Default::default() },
            )
            .map_err(|e| format!("NVRTC refused the training kernels (target {arch}): {e}"))?;
            let module = ctx
                .load_module(ptx)
                .map_err(|e| format!("cannot load the training kernels: {e}"))?;
            let functions = Kernel::ALL
                .iter()
                .map(|k| {
                    module.load_function(k.name()).map_err(|e| {
                        format!("the kernel {} is not in the compiled module: {e}", k.name())
                    })
                })
                .collect::<std::result::Result<Vec<_>, String>>()?;
            Ok(CudaDevice { stream: ctx.default_stream(), functions, name, capability })
        });
        match opened {
            Ok(result) => result,
            Err(_) => Err("the CUDA driver or NVRTC could not be loaded (is there an NVIDIA driver and the CUDA toolkit?)".to_string()),
        }
    }

    /// The card's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The card's compute capability, major and minor.
    pub fn capability(&self) -> (i32, i32) {
        self.capability
    }

    fn check_upload(buffer: &CudaBuffer, kind: &str, n: usize) -> Result<()> {
        if buffer.kind() != kind || buffer.len() != n {
            return Err(Error::invalid(format!(
                "CUDA: an upload of {n} {kind} into a buffer of {} {}",
                buffer.len(),
                buffer.kind()
            )));
        }
        Ok(())
    }
}

impl Device for CudaDevice {
    type Buffer = CudaBuffer;

    fn alloc_f32(&mut self, n: usize) -> Result<CudaBuffer> {
        self.stream
            .alloc_zeros::<f32>(n)
            .map(CudaBuffer::F32)
            .map_err(|e| driver("cannot allocate", e))
    }

    fn alloc_i32(&mut self, n: usize) -> Result<CudaBuffer> {
        self.stream
            .alloc_zeros::<i32>(n)
            .map(CudaBuffer::I32)
            .map_err(|e| driver("cannot allocate", e))
    }

    fn alloc_f64(&mut self, n: usize) -> Result<CudaBuffer> {
        self.stream
            .alloc_zeros::<f64>(n)
            .map(CudaBuffer::F64)
            .map_err(|e| driver("cannot allocate", e))
    }

    fn upload_f32(&mut self, buffer: &mut CudaBuffer, data: &[f32]) -> Result<()> {
        Self::check_upload(buffer, "f32", data.len())?;
        let CudaBuffer::F32(slice) = buffer else { unreachable!("the kind was checked") };
        self.stream.memcpy_htod(data, slice).map_err(|e| driver("cannot copy to the card", e))?;
        self.stream.synchronize().map_err(|e| driver("cannot wait for the copy", e))
    }

    fn upload_i32(&mut self, buffer: &mut CudaBuffer, data: &[i32]) -> Result<()> {
        Self::check_upload(buffer, "i32", data.len())?;
        let CudaBuffer::I32(slice) = buffer else { unreachable!("the kind was checked") };
        self.stream.memcpy_htod(data, slice).map_err(|e| driver("cannot copy to the card", e))?;
        self.stream.synchronize().map_err(|e| driver("cannot wait for the copy", e))
    }

    fn upload_f64(&mut self, buffer: &mut CudaBuffer, data: &[f64]) -> Result<()> {
        Self::check_upload(buffer, "f64", data.len())?;
        let CudaBuffer::F64(slice) = buffer else { unreachable!("the kind was checked") };
        self.stream.memcpy_htod(data, slice).map_err(|e| driver("cannot copy to the card", e))?;
        self.stream.synchronize().map_err(|e| driver("cannot wait for the copy", e))
    }

    fn download_f32(&mut self, buffer: &CudaBuffer, out: &mut [f32]) -> Result<()> {
        let CudaBuffer::F32(slice) = buffer else {
            return Err(Error::invalid(format!(
                "CUDA: a download of f32 from a buffer of {}",
                buffer.kind()
            )));
        };
        if slice.len() != out.len() {
            return Err(Error::invalid(format!(
                "CUDA: a download of {} numbers from a buffer of {}",
                out.len(),
                slice.len()
            )));
        }
        // The copy waits for every launch before it on the stream.
        self.stream.synchronize().map_err(|e| driver("a kernel failed", e))?;
        self.stream.memcpy_dtoh(slice, out).map_err(|e| driver("cannot copy from the card", e))?;
        self.stream.synchronize().map_err(|e| driver("cannot wait for the copy", e))
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, CudaBuffer>],
    ) -> Result<()> {
        check_args(kernel, args)?;
        let config =
            LaunchConfig { grid_dim: launch.grid, block_dim: launch.block, shared_mem_bytes: 0 };
        let mut builder = self.stream.launch_builder(&self.functions[kernel as usize]);
        for arg in args {
            match arg {
                Arg::Buffer(CudaBuffer::F32(s)) => {
                    builder.arg(s);
                }
                Arg::Buffer(CudaBuffer::I32(s)) => {
                    builder.arg(s);
                }
                Arg::Buffer(CudaBuffer::F64(s)) => {
                    builder.arg(s);
                }
                Arg::I32(v) => {
                    builder.arg(v);
                }
                Arg::I64(v) => {
                    builder.arg(v);
                }
                Arg::F32(v) => {
                    builder.arg(v);
                }
            }
        }
        // SAFETY: the arguments are the kernel's own parameters in order and of the same kinds
        // (`check_args` read them from its declaration); the buffers are the step's, sized for
        // the shapes it launches with; the geometry is `ops.rs`'s for those sizes; and there is
        // one stream, so no buffer is used by two launches at once.
        unsafe { builder.launch(config) }
            .map(|_| ())
            .map_err(|e| driver(&format!("launching {} failed", kernel.name()), e))
    }

    fn finish(&mut self) -> Result<()> {
        self.stream.synchronize().map_err(|e| driver("a kernel failed", e))
    }
}
