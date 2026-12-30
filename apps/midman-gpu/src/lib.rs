// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "lib.rs"
// ============================================================================
//! midman-gpu: what is a free GPU worth to MidMan?
//!
//! MidMan trains on CPU, and a measured throughput of about 3,000 tokens a second for a 3.4M
//! model puts a 30M model at weeks and a 100M model at most of a year. Free GPU time exists
//! (Kaggle gives a T4 for about 30 hours a week), so before a GPU backend is built this crate
//! asks the one question that decides whether it is worth building: how fast do hand-written
//! CUDA kernels multiply the matrices of MidMan's own models, next to the CPU kernel the
//! project already has?
//!
//! The kernels (`kernels`) are CUDA C source held as strings, compiled when the program runs;
//! the host side (`gpu`, behind the `cuda` feature) loads the driver and NVRTC at run time with
//! the `cudarc` crate; the CPU side (`cpu`) is a reference and a timing of `midman-tensor`;
//! `probe` times and checks every kernel, and NVIDIA's `cuBLAS`, on every shape. Commands: `probe`, `help`, `version`.
//!
//! `ops` is the next step: the CUDA kernels of a whole training step (forward, backward and
//! the optimiser) with the launch geometry for each, tested on the CPU against the CPU model's
//! own operations and gradients. `device` is the trait a training step runs on, with its
//! kernel calls checked against the kernels' own declarations, and `step` is the whole step
//! (forward pass, loss, backward pass, clipping, AdamW) written once over it.
//!
//! `parallel` spreads a step over several devices: each has a copy of the model and a share of
//! every batch, and the host averages their gradients between the backward pass and AdamW.

pub mod check;
pub mod commands;
pub mod cpu;
#[cfg(feature = "cuda")]
pub mod cuda_device;
pub mod device;
#[cfg(feature = "cuda")]
pub mod gpu;
pub mod kernels;
pub mod ops;
pub mod parallel;
pub mod probe;
pub mod profile;
pub mod step;
pub mod train;

pub use commands::run;
