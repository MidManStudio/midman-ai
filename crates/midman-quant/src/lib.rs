// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "lib.rs"
// ============================================================================
//! midman-quant: low-bit quantization of weights, in the way of TurboQuant's MSE quantizer.
//!
//! A vector (a group of weights) is scaled to unit length, rotated by a random orthogonal map
//! (a randomized Hadamard transform), and each coordinate is then replaced by the nearest
//! entry of a fixed codebook of `2^bits` values that is optimal (Lloyd-Max) for the
//! distribution a coordinate of a random unit vector has. The vector is stored as its length
//! and the packed codes. No calibration data is needed.
//!
//! [`Codebook`] is the codebook, [`Rotation`] the random map, [`pack`](pack::pack) the bit
//! packing, and [`Quantizer`] and [`QuantMatrix`] put them together: a matrix is quantized in
//! groups along its rows, and [`QuantMatrix::matvec`] multiplies by a vector without making
//! the weights full size again. This crate is a reference: plain loops, no intrinsics, no
//! connection to the engine yet (`docs/midman-quant.md`).

pub mod baseline;
pub mod checkpoint;
pub mod codebook;
pub mod pack;
pub mod quantize;
pub mod rotation;

pub use checkpoint::{roundtrip, standard_grid, Method, Policy, Report, TensorReport};
pub use codebook::Codebook;
pub use quantize::{Config, QuantMatrix, Quantizer};
pub use rotation::Rotation;
