// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "baseline.rs"
// ============================================================================
//! The plain baseline: symmetric uniform quantization with one scale for a group.

use midman_foundation::{Error, Result};

/// Rounds the weights of one group to a symmetric uniform grid of `2^bits - 1` levels whose
/// largest magnitude is the group's absolute maximum, and writes the rounded values to `out`.
/// A group of zeros stays zeros.
///
/// This is the usual baseline for quantization of weights with one scale (an f32) for each
/// group; the quantizer of this crate is measured against it.
///
/// # Errors
///
/// Returns an error if `bits` is not from 2 to 8.
///
/// # Panics
///
/// Panics if `x` and `out` are not the same length.
pub fn absmax_group(x: &[f32], bits: u32, out: &mut [f32]) -> Result<()> {
    if !(2..=8).contains(&bits) {
        return Err(Error::invalid(format!("absmax needs 2 to 8 bits, not {bits}")));
    }
    assert_eq!(x.len(), out.len(), "a group and its output are the same length");
    let top = ((1u32 << (bits - 1)) - 1) as f32;
    let max = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if max == 0.0 {
        out.fill(0.0);
        return Ok(());
    }
    let scale = max / top;
    for (o, &v) in out.iter_mut().zip(x) {
        *o = (v / scale).round().clamp(-top, top) * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_rounded_to_the_grid_whose_top_is_the_largest_magnitude() {
        // 3 bits: levels -3 to 3 times scale = max / 3.
        let x = [3.0f32, -3.0, 1.1, -0.4, 0.0, 2.6];
        let mut out = [0.0f32; 6];
        absmax_group(&x, 3, &mut out).unwrap();
        assert_eq!(out, [3.0, -3.0, 1.0, 0.0, 0.0, 3.0]);
        // The extremes are exact: the largest magnitude is on the grid.
        let y = [0.5f32, -2.0, 1.0];
        absmax_group(&y, 8, &mut out[..3]).unwrap();
        assert!((out[1] + 2.0).abs() < 1e-6 && (out[0] - 0.5).abs() < 0.01);
    }

    #[test]
    fn a_group_of_zeros_stays_zeros_and_the_bits_are_checked() {
        let mut out = [9.0f32; 4];
        absmax_group(&[0.0; 4], 4, &mut out).unwrap();
        assert_eq!(out, [0.0; 4]);
        for bits in [0, 1, 9] {
            assert!(absmax_group(&[1.0], bits, &mut [0.0]).is_err(), "{bits}");
        }
        assert!(std::panic::catch_unwind(|| absmax_group(&[1.0, 2.0], 4, &mut [0.0])).is_err());
    }

    #[test]
    fn more_bits_means_less_error() {
        let mut rng = midman_foundation::Rng::seed_from_u64(5);
        let x: Vec<f32> = (0..64).map(|_| rng.normal()).collect();
        let mut previous = f64::INFINITY;
        for bits in 2..=8 {
            let mut out = vec![0.0f32; 64];
            absmax_group(&x, bits, &mut out).unwrap();
            let e: f64 = x.iter().zip(&out).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            assert!(e < previous, "{bits} bits: {e} against {previous}");
            previous = e;
        }
    }
}
