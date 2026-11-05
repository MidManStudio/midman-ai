// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "fastexp.rs"
// ============================================================================
//! A vectorized `exp` and the row operations built on it, for the fast-math mode.
//!
//! Compiled only with the `avx` feature on x86_64, and used only when the program asked for
//! fast math (`kernels::set_fast_math`) and the CPU has AVX2 and FMA. The library's `expf`
//! computes one number at a time and was about a seventh of the instructions of a training
//! step (the softmax of attention and the cross-entropy over the vocabulary); this one does
//! eight at a time.
//!
//! The method is the usual one: write `x = n ln 2 + r` with `|r| <= ln 2 / 2` (the product
//! `n ln 2` taken in two parts so `r` loses no bits), approximate `e^r` with a degree-6
//! polynomial, and multiply by `2^n`, which is built directly in the exponent bits. The
//! results are not the bits of the library's `expf` (they are within about 2 units in the last
//! place of the true value, tested against `f64`), and they flush to zero a little before
//! `expf` reaches the subnormals. They are exactly the bits of [`exp_scalar`], which performs
//! the same operations on one number, so a result never depends on where in a row it was
//! computed, and a row is the same bits on every thread count and every run.

use core::arch::x86_64::{
    __m256, _mm256_add_epi32, _mm256_add_ps, _mm256_castsi256_ps, _mm256_cvtps_epi32,
    _mm256_div_ps, _mm256_floor_ps, _mm256_fmadd_ps, _mm256_fnmadd_ps, _mm256_loadu_ps,
    _mm256_max_ps, _mm256_min_ps, _mm256_mul_ps, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_slli_epi32, _mm256_storeu_ps, _mm256_sub_ps,
};

/// Lanes in a vector.
const LANES: usize = 8;

/// Arguments above this are clamped: `e^88.376...` is just below `f32::MAX`.
const HI: f32 = 88.376_26;
/// Arguments below this are clamped: the result is then about `2^-127`.
const LO: f32 = -88.376_26;
const LOG2E: f32 = std::f32::consts::LOG2_E;
/// `ln 2` in two parts: a short one whose product with `n` is exact, and the rest.
const LN2_HI: f32 = 0.693_359_4;
const LN2_LO: f32 = -2.121_944_4e-4;
/// The polynomial for `e^r - 1 - r` over `r^2`, highest degree first.
const P: [f32; 6] =
    [1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5];

/// True when this CPU has what the vector code needs: AVX2 and FMA.
pub(crate) fn available() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

/// `e^x` for one number, by exactly the operations of the vector code (the same order, the
/// same fused multiply-adds), so lane `i` of a vector result is `exp_scalar` of lane `i` of
/// the input. A NaN stays a NaN. Arguments are clamped to `[-88.376, 88.376]` first.
pub(crate) fn exp_scalar(x: f32) -> f32 {
    // The comparisons are written the way `min` and `max` of x86 work, so a NaN passes through.
    let x = if HI < x { HI } else { x };
    let x = if LO > x { LO } else { x };
    let fx = x.mul_add(LOG2E, 0.5).floor();
    let x = (-fx).mul_add(LN2_HI, x);
    let x = (-fx).mul_add(LN2_LO, x);
    let z = x * x;
    let mut y = P[0];
    for &p in &P[1..] {
        y = y.mul_add(x, p);
    }
    let y = y.mul_add(z, x) + 1.0;
    // `fx` is a whole number from -128 to 128, so this is exact.
    let n = fx as i32;
    y * f32::from_bits(((n + 127) as u32) << 23)
}

/// `e^x` for eight numbers.
///
/// # Safety
///
/// AVX2 and FMA must be available.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn exp8(x: __m256) -> __m256 {
    let x = _mm256_min_ps(_mm256_set1_ps(HI), x);
    let x = _mm256_max_ps(_mm256_set1_ps(LO), x);
    let fx = _mm256_floor_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(LOG2E), _mm256_set1_ps(0.5)));
    let x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(LN2_HI), x);
    let x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(LN2_LO), x);
    let z = _mm256_mul_ps(x, x);
    let mut y = _mm256_set1_ps(P[0]);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[1]));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[2]));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[3]));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[4]));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(P[5]));
    let y = _mm256_add_ps(_mm256_fmadd_ps(y, z, x), _mm256_set1_ps(1.0));
    let n = _mm256_add_epi32(_mm256_cvtps_epi32(fx), _mm256_set1_epi32(127));
    _mm256_mul_ps(y, _mm256_castsi256_ps(_mm256_slli_epi32::<23>(n)))
}

/// The sum of the eight lanes, in a fixed order: `((0+1)+(2+3)) + ((4+5)+(6+7))`.
///
/// # Safety
///
/// AVX must be available.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn sum8(v: __m256) -> f32 {
    let mut lanes = [0.0f32; LANES];
    _mm256_storeu_ps(lanes.as_mut_ptr(), v);
    ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
}

/// `dst[i] = exp(row[i] - max)` and the sum of the `dst`, which is added up in this order: eight
/// partial sums, lane `l` taking elements `l`, `l + 8`, `l + 16`, ..., then the eight added as
/// in [`sum8`], then the elements after the last whole vector added one by one. The order is
/// part of the definition, so the sum is the same bits everywhere.
///
/// # Panics
///
/// Panics if `row` and `dst` differ in length, or the CPU lacks AVX2 or FMA.
pub(crate) fn exp_sum_into(row: &[f32], max: f32, dst: &mut [f32]) -> f32 {
    assert_eq!(row.len(), dst.len(), "exp_sum_into: slices of different lengths");
    assert!(available(), "exp_sum_into: the CPU has no AVX2 and FMA");
    // SAFETY: AVX2 and FMA were just checked, and `row` and `dst` have the same length, so
    // every load and store of eight floats at a multiple of 8 below `len - len % 8` is inside
    // both slices.
    unsafe { exp_sum_impl::<true>(row, max, dst.as_mut_ptr()) }
}

/// [`exp_sum_into`] without storing the exponentials.
///
/// # Panics
///
/// Panics if the CPU lacks AVX2 or FMA.
pub(crate) fn exp_sum(row: &[f32], max: f32) -> f32 {
    assert!(available(), "exp_sum: the CPU has no AVX2 and FMA");
    // SAFETY: AVX2 and FMA were just checked; nothing is stored.
    unsafe { exp_sum_impl::<false>(row, max, std::ptr::null_mut()) }
}

/// # Safety
///
/// AVX2 and FMA must be available. With `STORE`, `dst` must point to `row.len()` writable floats.
#[target_feature(enable = "avx2,fma")]
unsafe fn exp_sum_impl<const STORE: bool>(row: &[f32], max: f32, dst: *mut f32) -> f32 {
    let max_v = _mm256_set1_ps(max);
    let mut acc = _mm256_setzero_ps();
    let whole = row.len() - row.len() % LANES;
    let mut i = 0;
    while i < whole {
        let e = exp8(_mm256_sub_ps(_mm256_loadu_ps(row.as_ptr().add(i)), max_v));
        if STORE {
            _mm256_storeu_ps(dst.add(i), e);
        }
        acc = _mm256_add_ps(acc, e);
        i += LANES;
    }
    let mut sum = sum8(acc);
    for (k, &v) in row[whole..].iter().enumerate() {
        let e = exp_scalar(v - max);
        if STORE {
            *dst.add(whole + k) = e;
        }
        sum += e;
    }
    sum
}

/// `row[i] = row[i] / sum * scale`, each element as a division and then a multiplication,
/// which is what the scalar code does.
///
/// # Panics
///
/// Panics if the CPU lacks AVX2 or FMA.
pub(crate) fn div_mul(row: &mut [f32], sum: f32, scale: f32) {
    assert!(available(), "div_mul: the CPU has no AVX2 and FMA");
    // SAFETY: AVX2 and FMA were just checked.
    unsafe { div_mul_impl(row, sum, scale) }
}

/// # Safety
///
/// AVX2 and FMA must be available.
#[target_feature(enable = "avx2,fma")]
unsafe fn div_mul_impl(row: &mut [f32], sum: f32, scale: f32) {
    let (sum_v, scale_v) = (_mm256_set1_ps(sum), _mm256_set1_ps(scale));
    let whole = row.len() - row.len() % LANES;
    let mut i = 0;
    while i < whole {
        let e = _mm256_loadu_ps(row.as_ptr().add(i));
        _mm256_storeu_ps(row.as_mut_ptr().add(i), _mm256_mul_ps(_mm256_div_ps(e, sum_v), scale_v));
        i += LANES;
    }
    for v in &mut row[whole..] {
        *v = *v / sum * scale;
    }
}

/// The scalar definition of [`exp_sum_into`], for tests: the same operations on one number
/// at a time.
#[cfg(test)]
pub(crate) fn exp_sum_into_reference(row: &[f32], max: f32, dst: &mut [f32]) -> f32 {
    let mut lanes = [0.0f32; LANES];
    let whole = row.len() - row.len() % LANES;
    for (i, (&v, d)) in row.iter().zip(dst.iter_mut()).enumerate() {
        let e = exp_scalar(v - max);
        *d = e;
        if i < whole {
            lanes[i % LANES] += e;
        }
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for &e in &dst[whole..] {
        sum += e;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn skip() -> bool {
        let skip = !available();
        if skip {
            eprintln!("this CPU has no AVX2 and FMA: skipping");
        }
        skip
    }

    /// `exp8` on an array, for comparing with `exp_scalar`.
    fn exp_array(xs: [f32; 8]) -> [f32; 8] {
        let mut out = [0.0f32; 8];
        // SAFETY: only called after `skip()` found AVX2 and FMA; the pointers are to arrays of 8.
        unsafe {
            _mm256_storeu_ps(out.as_mut_ptr(), exp8(_mm256_loadu_ps(xs.as_ptr())));
        }
        out
    }

    fn relative_error(x: f32) -> f64 {
        let exact = f64::from(x).exp();
        ((f64::from(exp_scalar(x)) - exact) / exact).abs()
    }

    #[test]
    fn exp_of_zero_is_exactly_one() {
        assert_eq!(exp_scalar(0.0), 1.0);
        assert_eq!(exp_scalar(-0.0), 1.0);
    }

    #[test]
    fn the_scalar_exp_is_within_three_parts_in_ten_million_of_the_true_value() {
        let mut worst = (0.0f64, 0.0f32);
        let mut check = |x: f32| {
            let e = relative_error(x);
            if e > worst.0 {
                worst = (e, x);
            }
        };
        // A fine grid over what a softmax meets, a wider one over what exp can take, and the
        // neighborhood of zero.
        for i in 0..200_000 {
            check(-87.0 + 87.0 * i as f32 / 200_000.0);
        }
        for i in 0..100_000 {
            check(-87.3 + 108.0 * i as f32 / 100_000.0);
        }
        for k in 1..60 {
            let tiny = 2.0f32.powi(-k);
            check(tiny);
            check(-tiny);
        }
        assert!(worst.0 < 3e-7, "relative error {} at {}", worst.0, worst.1);
    }

    #[test]
    fn exp_of_a_non_positive_number_never_exceeds_one_and_never_falls_as_x_rises() {
        let mut previous = 0.0f32;
        for i in 0..400_000 {
            let x = -20.0 + 20.0 * i as f32 / 400_000.0;
            let e = exp_scalar(x);
            assert!(e <= 1.0, "exp({x}) = {e}");
            assert!(e >= previous * (1.0 - 2.5e-7), "exp({x}) = {e} fell from {previous}");
            previous = e;
        }
    }

    #[test]
    fn arguments_out_of_range_are_clamped_and_nan_stays_nan() {
        let top = exp_scalar(HI);
        assert!(top.is_finite() && top > 1e38, "{top}");
        assert_eq!(exp_scalar(1e30), top);
        assert_eq!(exp_scalar(f32::INFINITY), top);
        let bottom = exp_scalar(LO);
        assert!((0.0..1e-37).contains(&bottom), "{bottom}");
        assert_eq!(exp_scalar(-1e30), bottom);
        assert_eq!(exp_scalar(f32::NEG_INFINITY), bottom);
        assert!(exp_scalar(f32::NAN).is_nan());
        // Just inside the range the results keep falling toward zero.
        assert!(exp_scalar(-80.0) > exp_scalar(-85.0) && exp_scalar(-85.0) > bottom);
    }

    #[test]
    fn eight_lanes_are_the_scalar_function_bit_for_bit() {
        if skip() {
            return;
        }
        let mut rng = Rng::seed_from_u64(17);
        let specials = [
            0.0f32,
            -0.0,
            1e-30,
            -1e-30,
            0.5,
            -0.5,
            HI,
            LO,
            HI + 1.0,
            LO - 1.0,
            1e30,
            -1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -87.0,
            -88.0,
            88.0,
            std::f32::consts::LN_2,
            -std::f32::consts::LN_2,
            f32::NAN,
            -f32::NAN,
        ];
        for chunk in specials.chunks(8) {
            let mut xs = [0.0f32; 8];
            xs[..chunk.len()].copy_from_slice(chunk);
            let got = exp_array(xs);
            for (x, g) in xs.iter().zip(got) {
                let want = exp_scalar(*x);
                // A NaN in is a NaN out; its payload is not compared.
                assert!(
                    want.to_bits() == g.to_bits() || (want.is_nan() && g.is_nan()),
                    "x = {x}: {want} against {g}"
                );
            }
        }
        for _ in 0..20_000 {
            let mut xs = [0.0f32; 8];
            for x in &mut xs {
                *x = (rng.next_f64() as f32 - 0.5) * 220.0;
            }
            let got = exp_array(xs);
            for (x, g) in xs.iter().zip(got) {
                assert_eq!(exp_scalar(*x).to_bits(), g.to_bits(), "x = {x}");
            }
        }
    }

    fn row(n: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::seed_from_u64(seed);
        (0..n).map(|_| (rng.next_f64() as f32 - 0.5) * 30.0).collect()
    }

    #[test]
    fn the_row_sum_is_the_documented_order_of_the_scalar_values() {
        if skip() {
            return;
        }
        for n in (0..=40).chain([63, 64, 65, 255, 1000, 4096, 4099]) {
            let x = row(n, n as u64 + 1);
            let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let (mut want, mut got) = (vec![0.0f32; n], vec![0.0f32; n]);
            let want_sum = exp_sum_into_reference(&x, max, &mut want);
            let got_sum = exp_sum_into(&x, max, &mut got);
            assert_eq!(want_sum.to_bits(), got_sum.to_bits(), "sum, n = {n}");
            assert_eq!(
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "values, n = {n}"
            );
            assert_eq!(exp_sum(&x, max).to_bits(), got_sum.to_bits(), "exp_sum, n = {n}");
        }
    }

    #[test]
    fn the_row_sum_is_the_sum_of_the_stored_values_to_rounding() {
        if skip() {
            return;
        }
        let x = row(1000, 5);
        let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut dst = vec![0.0f32; 1000];
        let sum = exp_sum_into(&x, max, &mut dst);
        let exact: f64 = dst.iter().map(|&v| f64::from(v)).sum();
        assert!(((f64::from(sum) - exact) / exact).abs() < 1e-5, "{sum} against {exact}");
        // A softmax built from it sums to 1.
        let inv = 1.0 / sum;
        let total: f64 = dst.iter().map(|&v| f64::from(v * inv)).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
    }

    #[test]
    fn div_mul_is_a_division_then_a_multiplication_on_every_element() {
        if skip() {
            return;
        }
        for n in (0..=40).chain([1000, 4099]) {
            let x = row(n, n as u64 + 9);
            let (sum, scale) = (3.7f32, 0.000_488_281_25f32 * 3.0);
            let mut got = x.clone();
            div_mul(&mut got, sum, scale);
            for (g, v) in got.iter().zip(&x) {
                assert_eq!(g.to_bits(), (v / sum * scale).to_bits(), "n = {n}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "different lengths")]
    fn slices_of_different_lengths_are_refused() {
        if !available() {
            panic!("different lengths (skipped: no AVX2 and FMA)");
        }
        let mut dst = vec![0.0f32; 3];
        exp_sum_into(&[1.0, 2.0], 0.0, &mut dst);
    }
}
