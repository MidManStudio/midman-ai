// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "kernels.rs"
// ============================================================================
//! The matrix-product kernels and the choice between their implementations.
//!
//! The `scalar` module holds the plain loops over row-major slices. They are the reference
//! implementation every other backend must match bit for bit, and they are always
//! compiled and always tested. With the `avx` feature on x86_64, the dispatching
//! functions in this module try the AVX kernels first and fall back to the scalar
//! ones when the CPU lacks AVX, so one binary runs everywhere. A program can also ask for the
//! fused multiply-add flavor of the AVX kernels ([`set_fast_math`]): faster where the CPU has
//! FMA, with results that are not the scalar kernel's but are as repeatable.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::parallel::{par_rows_with, threads, MIN_PARALLEL_WORK};

/// When set, the dispatching kernels use the scalar implementation even where AVX
/// is available. It exists so a benchmark can time both in one process.
static FORCE_SCALAR: AtomicBool = AtomicBool::new(false);

/// When set, the dispatching kernels use the fused multiply-add kernels where the CPU has them.
static FAST_MATH: AtomicBool = AtomicBool::new(false);

/// The implementation the dispatching kernels use right now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    /// Plain loops over slices, written so the compiler can vectorize them.
    Scalar,
    /// 256-bit AVX kernels, with the same results bit for bit.
    Avx,
}

/// Returns the backend that matrix products use at this moment.
///
/// It is [`Backend::Avx`] only when the crate was built with the `avx` feature for
/// x86_64, the CPU supports AVX, and [`set_force_scalar`] has not switched it off.
pub fn backend() -> Backend {
    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    if !FORCE_SCALAR.load(Ordering::Relaxed) && crate::kernels_avx::available() {
        return Backend::Avx;
    }
    Backend::Scalar
}

/// Forces the scalar kernels (`true`) or restores the automatic choice (`false`).
///
/// The switch is process-wide. Results are bit-identical either way, so flipping it
/// while other threads multiply matrices changes how fast they run and nothing else.
pub fn set_force_scalar(force: bool) {
    FORCE_SCALAR.store(force, Ordering::Relaxed);
}

/// Asks for (`true`) or stops asking for (`false`) the fused multiply-add kernels.
///
/// With it on, matrix products use the AVX kernels with a fused multiply-add where the CPU has
/// AVX and FMA (see [`fast_math_active`]), the softmax and the cross-entropy use a vectorized
/// exponential where the CPU has AVX2 and FMA (see [`fast_exp_active`]), and everything else
/// is computed as before. Each product
/// step is then rounded once instead of twice, so the results differ in the last bits from the
/// scalar kernels' and from a run with it off; they are the same for every number of threads,
/// every run and every machine that has FMA. The default is off, and the setting is
/// process-wide.
pub fn set_fast_math(on: bool) {
    FAST_MATH.store(on, Ordering::Relaxed);
}

/// Whether [`set_fast_math`] has been asked for (not whether this CPU can do it).
pub fn fast_math() -> bool {
    FAST_MATH.load(Ordering::Relaxed)
}

/// Whether matrix products are using the fused kernels right now: they were asked for, the
/// crate has the `avx` feature on x86_64, the CPU has AVX and FMA, and the scalar kernels
/// have not been forced.
pub fn fast_math_active() -> bool {
    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    {
        FAST_MATH.load(Ordering::Relaxed)
            && !FORCE_SCALAR.load(Ordering::Relaxed)
            && crate::kernels_avx::fused::available()
    }
    #[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
    {
        false
    }
}

/// Whether the vectorized exponential is in use right now: fast math was asked for, the crate
/// has the `avx` feature on x86_64, the CPU has AVX2 and FMA, and the scalar kernels have not
/// been forced. It takes the place of the library's `expf` in the softmax and the
/// cross-entropy, with results within about 2 units in the last place of the true value,
/// that are the same bits for every number of threads and every run.
pub fn fast_exp_active() -> bool {
    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    {
        FAST_MATH.load(Ordering::Relaxed)
            && !FORCE_SCALAR.load(Ordering::Relaxed)
            && crate::fastexp::available()
    }
    #[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
    {
        false
    }
}

/// `C[m,n] += A[m,k] * B[k,n]`, with `m` implied by the slice lengths. Uses the number of
/// threads [`crate::threads`] says; see [`gemm_nn_with`].
pub(crate) fn gemm_nn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    gemm_nn_with(threads(), a, b, c, k, n);
}

/// [`gemm_nn`] on up to `threads` threads. The rows of `C` are shared out in runs and each
/// row is computed by the same kernel, in the same order, as on one thread, so the result is
/// the same bits for every thread count.
pub(crate) fn gemm_nn_with(
    threads: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    k: usize,
    n: usize,
) {
    if k == 0 || n == 0 {
        return gemm_nn_serial(a, b, c, k, n);
    }
    par_rows_with(threads, MIN_PARALLEL_WORK, c, n, k * n, |first, block| {
        let rows = block.len() / n;
        gemm_nn_serial(&a[first * k..(first + rows) * k], b, block, k, n);
    });
}

/// [`gemm_nn`] on the calling thread: AVX if available, else scalar.
pub(crate) fn gemm_nn_serial(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    if !FORCE_SCALAR.load(Ordering::Relaxed) {
        if FAST_MATH.load(Ordering::Relaxed) && crate::kernels_avx::fused::gemm_nn(a, b, c, k, n) {
            return;
        }
        if crate::kernels_avx::gemm_nn(a, b, c, k, n) {
            return;
        }
    }
    scalar::gemm_nn(a, b, c, k, n);
}

/// `C[m,n] += A[m,k] * B[n,k]^T`, with `m` implied by the slice lengths. `C` must
/// start at zero, as it does at every call site.
///
/// `B` is copied once into a `[k, n]` layout and the product is done by
/// [`gemm_nn`], whose inner loop runs along a row and vectorizes. The obvious form,
/// one dot product per element of `C`, is a strictly ordered float sum that the
/// compiler may not vectorize, and it ran at a quarter of the speed. Each `C[i][j]`
/// still adds `A[i][p] * B[j][p]` for `p` in ascending order, starting from zero, so
/// the result is bit-for-bit the dot-product form.
pub(crate) fn gemm_nt(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    gemm_nt_with(threads(), a, b, c, k, n);
}

/// [`gemm_nt`] on up to `threads` threads (the product is shared as in [`gemm_nn_with`]; the
/// copy of `B` is made once, on the calling thread).
pub(crate) fn gemm_nt_with(
    threads: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    k: usize,
    n: usize,
) {
    debug_assert!(c.iter().all(|&v| v == 0.0), "gemm_nt needs a zeroed C");
    let mut b_t = vec![0.0f32; k * n];
    for (j, b_row) in b.chunks_exact(k).enumerate() {
        for (p, &v) in b_row.iter().enumerate() {
            b_t[p * n + j] = v;
        }
    }
    gemm_nn_with(threads, a, &b_t, c, k, n);
}

/// `C[m,n] += A[k,m]^T * B[k,n]`, with `k` implied by the slice lengths. Uses the number of
/// threads [`crate::threads`] says; see [`gemm_tn_with`].
pub(crate) fn gemm_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize) {
    gemm_tn_with(threads(), a, b, c, m, n);
}

/// [`gemm_tn`] on up to `threads` threads. The rows of `C` are shared out in runs; a run that
/// is not the whole of `C` first copies its columns of `A` into a small matrix of its own
/// (a fraction of the work of the product), and each element of `C` still adds
/// `A[p][i] * B[p][j]` for `p` in ascending order, so the bits do not depend on the count.
pub(crate) fn gemm_tn_with(
    threads: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
) {
    if m == 0 || n == 0 {
        return gemm_tn_serial(a, b, c, m, n);
    }
    let contraction = b.len() / n;
    par_rows_with(threads, MIN_PARALLEL_WORK, c, n, contraction * n, |first, block| {
        let rows = block.len() / n;
        if rows == m {
            return gemm_tn_serial(a, b, block, m, n);
        }
        let mut packed = Vec::with_capacity(contraction * rows);
        for p in 0..contraction {
            packed.extend_from_slice(&a[p * m + first..p * m + first + rows]);
        }
        gemm_tn_serial(&packed, b, block, rows, n);
    });
}

/// [`gemm_tn`] on the calling thread: AVX if available, else scalar.
pub(crate) fn gemm_tn_serial(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize) {
    #[cfg(all(feature = "avx", target_arch = "x86_64"))]
    if !FORCE_SCALAR.load(Ordering::Relaxed) {
        if FAST_MATH.load(Ordering::Relaxed) && crate::kernels_avx::fused::gemm_tn(a, b, c, m, n) {
            return;
        }
        if crate::kernels_avx::gemm_tn(a, b, c, m, n) {
            return;
        }
    }
    scalar::gemm_tn(a, b, c, m, n);
}

/// The reference kernels: plain loops, no intrinsics, on every target.
pub(crate) mod scalar {
    /// `C[m,n] += A[m,k] * B[k,n]`, with `m` implied by the slice lengths.
    pub(crate) fn gemm_nn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
        for (a_row, c_row) in a.chunks_exact(k).zip(c.chunks_exact_mut(n)) {
            for (&a_ip, b_row) in a_row.iter().zip(b.chunks_exact(n)) {
                for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                    *c_ij += a_ip * b_pj;
                }
            }
        }
    }

    /// `C[m,n] += A[k,m]^T * B[k,n]`, with `k` implied by the slice lengths.
    pub(crate) fn gemm_tn(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize) {
        for (a_row, b_row) in a.chunks_exact(m).zip(b.chunks_exact(n)) {
            for (&a_pi, c_row) in a_row.iter().zip(c.chunks_exact_mut(n)) {
                for (c_ij, &b_pj) in c_row.iter_mut().zip(b_row) {
                    *c_ij += a_pi * b_pj;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng::seed_from_u64(seed);
        (0..len)
            .map(|_| {
                let scale = [1e-3f32, 1.0, 1e3][rng.below(3)];
                rng.normal() * scale
            })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn the_dispatching_kernels_give_the_scalar_answer_bit_for_bit() {
        // Whichever backend is active, the result must be the scalar one.
        for (m, k, n) in [(1, 1, 1), (4, 16, 16), (5, 9, 13), (33, 17, 41)] {
            let a = noise(m * k, 31);
            let b = noise(k * n, 32);
            let (mut want, mut got) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
            scalar::gemm_nn(&a, &b, &mut want, k, n);
            gemm_nn(&a, &b, &mut got, k, n);
            assert_eq!(bits(&want), bits(&got), "nn {m}x{k}x{n}");

            let at = noise(k * m, 33);
            let (mut want, mut got) = (vec![0.0f32; m * n], vec![0.0f32; m * n]);
            scalar::gemm_tn(&at, &b, &mut want, m, n);
            gemm_tn(&at, &b, &mut got, m, n);
            assert_eq!(bits(&want), bits(&got), "tn {m}x{k}x{n}");
        }
    }

    #[test]
    fn every_thread_count_gives_the_scalar_answer_bit_for_bit() {
        // Shapes big enough to be shared (at least 2^18 multiply-adds), with a number of rows
        // that is not a multiple of the thread count, fewer rows than threads, and one row.
        for (m, k, n) in [(130, 70, 40), (97, 33, 129), (2, 600, 600), (1, 700, 400), (257, 16, 65)]
        {
            assert!(m * k * n >= MIN_PARALLEL_WORK, "{m}x{k}x{n} is too small to be shared");
            let a = noise(m * k, 41);
            let b = noise(k * n, 42);
            let bt = noise(n * k, 43);
            let at = noise(k * m, 44);
            let mut want_nn = vec![0.0f32; m * n];
            scalar::gemm_nn(&a, &b, &mut want_nn, k, n);
            let mut want_tn = vec![0.0f32; m * n];
            scalar::gemm_tn(&at, &b, &mut want_tn, m, n);
            let mut b_t = vec![0.0f32; k * n];
            for (j, row) in bt.chunks_exact(k).enumerate() {
                for (p, &v) in row.iter().enumerate() {
                    b_t[p * n + j] = v;
                }
            }
            let mut want_nt = vec![0.0f32; m * n];
            scalar::gemm_nn(&a, &b_t, &mut want_nt, k, n);
            for threads in [1, 2, 3, 4, 7, 16] {
                let mut got = vec![0.0f32; m * n];
                gemm_nn_with(threads, &a, &b, &mut got, k, n);
                assert_eq!(bits(&want_nn), bits(&got), "nn {m}x{k}x{n} on {threads}");
                let mut got = vec![0.0f32; m * n];
                gemm_tn_with(threads, &at, &b, &mut got, m, n);
                assert_eq!(bits(&want_tn), bits(&got), "tn {m}x{k}x{n} on {threads}");
                let mut got = vec![0.0f32; m * n];
                gemm_nt_with(threads, &a, &bt, &mut got, k, n);
                assert_eq!(bits(&want_nt), bits(&got), "nt {m}x{k}x{n} on {threads}");
            }
        }
    }

    #[test]
    fn products_add_to_what_c_already_holds_on_every_thread_count() {
        let (m, k, n) = (90, 70, 50);
        let (a, b, at) = (noise(m * k, 51), noise(k * n, 52), noise(k * m, 53));
        let start = noise(m * n, 54);
        let (mut want_nn, mut want_tn) = (start.clone(), start.clone());
        scalar::gemm_nn(&a, &b, &mut want_nn, k, n);
        scalar::gemm_tn(&at, &b, &mut want_tn, m, n);
        for threads in [2, 5] {
            let mut got = start.clone();
            gemm_nn_with(threads, &a, &b, &mut got, k, n);
            assert_eq!(bits(&want_nn), bits(&got), "nn on {threads}");
            let mut got = start.clone();
            gemm_tn_with(threads, &at, &b, &mut got, m, n);
            assert_eq!(bits(&want_tn), bits(&got), "tn on {threads}");
        }
    }

    #[test]
    fn the_force_scalar_switch_selects_the_scalar_backend() {
        // This is the only test that flips the switch, so it cannot race another
        // assertion about the backend.
        let automatic = backend();
        set_force_scalar(true);
        assert_eq!(backend(), Backend::Scalar);
        set_force_scalar(false);
        assert_eq!(backend(), automatic);
        #[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
        assert_eq!(automatic, Backend::Scalar);
    }
}
