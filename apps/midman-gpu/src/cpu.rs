// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "cpu.rs"
// ============================================================================
//! The CPU side: a reference to check the GPU's answers against, and a timing of the CPU
//! kernel the GPU is compared with.

use midman_foundation::Rng;
use midman_tensor::Tensor;
use std::time::Instant;

/// `m x k` numbers from -1 to 1, the same for the same seed.
pub fn random_matrix(seed: u64, rows: usize, cols: usize) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..rows * cols).map(|_| rng.uniform(-1.0, 1.0)).collect()
}

/// The rows `rows` of `a x b`, worked out in `f64`: `a` is `m x k`, `b` is `k x n`; the result
/// holds those rows one after another, `n` numbers each.
pub fn rows_ref(a: &[f32], b: &[f32], k: usize, n: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * n);
    for &r in rows {
        for col in 0..n {
            let mut sum = 0.0f64;
            for i in 0..k {
                sum += f64::from(a[r * k + i]) * f64::from(b[i * n + col]);
            }
            out.push(sum as f32);
        }
    }
    out
}

/// The columns of a `rows x cols` matrix stored by rows, one after another: its transpose.
pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols).flat_map(|c| (0..rows).map(move |r| x[r * cols + c])).collect()
}

/// The whole product, worked out in `f64`.
pub fn matmul_ref(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let rows: Vec<usize> = (0..m).collect();
    rows_ref(a, b, k, n, &rows)
}

/// Which rows of a big product are checked: the first, the last, and two in between.
pub fn sample_rows(m: usize) -> Vec<usize> {
    let mut rows = vec![0, m / 3, 2 * m / 3, m.saturating_sub(1)];
    rows.dedup();
    rows
}

/// The largest difference between two lists, each divided by one plus the size of the wanted
/// number, so that it is a relative error for large numbers and an absolute one for small.
pub fn max_rel_err(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "the lists are not the same length");
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs() / (1.0 + f64::from(*w).abs()))
        .fold(0.0, f64::max)
}

/// The seconds one product of `m x k` by `k x n` takes with `midman-tensor`, the best of
/// `repeats` runs (the CPU kernel the project trains with, on one thread).
///
/// # Errors
///
/// The tensor library's message when the shapes are refused.
pub fn time_tensor_matmul(m: usize, k: usize, n: usize, repeats: usize) -> Result<f64, String> {
    let a = Tensor::from_vec(random_matrix(1, m, k), &[m, k]).map_err(|e| e.to_string())?;
    let b = Tensor::from_vec(random_matrix(2, k, n), &[k, n]).map_err(|e| e.to_string())?;
    let mut best = f64::INFINITY;
    for _ in 0..repeats.max(1) {
        let start = Instant::now();
        let c = a.matmul(&b).map_err(|e| e.to_string())?;
        let seconds = start.elapsed().as_secs_f64();
        // Keep the product alive until the clock has stopped.
        std::hint::black_box(&c);
        best = best.min(seconds);
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_product_is_worked_out_by_hand() {
        // [1 2 3; 4 5 6] x [7 8; 9 10; 11 12]
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        assert_eq!(matmul_ref(&a, &b, 2, 3, 2), [58.0, 64.0, 139.0, 154.0]);
        assert_eq!(rows_ref(&a, &b, 3, 2, &[1]), [139.0, 154.0]);
        assert_eq!(rows_ref(&a, &b, 3, 2, &[1, 0]), [139.0, 154.0, 58.0, 64.0]);
    }

    #[test]
    fn the_transpose_reads_a_matrix_by_columns() {
        assert_eq!(
            transpose(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 3),
            [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
        );
    }

    #[test]
    fn random_matrices_repeat_for_a_seed_and_stay_in_range() {
        let (x, y, z) = (random_matrix(1, 4, 5), random_matrix(1, 4, 5), random_matrix(2, 4, 5));
        assert_eq!(x, y);
        assert_ne!(x, z);
        assert_eq!(x.len(), 20);
        assert!(x.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert!(x.iter().any(|&v| v < 0.0) && x.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn sampled_rows_are_spread_and_never_outside() {
        assert_eq!(sample_rows(2048), [0, 682, 1365, 2047]);
        assert_eq!(sample_rows(1), [0]);
        assert_eq!(sample_rows(2), [0, 1]);
        assert!(sample_rows(7).iter().all(|&r| r < 7));
    }

    #[test]
    fn the_error_is_relative_for_large_numbers_and_absolute_for_small() {
        assert_eq!(max_rel_err(&[1.0, 2.0], &[1.0, 2.0]), 0.0);
        // 100 against 101 is an error of 1 over (1 + 101).
        assert!((max_rel_err(&[100.0], &[101.0]) - 1.0 / 102.0).abs() < 1e-12);
        // 0.5 against 0 is 0.5 over 1.
        assert!((max_rel_err(&[0.5], &[0.0]) - 0.5).abs() < 1e-12);
        // The worst of the pairs counts, in either direction.
        assert!((max_rel_err(&[0.0, 3.0], &[0.25, 3.0]) - 0.2).abs() < 1e-12);
        assert!((max_rel_err(&[0.25], &[0.0]) - 0.25).abs() < 1e-12);
    }

    #[test]
    #[should_panic(expected = "not the same length")]
    fn lists_of_different_lengths_are_refused() {
        let _ = max_rel_err(&[1.0], &[1.0, 2.0]);
    }

    #[test]
    fn the_tensor_library_times_a_product_and_refuses_nothing_here() {
        let seconds = time_tensor_matmul(16, 8, 4, 2).unwrap();
        assert!(seconds > 0.0 && seconds < 5.0);
    }
}
