// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "kernels.rs"
// ============================================================================
//! The numeric kernels of one forward step, on plain `f32` slices.

/// How many partial sums [`dot`] keeps. A fixed number, so the result is the same on every
/// machine and for every compiler that does not reorder float additions (Rust does not).
const LANES: usize = 8;

/// `out = x * w` for each of `rows` rows: `x` is `[rows, k]`, `w` is `[k, n]` (the layout
/// of every `Linear` weight) and `out` is `[rows, n]`.
///
/// Each row is computed on its own, adding `x[i] * w[i]` for `i` in order, so a row gives the
/// same bits whether it is computed alone or with others. That is what makes a prompt fed in
/// one piece and the same prompt fed token by token agree exactly.
pub(crate) fn matmul(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize, out: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * k);
    debug_assert_eq!(w.len(), k * n);
    debug_assert_eq!(out.len(), rows * n);
    for (x_row, out_row) in x.chunks_exact(k).zip(out.chunks_exact_mut(n)) {
        out_row.fill(0.0);
        for (&a, w_row) in x_row.iter().zip(w.chunks_exact(n)) {
            for (o, &weight) in out_row.iter_mut().zip(w_row) {
                *o += a * weight;
            }
        }
    }
}

/// The dot product of two equal-length slices, with [`LANES`] partial sums added in a fixed
/// order, then the tail.
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let width = LANES;
    let mut lanes = [0.0f32; LANES];
    let mut a_chunks = a.chunks_exact(width);
    let mut b_chunks = b.chunks_exact(width);
    for (ca, cb) in a_chunks.by_ref().zip(b_chunks.by_ref()) {
        for (lane, (&x, &y)) in lanes.iter_mut().zip(ca.iter().zip(cb)) {
            *lane += x * y;
        }
    }
    let mut sum = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
        + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
    for (&x, &y) in a_chunks.remainder().iter().zip(b_chunks.remainder()) {
        sum += x * y;
    }
    sum
}

/// RMSNorm of every row of `x` (rows of `d` values): `x * (mean(x^2) + eps)^(-1/2) * weight`.
pub(crate) fn rms_norm(x: &[f32], d: usize, weight: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(weight.len(), d);
    debug_assert_eq!(x.len(), out.len());
    for (x_row, out_row) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean_square = x_row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for ((o, &v), &w) in out_row.iter_mut().zip(x_row).zip(weight) {
            *o = v * scale * w;
        }
    }
}

/// `x * sigmoid(x)`.
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Turns scores into probabilities in place. The largest score is subtracted first, so large
/// scores cannot overflow. `scores` must not be empty.
pub(crate) fn softmax(scores: &mut [f32]) {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for s in scores.iter_mut() {
        *s = (*s - max).exp();
        sum += *s;
    }
    for s in scores.iter_mut() {
        *s /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn random(len: usize, rng: &mut Rng) -> Vec<f32> {
        (0..len).map(|_| rng.uniform(-1.0, 1.0)).collect()
    }

    #[test]
    fn matmul_adds_in_order_and_each_row_stands_alone() {
        let mut rng = Rng::seed_from_u64(3);
        let (rows, k, n) = (3, 7, 5);
        let x = random(rows * k, &mut rng);
        let w = random(k * n, &mut rng);
        let mut out = vec![0.0; rows * n];
        matmul(&x, rows, k, &w, n, &mut out);
        for r in 0..rows {
            for j in 0..n {
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += x[r * k + i] * w[i * n + j];
                }
                assert_eq!(out[r * n + j].to_bits(), acc.to_bits(), "row {r} column {j}");
            }
            // The same row on its own gives the same bits.
            let mut alone = vec![0.0; n];
            matmul(&x[r * k..(r + 1) * k], 1, k, &w, n, &mut alone);
            assert_eq!(alone, out[r * n..(r + 1) * n]);
        }
    }

    #[test]
    fn matmul_overwrites_what_was_in_the_output() {
        let mut out = vec![99.0; 2];
        matmul(&[1.0, 2.0], 1, 2, &[1.0, 0.0, 0.0, 1.0], 2, &mut out);
        assert_eq!(out, vec![1.0, 2.0]);
    }

    #[test]
    fn dot_matches_a_wide_sum_for_every_length_around_the_lanes() {
        let mut rng = Rng::seed_from_u64(4);
        for len in 0..=40 {
            let a = random(len, &mut rng);
            let b = random(len, &mut rng);
            let wide: f64 = a.iter().zip(&b).map(|(&x, &y)| f64::from(x) * f64::from(y)).sum();
            let got = f64::from(dot(&a, &b));
            assert!((got - wide).abs() < 1e-5, "length {len}: {got} against {wide}");
        }
    }

    #[test]
    fn dot_uses_the_tail_and_the_lanes() {
        // 9 ones: eight in the lanes and one in the tail.
        let ones = vec![1.0f32; 9];
        assert_eq!(dot(&ones, &ones), 9.0);
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn rms_norm_of_a_known_row() {
        // [3, 4]: mean square 12.5, so the scale is 1 / sqrt(12.5 + eps).
        let mut out = [0.0; 2];
        rms_norm(&[3.0, 4.0], 2, &[1.0, 2.0], 0.0, &mut out);
        let scale = 1.0 / 12.5f32.sqrt();
        assert!((out[0] - 3.0 * scale).abs() < 1e-6);
        assert!((out[1] - 8.0 * scale).abs() < 1e-6);
    }

    #[test]
    fn rms_norm_handles_each_row_and_uses_eps() {
        let mut out = [0.0; 4];
        rms_norm(&[0.0, 0.0, 2.0, 2.0], 2, &[1.0, 1.0], 1e-5, &mut out);
        assert_eq!(&out[..2], &[0.0, 0.0]); // a zero row stays zero and is finite
        assert!((out[2] - 1.0).abs() < 1e-4 && (out[3] - 1.0).abs() < 1e-4);
        let mut with_big_eps = [0.0; 2];
        rms_norm(&[2.0, 2.0], 2, &[1.0, 1.0], 4.0, &mut with_big_eps);
        // mean square 4 + eps 4 = 8: the scale is 1 / sqrt(8), not 1 / 2.
        assert!((with_big_eps[0] - 2.0 / 8.0f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn silu_of_known_values() {
        assert_eq!(silu(0.0), 0.0);
        // 2 * sigmoid(2) = 1.7615942, which sigmoid(2) alone (0.8808) is not.
        assert!((silu(2.0) - 1.761_594_2).abs() < 1e-6);
        assert!((silu(-2.0) + 0.238_405_84).abs() < 1e-6);
    }

    #[test]
    fn softmax_gives_a_distribution_and_survives_huge_scores() {
        let mut p = [1.0, 2.0, 3.0];
        softmax(&mut p);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[0] < p[1] && p[1] < p[2]);
        let mut big = [1000.0, 1000.0];
        softmax(&mut big);
        assert_eq!(big, [0.5, 0.5]);
        let mut one = [-5.0];
        softmax(&mut one);
        assert_eq!(one, [1.0]);
    }
}
