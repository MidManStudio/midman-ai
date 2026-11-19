// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "tests/distortion.rs"
// ============================================================================
//! The quantizer against the numbers of the TurboQuant paper, against a plain absmax baseline,
//! and on vectors that are not Gaussian. The measured numbers are printed (`--nocapture`).

use midman_foundation::Rng;
use midman_quant::{Config, Quantizer};

/// The mean squared error of a unit vector for 1 to 4 bits, as the paper gives it (rounded),
/// and as the Gaussian Lloyd-Max quantizer has it, which the paper's numbers are the roundings
/// of.
const PAPER: [f64; 4] = [0.36, 0.117, 0.03, 0.009];
const GAUSSIAN: [f64; 4] = [0.3634, 0.1175, 0.03454, 0.009497];

fn unit_gaussian(rng: &mut Rng, n: usize) -> Vec<f32> {
    let v: Vec<f32> = (0..n).map(|_| rng.normal()).collect();
    let norm = v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt() as f32;
    v.iter().map(|&x| x / norm).collect()
}

/// The squared error of a round trip of `x`, divided by the squared length of `x`.
fn relative_error(q: &Quantizer, x: &[f32]) -> f64 {
    let n = x.len();
    let (mut codes, mut out) = (vec![0u8; n], vec![0f32; n]);
    let norm = q.quantize_group(x, &mut codes);
    q.dequantize_group(norm, &codes, &mut out);
    let e: f64 = x.iter().zip(&out).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    let l: f64 = x.iter().map(|&a| f64::from(a).powi(2)).sum();
    e / l
}

fn mean_error(q: &Quantizer, vectors: &[Vec<f32>]) -> f64 {
    vectors.iter().map(|v| relative_error(q, v)).sum::<f64>() / vectors.len() as f64
}

/// Symmetric uniform quantization of a group with one scale for the group (the absolute
/// maximum over the largest level): the usual baseline.
fn absmax_error(x: &[f32], bits: u32) -> f64 {
    let top = f64::from((1u32 << (bits - 1)) - 1);
    let max = x.iter().map(|v| f64::from(v.abs())).fold(0.0, f64::max);
    let scale = if max > 0.0 { max / top } else { 1.0 };
    let e: f64 = x
        .iter()
        .map(|&v| {
            let q = (f64::from(v) / scale).round().clamp(-top, top);
            (f64::from(v) - q * scale).powi(2)
        })
        .sum();
    let l: f64 = x.iter().map(|&a| f64::from(a).powi(2)).sum();
    e / l
}

#[test]
fn the_error_of_random_unit_vectors_is_the_number_in_the_paper() {
    for dim in [64usize, 128, 256] {
        let mut rng = Rng::seed_from_u64(dim as u64);
        let vectors: Vec<Vec<f32>> = (0..1500).map(|_| unit_gaussian(&mut rng, dim)).collect();
        for (i, bits) in (1u32..=4).enumerate() {
            let q = Quantizer::new(Config { bits, group: dim, ..Config::default() }).unwrap();
            let m = mean_error(&q, &vectors);
            eprintln!(
                "distortion dim {dim} bits {bits}: measured {m:.5}, codebook {:.5}, paper {}",
                q.codebook().distortion(),
                PAPER[i]
            );
            assert!(
                (m - GAUSSIAN[i]).abs() < 0.08 * GAUSSIAN[i],
                "dim {dim}, {bits} bits: {m} against {}",
                GAUSSIAN[i]
            );
            assert!(
                (m - PAPER[i]).abs() < 0.16 * PAPER[i],
                "dim {dim}, {bits} bits: {m} against the paper's {}",
                PAPER[i]
            );
        }
    }
}

#[test]
fn rotation_and_lloyd_max_beat_absmax_at_the_same_bits_on_gaussian_weights() {
    let mut rng = Rng::seed_from_u64(11);
    let vectors: Vec<Vec<f32>> =
        (0..1500).map(|_| (0..64).map(|_| rng.normal()).collect()).collect();
    for bits in [2u32, 3, 4] {
        let q = Quantizer::new(Config { bits, group: 64, ..Config::default() }).unwrap();
        let ours = mean_error(&q, &vectors);
        let base =
            vectors.iter().map(|v| absmax_error(v, bits)).sum::<f64>() / vectors.len() as f64;
        eprintln!("gaussian groups of 64, {bits} bits: rotated Lloyd-Max {ours:.5}, absmax {base:.5} ({:.2}x)", base / ours);
        assert!(ours < base, "{bits} bits: {ours} against {base}");
    }
}

#[test]
fn rotation_matters_when_a_few_weights_are_far_larger_than_the_rest() {
    let mut rng = Rng::seed_from_u64(12);
    // Groups of 64 weights with two outliers of about 12 times the size of the others.
    let vectors: Vec<Vec<f32>> = (0..1500)
        .map(|_| {
            let mut v: Vec<f32> = (0..64).map(|_| rng.normal()).collect();
            for _ in 0..2 {
                let at = rng.below(64);
                v[at] = 12.0 * if rng.next_u64() >> 63 == 0 { 1.0 } else { -1.0 };
            }
            v
        })
        .collect();
    let with = |rounds| {
        Quantizer::new(Config { bits: 4, group: 64, rounds, ..Config::default() }).unwrap()
    };
    let none = mean_error(&with(0), &vectors);
    let one = mean_error(&with(1), &vectors);
    let two = mean_error(&with(2), &vectors);
    let base = vectors.iter().map(|v| absmax_error(v, 4)).sum::<f64>() / vectors.len() as f64;
    eprintln!("outlier groups, 4 bits: no rotation {none:.5}, one round {one:.5}, two rounds {two:.5}, absmax {base:.5}");
    assert!(one < 0.6 * none, "one round {one} against none {none}");
    assert!(two < 0.6 * none, "two rounds {two} against none {none}");
    assert!(two < base, "{two} against absmax {base}");
}

#[test]
fn any_number_of_rounds_rescues_a_vector_with_a_single_nonzero_weight_and_none_does_not() {
    let mut rng = Rng::seed_from_u64(13);
    let vectors: Vec<Vec<f32>> = (0..300)
        .map(|_| {
            let mut v = vec![0.0f32; 64];
            v[rng.below(64)] = 1.0;
            v
        })
        .collect();
    let with = |rounds| {
        Quantizer::new(Config { bits: 4, group: 64, rounds, ..Config::default() }).unwrap()
    };
    let errors: Vec<f64> = (0..=3).map(|r| mean_error(&with(r), &vectors)).collect();
    eprintln!("one-hot groups, 4 bits, rounds 0 to 3: {errors:?}");
    // Without a rotation the one large weight is rounded to the nearest of 16 values for a
    // Gaussian of 1/8 and the rest are all rounded to the one near zero.
    assert!(errors[0] > 0.2, "{errors:?}");
    // With one, two or three rounds the error is that of a Gaussian vector or better; which
    // number of rounds is best depends on the input (here one is, then three, then two), so
    // the default of two is not chosen by this.
    for rounds in 1..=3 {
        assert!(
            errors[rounds] < 0.02 && errors[rounds] < 0.05 * errors[0],
            "{rounds} rounds: {errors:?}"
        );
    }
}

#[test]
fn the_product_on_a_quantized_matrix_has_the_error_the_codebook_predicts() {
    let mut rng = Rng::seed_from_u64(14);
    let (rows, cols) = (128usize, 512usize);
    let w: Vec<f32> = (0..rows * cols).map(|_| rng.normal()).collect();
    let x: Vec<f32> = (0..cols).map(|_| rng.normal()).collect();
    let exact: Vec<f64> = (0..rows)
        .map(|r| (0..cols).map(|c| f64::from(w[r * cols + c]) * f64::from(x[c])).sum())
        .collect();
    let norm: f64 = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
    let mut previous = f64::INFINITY;
    for bits in [2u32, 3, 4, 8] {
        let q = Quantizer::new(Config { bits, group: 64, ..Config::default() }).unwrap();
        let m = q.quantize_matrix(rows, cols, &w).unwrap();
        let mut y = vec![0f32; rows];
        m.matvec(&x, &mut y).unwrap();
        let err: f64 =
            y.iter().zip(&exact).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>().sqrt()
                / norm;
        let predicted = q.codebook().distortion().sqrt();
        eprintln!("matvec {rows}x{cols}, {bits} bits: relative error {err:.4}, predicted {predicted:.4}, {:.2} bits a weight", m.bits_per_weight());
        assert!(err < previous, "more bits must give less error");
        assert!(
            err > 0.7 * predicted && err < 1.4 * predicted,
            "{bits} bits: {err} against {predicted}"
        );
        previous = err;
    }
}
