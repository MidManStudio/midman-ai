// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "tests/fast_math.rs"
// ============================================================================
//! The fused multiply-add mode (`set_fast_math`): it is the same bits for every number of
//! threads, it differs from the exact mode only in the last bits, and it can be switched off
//! again.
//!
//! The switch is process-wide, so everything is one test: a second test in this file would
//! run beside it and see the mode change under it.

use midman_foundation::Rng;
use midman_tensor::kernels::{
    fast_exp_active, fast_math, fast_math_active, set_fast_math, set_force_scalar,
};
use midman_tensor::{with_threads, Tensor};

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn noise(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 1.0, &mut Rng::seed_from_u64(seed)).unwrap()
}

/// The forward result and every gradient of a small attention-and-projection chain, as bits.
fn run(threads: usize) -> Vec<Vec<u32>> {
    with_threads(threads, || {
        let mut rng = Rng::seed_from_u64(5);
        let targets: Vec<usize> = (0..2 * 3 * 40).map(|_| rng.below(50)).collect();
        let q = noise(&[2, 3, 40, 32], 12).leaf_requiring_grad();
        let kt = noise(&[2, 3, 32, 40], 13).leaf_requiring_grad();
        let v = noise(&[2, 3, 40, 32], 14).leaf_requiring_grad();
        let w = noise(&[32, 50], 15).leaf_requiring_grad();
        let x = noise(&[3, 67, 90], 16).leaf_requiring_grad();
        let wide = noise(&[90, 75], 17).leaf_requiring_grad();
        let heads = q.matmul(&kt).unwrap().softmax(-1).unwrap().matmul(&v).unwrap();
        let logits = heads.reshape(&[2 * 3 * 40, 32]).unwrap().matmul(&w).unwrap();
        let loss = logits.cross_entropy(&targets).unwrap();
        let wide_out = x.matmul(&wide).unwrap();
        let both = loss.add(&wide_out.sum_all()).unwrap();
        let value = both.to_vec();
        let grads = both.backward().unwrap();
        let mut result = vec![bits(&value)];
        for input in [&q, &kt, &v, &w, &x, &wide] {
            result.push(bits(grads.get(input).unwrap()));
        }
        result
    })
}

/// A single linear layer, by the three products it uses: the forward product (`A*B`), the
/// gradient of the input (`A*B^T`, run through `A*B`) and the gradient of the weights (`A^T*B`).
/// The largest difference between two lists of numbers given as bits.
fn max_difference(a: &[u32], b: &[u32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f32::from_bits(x) - f32::from_bits(y)).abs())
        .fold(0.0, f32::max)
}

fn linear_parts() -> [Vec<u32>; 3] {
    let x = noise(&[40, 70], 21).leaf_requiring_grad();
    let w = noise(&[70, 50], 22).leaf_requiring_grad();
    let out = x.matmul(&w).unwrap();
    let forward = bits(&out.to_vec());
    // A random weight for every output, so the gradients flowing back are not all 1.0 (a product
    // with 1.0 is exact, and the fused and exact kernels would agree on it).
    let weights = noise(&[40, 50], 23);
    let grads = out.mul(&weights).unwrap().sum_all().backward().unwrap();
    [forward, bits(grads.get(&x).unwrap()), bits(grads.get(&w).unwrap())]
}

/// The three places the vectorized exponential is used, by themselves: a softmax, the
/// cross-entropy loss, and the gradient of the cross-entropy.
fn exp_parts() -> [Vec<u32>; 3] {
    let mut rng = Rng::seed_from_u64(31);
    let targets: Vec<usize> = (0..90).map(|_| rng.below(203)).collect();
    let x = noise(&[90, 203], 32).leaf_requiring_grad();
    let softmax = bits(&x.softmax(-1).unwrap().to_vec());
    let loss = x.cross_entropy(&targets).unwrap();
    let grads = loss.backward().unwrap();
    // The mean loss is one number, rounded, and the vectorized exponential can leave it
    // unchanged by luck, so the loss is taken on 40 different small inputs: some of them differ.
    let losses: Vec<u32> = (0..40u64)
        .map(|seed| {
            let logits = noise(&[8, 203], 100 + seed);
            let t: Vec<usize> = (0..8).map(|i| (seed as usize * 7 + i * 13) % 203).collect();
            logits.cross_entropy(&t).unwrap().to_vec()[0].to_bits()
        })
        .collect();
    [softmax, losses, bits(grads.get(&x).unwrap())]
}

#[test]
fn fast_math_is_repeatable_across_threads_and_close_to_exact() {
    assert!(!fast_math(), "the default is off");
    let exact = run(1);
    let exact_parts = linear_parts();
    let exact_exp = exp_parts();
    set_fast_math(true);
    assert!(fast_math());
    let fused = run(1);
    let fused_parts = linear_parts();
    let fused_exp = exp_parts();
    let exp_active = fast_exp_active();
    for threads in [2, 5] {
        assert!(fused_exp == with_threads(threads, exp_parts), "exp parts on {threads} threads");
    }
    for threads in [2, 3, 4, 7] {
        assert!(fused == run(threads), "fast math on {threads} threads");
    }
    assert!(fused == run(1), "fast math twice");
    set_fast_math(false);
    assert!(!fast_math());
    assert!(!fast_math_active());
    assert!(exact == run(1), "back to exact");

    // Whether the mode really changed the arithmetic depends on the machine: without AVX and
    // FMA (or without the `avx` feature) it is the exact computation and the bits are equal.
    set_fast_math(true);
    let active = fast_math_active();
    set_fast_math(false);
    if active {
        assert!(exact != fused, "the fused kernels were active but changed nothing");
        // Each of the three products took the fused path, not only one of them.
        for (name, (e, f)) in ["forward", "input gradient", "weight gradient"]
            .into_iter()
            .zip(exact_parts.iter().zip(&fused_parts))
        {
            assert!(e != f, "the {name} product did not use the fused kernel");
        }
        // The softmax, the loss and its gradient each used the vectorized exponential, where
        // the CPU has AVX2 (it has FMA, or the fused kernels would not be active).
        for (name, (e, f)) in
            ["softmax", "loss", "loss gradient"].into_iter().zip(exact_exp.iter().zip(&fused_exp))
        {
            if exp_active {
                let differ = e.iter().zip(f).filter(|(a, b)| a != b).count();
                let needed = if name == "loss" { 3 } else { 1 };
                assert!(differ >= needed, "the {name} did not use the vectorized exp ({differ})");
                // And what it computed is the same thing to rounding: softmax values are at most
                // 1, the gradient about 1/90, the losses about 5.
                let tolerance = if name == "loss" { 1e-5 } else { 1e-6 };
                let error = max_difference(e, f);
                assert!(error <= tolerance, "the {name} is off by {error}");
            } else {
                assert!(e == f, "the {name} changed without the vectorized exp");
            }
        }
        // Forcing the scalar kernels wins over fast math: the results are the exact ones.
        set_fast_math(true);
        set_force_scalar(true);
        assert!(!fast_math_active(), "fast math is not active with the scalar kernels forced");
        assert!(!fast_exp_active(), "nor the vectorized exp");
        let forced = run(1);
        set_force_scalar(false);
        set_fast_math(false);
        assert!(exact == forced, "scalar kernels forced under fast math");
    } else {
        assert!(exact == fused, "fast math is a no-op here, so the bits must match");
        assert!(exact_parts == fused_parts);
    }
    // Close either way: the forward loss agrees to about 6 digits.
    let loss = |bits: &[u32]| f32::from_bits(bits[0]);
    let (a, b) = (loss(&exact[0]), loss(&fused[0]));
    assert!(((a - b) / a).abs() < 1e-4, "{a} against {b}");
}
