// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "tests/threads.rs"
// ============================================================================
//! The results of the operations that share their work over threads, forward and backward,
//! are the same bits for every number of threads.
//!
//! Each case is big enough to be shared (see `MIN_PARALLEL_WORK` in the crate) and its row or
//! matrix count is not a multiple of the thread counts tried. [`with_threads`] sets the count
//! for the calling test only, so these tests do not disturb each other.

use midman_foundation::Rng;
use midman_tensor::{with_threads, Tensor};

const COUNTS: [usize; 5] = [2, 3, 4, 7, 16];

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

fn noise(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 1.0, &mut Rng::seed_from_u64(seed)).unwrap()
}

/// Forward result and the gradients of every input, as bits, for `threads` threads.
fn run(threads: usize, case: &dyn Fn() -> (Tensor, Vec<Tensor>)) -> Vec<Vec<u32>> {
    with_threads(threads, || {
        let (out, inputs) = case();
        let grads = out.sum_all().backward().unwrap();
        let mut result = vec![bits(&out.to_vec())];
        for input in &inputs {
            result.push(bits(grads.get(input).unwrap()));
        }
        result
    })
}

fn assert_same_for_every_count(name: &str, case: &dyn Fn() -> (Tensor, Vec<Tensor>)) {
    let want = run(1, case);
    for threads in COUNTS {
        assert_eq!(want, run(threads, case), "{name} on {threads} threads");
    }
}

#[test]
fn a_linear_layer_product_and_both_its_gradients() {
    // [rows, k] x [k, n]: forward is gemm_nn, the gradients are gemm_nt and gemm_tn.
    assert_same_for_every_count("linear", &|| {
        let a = noise(&[3, 67, 90], 1).leaf_requiring_grad();
        let w = noise(&[90, 75], 2).leaf_requiring_grad();
        (a.matmul(&w).unwrap(), vec![a, w])
    });
}

#[test]
fn a_batched_product_with_more_matrices_than_threads() {
    // 24 matrices: shared out over the threads as whole matrices.
    assert_same_for_every_count("batched many", &|| {
        let a = noise(&[4, 6, 31, 30], 3).leaf_requiring_grad();
        let b = noise(&[4, 6, 30, 37], 4).leaf_requiring_grad();
        (a.matmul(&b).unwrap(), vec![a, b])
    });
}

#[test]
fn a_batched_product_with_fewer_matrices_than_threads() {
    // 2 matrices: done one after the other, each product shared by rows.
    assert_same_for_every_count("batched few", &|| {
        let a = noise(&[2, 150, 90], 5).leaf_requiring_grad();
        let b = noise(&[2, 90, 110], 6).leaf_requiring_grad();
        (a.matmul(&b).unwrap(), vec![a, b])
    });
}

#[test]
fn softmax_over_the_last_axis() {
    assert_same_for_every_count("softmax", &|| {
        let x = noise(&[157, 211], 7).leaf_requiring_grad();
        let w = noise(&[157, 211], 8);
        (x.softmax(-1).unwrap().mul(&w).unwrap(), vec![x])
    });
}

#[test]
fn cross_entropy_loss_and_gradient() {
    let mut rng = Rng::seed_from_u64(9);
    let targets: Vec<usize> = (0..301).map(|_| rng.below(511)).collect();
    assert_same_for_every_count("cross entropy", &|| {
        let x = noise(&[301, 511], 10).leaf_requiring_grad();
        (x.cross_entropy(&targets).unwrap(), vec![x])
    });
}

#[test]
fn a_chain_of_the_operations_is_the_same_end_to_end() {
    // The shape of one attention head followed by a loss: scores, softmax, values, logits.
    let mut rng = Rng::seed_from_u64(11);
    let targets: Vec<usize> = (0..2 * 3 * 40).map(|_| rng.below(50)).collect();
    assert_same_for_every_count("chain", &|| {
        let q = noise(&[2, 3, 40, 32], 12).leaf_requiring_grad();
        let kt = noise(&[2, 3, 32, 40], 13).leaf_requiring_grad();
        let v = noise(&[2, 3, 40, 32], 14).leaf_requiring_grad();
        let w = noise(&[32, 50], 15).leaf_requiring_grad();
        let scores = q.matmul(&kt).unwrap().softmax(-1).unwrap();
        let heads = scores.matmul(&v).unwrap();
        let logits = heads.reshape(&[2 * 3 * 40, 32]).unwrap().matmul(&w).unwrap();
        (logits.cross_entropy(&targets).unwrap(), vec![q, kt, v, w])
    });
}
