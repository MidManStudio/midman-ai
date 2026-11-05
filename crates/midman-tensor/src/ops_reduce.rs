// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "ops_reduce.rs"
// ============================================================================
//! Reductions along an axis, softmax, and the cross-entropy loss.

use std::sync::Arc;

use midman_foundation::{Error, Result};

use crate::autograd::make_op;
use crate::kernels::fast_exp_active;
use crate::parallel::par_rows;
use crate::shape::{axis_split, normalize_axis};
use crate::tensor::Tensor;

// The vectorized exponential's row operations, where they exist. Where they do not, `fast_exp_active`
// is false and these are never called.
#[cfg(all(feature = "avx", target_arch = "x86_64"))]
use crate::fastexp::{div_mul, exp_sum, exp_sum_into};
#[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
fn exp_sum_into(_: &[f32], _: f32, _: &mut [f32]) -> f32 {
    unreachable!("the vectorized exp is only used where it exists")
}
#[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
fn exp_sum(_: &[f32], _: f32) -> f32 {
    unreachable!("the vectorized exp is only used where it exists")
}
#[cfg(not(all(feature = "avx", target_arch = "x86_64")))]
fn div_mul(_: &mut [f32], _: f32, _: f32) {
    unreachable!("the vectorized exp is only used where it exists")
}

/// What one exponential costs, as a number of multiply-adds, for deciding whether work is big enough to share.
const EXP_COST: usize = 8;

impl Tensor {
    /// Sum of all elements, as a rank-0 tensor. Accumulates in `f64`.
    pub fn sum_all(&self) -> Tensor {
        let total = self.data().iter().map(|&v| f64::from(v)).sum::<f64>() as f32;
        let n = self.numel();
        make_op(Vec::new(), Arc::new(vec![total]), &[self], move |g, _| vec![Some(vec![g[0]; n])])
    }

    /// Mean of all elements, as a rank-0 tensor.
    pub fn mean_all(&self) -> Tensor {
        self.sum_all().scale(1.0 / self.numel() as f32)
    }

    /// Sum along one axis. With `keepdim` the axis stays with size 1,
    /// otherwise it is removed. Negative axes count from the end.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the axis is out of range.
    pub fn sum_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let axis = normalize_axis(axis, self.rank())?;
        let (outer, len, inner) = axis_split(self.shape(), axis);
        let mut out = vec![0.0f32; outer * inner];
        if inner == 1 {
            // The summed axis is contiguous: one running total per block, added in the
            // same order as the general loop below, so the result is the same bit for bit.
            for (block, o) in self.data().chunks_exact(len).zip(out.iter_mut()) {
                let mut total = 0.0f32;
                for &v in block {
                    total += v;
                }
                *o = total;
            }
        } else {
            for (block, out_row) in
                self.data().chunks_exact(len * inner).zip(out.chunks_exact_mut(inner))
            {
                for row in block.chunks_exact(inner) {
                    for (o, &v) in out_row.iter_mut().zip(row) {
                        *o += v;
                    }
                }
            }
        }
        let mut out_shape = self.shape().to_vec();
        if keepdim {
            out_shape[axis] = 1;
        } else {
            out_shape.remove(axis);
        }
        Ok(make_op(out_shape, Arc::new(out), &[self], move |g, _| {
            let mut dx = vec![0.0f32; outer * len * inner];
            if inner == 1 {
                for (block, &gv) in dx.chunks_exact_mut(len).zip(g) {
                    block.fill(gv);
                }
            } else {
                for (block, g_row) in dx.chunks_exact_mut(len * inner).zip(g.chunks_exact(inner)) {
                    for row in block.chunks_exact_mut(inner) {
                        row.copy_from_slice(g_row);
                    }
                }
            }
            vec![Some(dx)]
        }))
    }

    /// Mean along one axis. See [`Tensor::sum_axis`].
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the axis is out of range.
    pub fn mean_axis(&self, axis: isize, keepdim: bool) -> Result<Tensor> {
        let len = self.shape()[normalize_axis(axis, self.rank())?];
        Ok(self.sum_axis(axis, keepdim)?.scale(1.0 / len as f32))
    }

    /// Softmax along one axis, computed in the numerically stable way.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the axis is out of range.
    pub fn softmax(&self, axis: isize) -> Result<Tensor> {
        let axis = normalize_axis(axis, self.rank())?;
        let (outer, len, inner) = axis_split(self.shape(), axis);
        let x = self.data();
        let mut y = vec![0.0f32; x.len()];
        if inner == 1 {
            // The axis is contiguous, so each softmax is over one slice. Same operations,
            // in the same order, as the strided loop below.
            // The rows are shared over the threads; each is computed alone, so the bits do not
            // depend on how many threads there are.
            let fast = fast_exp_active();
            par_rows(&mut y, len, EXP_COST * len, |first, y_block| {
                let rows = y_block.len() / len;
                let x_block = &x[first * len..(first + rows) * len];
                for (row, dst) in x_block.chunks_exact(len).zip(y_block.chunks_exact_mut(len)) {
                    // A fold and not a `for` loop with a running maximum: the compiler vectorizes
                    // this form of the reduction and not the other, and the difference was 75 of the
                    // 175 microseconds of a softmax over [256, 128]. The maximum is the same either way.
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum = if fast {
                        exp_sum_into(row, max, dst)
                    } else {
                        let mut sum = 0.0f32;
                        for (d, &v) in dst.iter_mut().zip(row) {
                            let e = (v - max).exp();
                            *d = e;
                            sum += e;
                        }
                        sum
                    };
                    let inv = 1.0 / sum;
                    for d in dst.iter_mut() {
                        *d *= inv;
                    }
                }
            });
        } else {
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * len * inner + i;
                    let mut max = f32::NEG_INFINITY;
                    for k in 0..len {
                        max = max.max(x[base + k * inner]);
                    }
                    let mut sum = 0.0f32;
                    for k in 0..len {
                        let e = (x[base + k * inner] - max).exp();
                        y[base + k * inner] = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for k in 0..len {
                        y[base + k * inner] *= inv;
                    }
                }
            }
        }
        let y = Arc::new(y);
        let y2 = Arc::clone(&y);
        Ok(make_op(self.shape().to_vec(), y, &[self], move |g, _| {
            // dx = y * (g - sum(g * y)) along the axis
            let mut dx = vec![0.0f32; g.len()];
            if inner == 1 {
                par_rows(&mut dx, len, 2 * len, |first, dx_block| {
                    let rows = dx_block.len() / len;
                    let range = first * len..(first + rows) * len;
                    for ((g_row, y_row), dx_row) in g[range.clone()]
                        .chunks_exact(len)
                        .zip(y2[range].chunks_exact(len))
                        .zip(dx_block.chunks_exact_mut(len))
                    {
                        let mut dot = 0.0f32;
                        for (&gi, &yi) in g_row.iter().zip(y_row) {
                            dot += gi * yi;
                        }
                        for ((d, &gi), &yi) in dx_row.iter_mut().zip(g_row).zip(y_row) {
                            *d = yi * (gi - dot);
                        }
                    }
                });
            } else {
                for o in 0..outer {
                    for i in 0..inner {
                        let base = o * len * inner + i;
                        let mut dot = 0.0f32;
                        for k in 0..len {
                            dot += g[base + k * inner] * y2[base + k * inner];
                        }
                        for k in 0..len {
                            let idx = base + k * inner;
                            dx[idx] = y2[idx] * (g[idx] - dot);
                        }
                    }
                }
            }
            vec![Some(dx)]
        }))
    }

    /// Log-softmax along one axis, computed in the numerically stable way.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the axis is out of range.
    pub fn log_softmax(&self, axis: isize) -> Result<Tensor> {
        let axis = normalize_axis(axis, self.rank())?;
        let (outer, len, inner) = axis_split(self.shape(), axis);
        let x = self.data();
        let mut y = vec![0.0f32; x.len()];
        for o in 0..outer {
            for i in 0..inner {
                let base = o * len * inner + i;
                let mut max = f32::NEG_INFINITY;
                for k in 0..len {
                    max = max.max(x[base + k * inner]);
                }
                let mut sum = 0.0f32;
                for k in 0..len {
                    sum += (x[base + k * inner] - max).exp();
                }
                let lse = max + sum.ln();
                for k in 0..len {
                    y[base + k * inner] = x[base + k * inner] - lse;
                }
            }
        }
        let y = Arc::new(y);
        let y2 = Arc::clone(&y);
        Ok(make_op(self.shape().to_vec(), y, &[self], move |g, _| {
            // dx = g - exp(y) * sum(g) along the axis
            let mut dx = vec![0.0f32; g.len()];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * len * inner + i;
                    let mut total = 0.0f32;
                    for k in 0..len {
                        total += g[base + k * inner];
                    }
                    for k in 0..len {
                        let idx = base + k * inner;
                        dx[idx] = g[idx] - y2[idx].exp() * total;
                    }
                }
            }
            vec![Some(dx)]
        }))
    }

    /// Mean cross-entropy between `[N, V]` logits and `N` target class indices.
    ///
    /// Computed directly from the logits with the log-sum-exp trick, so large
    /// logits do not overflow.
    ///
    /// # Errors
    ///
    /// Returns [`Error::Shape`] if the logits are not rank 2 or there is not one
    /// target per row, and [`Error::IndexOutOfRange`] if a target is not below `V`.
    pub fn cross_entropy(&self, targets: &[usize]) -> Result<Tensor> {
        if self.rank() != 2 {
            return Err(Error::shape(
                "cross_entropy",
                format!("logits must have shape [N, V], got {:?}", self.shape()),
            ));
        }
        let (n, v) = (self.shape()[0], self.shape()[1]);
        if targets.len() != n {
            return Err(Error::shape(
                "cross_entropy",
                format!("{} logit rows but {} targets", n, targets.len()),
            ));
        }
        if let Some(&bad) = targets.iter().find(|&&t| t >= v) {
            return Err(Error::index("target class", bad, v));
        }
        // The loss of each row, computed on the threads, then added up in row order on this
        // one: the sum is the same sequence of additions whatever the number of threads.
        let mut row_loss = vec![0.0f32; n];
        let logits_data = self.data();
        let fast = fast_exp_active();
        par_rows(&mut row_loss, 1, EXP_COST * v, |first, out| {
            for (i, slot) in out.iter_mut().enumerate() {
                let r = first + i;
                let row = &logits_data[r * v..(r + 1) * v];
                let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sum: f32 = if fast {
                    exp_sum(row, max)
                } else {
                    row.iter().map(|&z| (z - max).exp()).sum()
                };
                *slot = max + sum.ln() - row[targets[r]];
            }
        });
        let mut total = 0.0f64;
        for &loss in &row_loss {
            total += f64::from(loss);
        }
        let loss = (total / n as f64) as f32;
        let (logits, targets) = (self.clone(), targets.to_vec());
        Ok(make_op(Vec::new(), Arc::new(vec![loss]), &[self], move |g, _| {
            let scale = g[0] / n as f32;
            let mut dx = vec![0.0f32; n * v];
            let logits_data = logits.data();
            let fast = fast_exp_active();
            par_rows(&mut dx, v, 2 * EXP_COST * v, |first, block| {
                for (i, drow) in block.chunks_exact_mut(v).enumerate() {
                    let r = first + i;
                    let row = &logits_data[r * v..(r + 1) * v];
                    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if fast {
                        // The exponentials are made once, kept in the row, and turned into
                        // the gradient in place.
                        let sum = exp_sum_into(row, max, drow);
                        div_mul(drow, sum, scale);
                    } else {
                        let sum: f32 = row.iter().map(|&z| (z - max).exp()).sum();
                        for (d, &z) in drow.iter_mut().zip(row) {
                            *d = (z - max).exp() / sum * scale;
                        }
                    }
                    drow[targets[r]] -= scale;
                }
            });
            vec![Some(dx)]
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(values: &[f32], shape: &[usize]) -> Tensor {
        Tensor::from_vec(values.to_vec(), shape).unwrap()
    }

    fn close(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len(), "{a:?} vs {b:?}");
        for (x, y) in a.iter().zip(b) {
            assert!((x - y).abs() < 1e-5, "{a:?} vs {b:?}");
        }
    }

    #[test]
    fn whole_tensor_reductions() {
        let a = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        assert_eq!(a.sum_all().item().unwrap(), 10.0);
        assert_eq!(a.mean_all().item().unwrap(), 2.5);
        assert_eq!(a.sum_all().rank(), 0);
    }

    #[test]
    fn axis_reductions_and_keepdim() {
        let a = t(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        assert_eq!(a.sum_axis(0, false).unwrap().to_vec(), vec![5.0, 7.0, 9.0]);
        assert_eq!(a.sum_axis(1, false).unwrap().to_vec(), vec![6.0, 15.0]);
        assert_eq!(a.sum_axis(-1, true).unwrap().shape(), &[2, 1]);
        assert_eq!(a.sum_axis(0, true).unwrap().shape(), &[1, 3]);
        assert_eq!(a.mean_axis(1, false).unwrap().to_vec(), vec![2.0, 5.0]);
        assert!(a.sum_axis(2, false).is_err());
        let cube = t(&(0..24).map(|v| v as f32).collect::<Vec<_>>(), &[2, 3, 4]);
        // middle axis: out[o][i] = sum_k cube[o][k][i]
        let mid = cube.sum_axis(1, false).unwrap();
        assert_eq!(mid.shape(), &[2, 4]);
        assert_eq!(mid.to_vec()[0], 0.0 + 4.0 + 8.0);
        assert_eq!(mid.to_vec()[7], 15.0 + 19.0 + 23.0);
    }

    #[test]
    fn softmax_rows_sum_to_one_and_match_known_values() {
        let x = t(&[1.0, 2.0, 3.0, 0.0, 0.0, 0.0], &[2, 3]);
        let y = x.softmax(-1).unwrap();
        close(&y.data()[..3], &[0.090_030_57, 0.244_728_47, 0.665_240_96]);
        close(&y.data()[3..], &[1.0 / 3.0; 3]);
        let sums = y.sum_axis(1, false).unwrap();
        close(&sums.to_vec(), &[1.0, 1.0]);
    }

    #[test]
    fn softmax_over_a_non_last_axis() {
        let x = t(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let y = x.softmax(0).unwrap();
        // columns are normalized: (1,3) and (2,4)
        let e = (-2.0f32).exp();
        close(
            y.data(),
            &[
                1.0 / (1.0 + 1.0 / e),
                1.0 / (1.0 + 1.0 / e),
                1.0 - 1.0 / (1.0 + 1.0 / e),
                1.0 - 1.0 / (1.0 + 1.0 / e),
            ],
        );
        close(&y.sum_axis(0, false).unwrap().to_vec(), &[1.0, 1.0]);
    }

    #[test]
    fn softmax_is_stable_for_huge_logits() {
        let y = t(&[1000.0, 1000.0, -1000.0], &[3]).softmax(0).unwrap();
        assert!(y.is_finite());
        close(y.data(), &[0.5, 0.5, 0.0]);
    }

    #[test]
    fn log_softmax_is_the_log_of_softmax() {
        let x = t(&[0.5, -1.0, 2.0, 3.0, 3.0, 3.0], &[2, 3]);
        let a = x.log_softmax(1).unwrap().to_vec();
        let b: Vec<f32> = x.softmax(1).unwrap().data().iter().map(|v| v.ln()).collect();
        close(&a, &b);
        assert!(t(&[1000.0, 0.0], &[2]).log_softmax(0).unwrap().is_finite());
    }

    #[test]
    fn cross_entropy_known_values() {
        // Uniform logits over 2 classes: loss is ln 2 whatever the target is.
        let uniform = t(&[0.0, 0.0], &[1, 2]);
        close(&[uniform.cross_entropy(&[0]).unwrap().item().unwrap()], &[std::f32::consts::LN_2]);
        // A confident correct prediction has a near-zero loss.
        let sure = t(&[20.0, 0.0, 0.0], &[1, 3]);
        assert!(sure.cross_entropy(&[0]).unwrap().item().unwrap() < 1e-6);
        // Mean over rows: ln 2 and 0 average to ln 2 / 2.
        let two = t(&[0.0, 0.0, 50.0, -50.0], &[2, 2]);
        close(
            &[two.cross_entropy(&[1, 0]).unwrap().item().unwrap()],
            &[std::f32::consts::LN_2 / 2.0],
        );
    }

    #[test]
    fn cross_entropy_gradient_is_softmax_minus_onehot() {
        let logits = t(&[0.0, 0.0], &[1, 2]).leaf_requiring_grad();
        let grads = logits.cross_entropy(&[0]).unwrap().backward().unwrap();
        close(grads.get(&logits).unwrap(), &[-0.5, 0.5]);
    }

    #[test]
    fn cross_entropy_validates_its_inputs() {
        let logits = t(&[0.0; 6], &[2, 3]);
        assert!(matches!(logits.cross_entropy(&[0]), Err(Error::Shape { .. })));
        assert!(matches!(logits.cross_entropy(&[0, 3]), Err(Error::IndexOutOfRange { .. })));
        assert!(matches!(t(&[0.0; 3], &[3]).cross_entropy(&[0]), Err(Error::Shape { .. })));
    }

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let unit = (state >> 40) as f32 / (1u64 << 24) as f32;
                let sign = if state & 1 == 0 { 1.0 } else { -1.0 };
                sign * (0.01 + unit * 4.0) * [1.0, 10.0, 0.1][(state >> 8) as usize % 3]
            })
            .collect()
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    fn tensor(values: Vec<f32>, shape: &[usize]) -> Tensor {
        Tensor::from_vec(values, shape).unwrap()
    }

    #[test]
    fn sum_axis_matches_a_plain_sequential_sum_on_every_axis() {
        let shape = [3usize, 4, 5];
        for axis in 0..3usize {
            for keepdim in [false, true] {
                let x = tensor(noise(60, 1 + axis as u64), &shape).leaf_requiring_grad();
                let (outer, len, inner) = axis_split(&shape, axis);
                let mut want = vec![0.0f32; outer * inner];
                for o in 0..outer {
                    for i in 0..inner {
                        for k in 0..len {
                            want[o * inner + i] += x.data()[(o * len + k) * inner + i];
                        }
                    }
                }
                let y = x.sum_axis(axis as isize, keepdim).unwrap();
                assert_eq!(bits(y.data()), bits(&want), "axis {axis}, keepdim {keepdim}");
                let mut out_shape = shape.to_vec();
                if keepdim {
                    out_shape[axis] = 1;
                } else {
                    out_shape.remove(axis);
                }
                assert_eq!(y.shape(), out_shape.as_slice());
                // Every input element receives the weight of the output element it was summed into.
                let w = tensor(noise(outer * inner, 7), y.shape());
                let grads = y.mul(&w).unwrap().sum_all().backward().unwrap();
                let want_dx: Vec<f32> = (0..60)
                    .map(|idx| {
                        let (o, i) = (idx / (len * inner), idx % inner);
                        w.data()[o * inner + i]
                    })
                    .collect();
                assert_eq!(
                    bits(grads.get(&x).unwrap()),
                    bits(&want_dx),
                    "axis {axis}, keepdim {keepdim}"
                );
            }
        }
    }

    #[test]
    fn the_last_axis_of_a_long_row_sums_in_order() {
        // 0.1 added to a large value is lost unless the additions come in the written order,
        // so a reordered sum would show here.
        let mut row = vec![1.0e8f32];
        row.resize(64, 0.1);
        let x = tensor(row.clone(), &[1, 64]);
        let mut want = 0.0f32;
        for v in &row {
            want += v;
        }
        assert_eq!(x.sum_axis(-1, false).unwrap().data()[0].to_bits(), want.to_bits());
    }

    /// The strided softmax this crate used before the contiguous fast path, kept as the reference.
    fn reference_softmax(x: &[f32], shape: &[usize], axis: usize) -> Vec<f32> {
        let (outer, len, inner) = axis_split(shape, axis);
        let mut y = vec![0.0f32; x.len()];
        for o in 0..outer {
            for i in 0..inner {
                let base = o * len * inner + i;
                let mut max = f32::NEG_INFINITY;
                for k in 0..len {
                    max = max.max(x[base + k * inner]);
                }
                let mut sum = 0.0f32;
                for k in 0..len {
                    let e = (x[base + k * inner] - max).exp();
                    y[base + k * inner] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for k in 0..len {
                    y[base + k * inner] *= inv;
                }
            }
        }
        y
    }

    #[test]
    fn softmax_matches_the_strided_reference_bit_for_bit_on_every_axis() {
        let shape = [3usize, 4, 5];
        for axis in 0..3usize {
            let x = tensor(noise(60, 11 + axis as u64), &shape).leaf_requiring_grad();
            let y = x.softmax(axis as isize).unwrap();
            let want = reference_softmax(x.data(), &shape, axis);
            assert_eq!(bits(y.data()), bits(&want), "axis {axis}");
            // dx = y * (g - sum(g * y)) with g the weights.
            let w = tensor(noise(60, 21), &shape);
            let grads = y.mul(&w).unwrap().sum_all().backward().unwrap();
            let (outer, len, inner) = axis_split(&shape, axis);
            let mut want_dx = vec![0.0f32; 60];
            for o in 0..outer {
                for i in 0..inner {
                    let base = o * len * inner + i;
                    let mut dot = 0.0f32;
                    for k in 0..len {
                        dot += w.data()[base + k * inner] * want[base + k * inner];
                    }
                    for k in 0..len {
                        let idx = base + k * inner;
                        want_dx[idx] = want[idx] * (w.data()[idx] - dot);
                    }
                }
            }
            assert_eq!(bits(grads.get(&x).unwrap()), bits(&want_dx), "axis {axis}");
        }
    }

    #[test]
    fn softmax_over_a_single_element_axis_is_one() {
        let x = tensor(noise(6, 3), &[6, 1]);
        assert_eq!(x.softmax(-1).unwrap().to_vec(), vec![1.0; 6]);
    }
}
