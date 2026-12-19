// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "parallel.rs"
// ============================================================================
//! Training on several devices at once: each has its own copy of the model and a share of every
//! batch, and they are kept equal by averaging their gradients on the host.
//!
//! One step is two phases. In the first every device, on a thread of its own, runs the forward
//! and backward pass on its share of the batch (`Trainer::forward_backward`) and copies its
//! gradients to the host. The host then averages them, and takes the sum of squares of the
//! average in `f64`. In the second phase every device takes that average and that sum
//! (`Trainer::apply_gradients`) and updates its weights. Each device's loss is the mean over its
//! own tokens, and the shares have the same size, so the mean of the shares' gradients is the
//! gradient of the whole batch. Devices that start from the same weights, and are given the same
//! gradients and the same sum, take the same step to the last bit (AdamW works on one weight at a
//! time, and the clipping factor comes from the sum that the host gave), so there is nothing to
//! bring back into line later.
//!
//! With one device a step is just `Trainer::step`: no thread, no copy through the host.

use crate::device::Device;
use crate::step::{Hyper, NamedWeights, Report, SavedRun, Trainer, Weights};
use midman_foundation::{Error, Result};
use midman_model_config::ModelConfig;
use std::thread;

/// The most devices a run is spread over.
pub const MAX_DEVICES: usize = 8;

/// Whether a batch of `batch` sequences divides among `devices` devices, a whole number of
/// sequences each (`%` and `is_multiple_of` are each refused by one of the two compilers).
pub fn divides(batch: usize, devices: usize) -> bool {
    devices != 0 && (batch / devices) * devices == batch
}

/// The copies of one model on `n` devices.
pub struct Replicas<D: Device> {
    trainers: Vec<Trainer<D>>,
    /// Each device's gradients, copied back after its backward pass. After the averaging the
    /// first holds the average.
    grads: Vec<Vec<Vec<f32>>>,
    batch: usize,
    seq: usize,
}

/// Replaces the first replica's gradients with the mean of all of them and returns the sum of
/// the squares of that mean, taken in `f64`. The mean is the sum divided by the number of
/// replicas, so it is the correctly rounded mean of the numbers added in the order of the
/// replicas.
fn average(grads: &mut [Vec<Vec<f32>>]) -> f64 {
    let count = grads.len() as f32;
    let (first, rest) = grads.split_first_mut().expect("at least one replica");
    let mut sumsq = 0.0f64;
    for (j, mean) in first.iter_mut().enumerate() {
        for other in rest.iter() {
            for (x, y) in mean.iter_mut().zip(&other[j]) {
                *x += *y;
            }
        }
        for x in mean.iter_mut() {
            *x /= count;
            sumsq += f64::from(*x) * f64::from(*x);
        }
    }
    sumsq
}

/// Runs `work` on every trainer, each on a thread of its own, with that trainer's item of
/// `extras`, and gives the results in the trainers' order. The first error, in that order, is the
/// error of the whole; a thread that panicked is one.
fn on_each<D, E, T, F>(trainers: &mut [Trainer<D>], extras: &mut [E], work: F) -> Result<Vec<T>>
where
    D: Device + Send,
    D::Buffer: Send,
    E: Send,
    T: Send,
    F: Fn(usize, &mut Trainer<D>, &mut E) -> Result<T> + Sync,
{
    let results: Vec<Result<T>> = thread::scope(|scope| {
        let work = &work;
        let handles: Vec<_> = trainers
            .iter_mut()
            .zip(extras.iter_mut())
            .enumerate()
            .map(|(i, (trainer, extra))| scope.spawn(move || work(i, trainer, extra)))
            .collect();
        handles
            .into_iter()
            .enumerate()
            .map(|(i, h)| {
                h.join().unwrap_or_else(|_| {
                    Err(Error::invalid(format!("the GPU step: the thread of device {i} panicked")))
                })
            })
            .collect()
    });
    results.into_iter().collect()
}

impl<D: Device + Send> Replicas<D>
where
    D::Buffer: Send,
{
    /// Puts the model on every device of `devices`, each with room for its share of a batch of
    /// `batch` sequences of `seq` tokens: `batch / devices.len()` sequences. A single device
    /// takes the whole batch.
    ///
    /// # Errors
    ///
    /// Returns an error if there are no devices or more than [`MAX_DEVICES`], the batch does
    /// not divide among them, or `Trainer::new` refuses.
    pub fn new(
        devices: Vec<D>,
        config: &ModelConfig,
        hyper: Hyper,
        batch: usize,
        seq: usize,
        weights: &[Weights<'_>],
    ) -> Result<Replicas<D>> {
        let n = devices.len();
        if n == 0 || n > MAX_DEVICES {
            return Err(Error::invalid(format!(
                "the GPU step: {n} devices, not from 1 to {MAX_DEVICES}"
            )));
        }
        if !divides(batch, n) {
            return Err(Error::invalid(format!(
                "the GPU step: a batch of {batch} sequences does not divide among {n} devices"
            )));
        }
        let trainers = devices
            .into_iter()
            .map(|dev| Trainer::new(dev, config, hyper, batch / n, seq, weights))
            .collect::<Result<Vec<_>>>()?;
        Ok(Replicas { trainers, grads: vec![Vec::new(); n], batch, seq })
    }

    /// The number of devices.
    pub fn len(&self) -> usize {
        self.trainers.len()
    }

    /// Whether there are no devices (there never are: `new` refuses that).
    pub fn is_empty(&self) -> bool {
        self.trainers.is_empty()
    }

    /// One device's trainer, to look at its weights.
    ///
    /// # Panics
    ///
    /// Panics if `i` is not below [`Replicas::len`].
    pub fn replica(&mut self, i: usize) -> &mut Trainer<D> {
        &mut self.trainers[i]
    }

    /// The number of optimiser steps taken (the same on every device).
    pub fn step_count(&self) -> u64 {
        self.trainers[0].step_count()
    }

    /// The tokens of a batch, cut into the devices' shares.
    fn shares<'a>(
        &self,
        inputs: &'a [usize],
        targets: &'a [usize],
    ) -> Result<Vec<(&'a [usize], &'a [usize])>> {
        let n = self.batch * self.seq;
        if inputs.len() != n || targets.len() != n {
            return Err(Error::invalid(format!(
                "the GPU step: a batch is {n} tokens ({} x {}), not {} inputs and {} targets",
                self.batch,
                self.seq,
                inputs.len(),
                targets.len()
            )));
        }
        let per = n / self.trainers.len();
        Ok(inputs.chunks(per).zip(targets.chunks(per)).collect())
    }

    /// The mean cross-entropy of the model on a batch, with nothing changed: each device takes
    /// its share and the shares' losses are averaged.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has the wrong size or a token the model does not have, or
    /// a device fails.
    pub fn loss(&mut self, inputs: &[usize], targets: &[usize]) -> Result<f32> {
        if self.trainers.len() == 1 {
            return self.trainers[0].loss(inputs, targets);
        }
        let shares = self.shares(inputs, targets)?;
        let mut none = vec![(); self.trainers.len()];
        let losses = on_each(&mut self.trainers, &mut none, |i, trainer, _| {
            trainer.loss(shares[i].0, shares[i].1)
        })?;
        Ok(mean(&losses))
    }

    /// One training step on a batch with learning rate `lr`, on every device. If the loss or
    /// the norm of the gradient is not a number, or a device fails, an error says so; a failure
    /// before the weights are updated leaves every device as it was.
    ///
    /// # Errors
    ///
    /// Returns an error if the batch has the wrong size or a token the model does not have, the
    /// learning rate is not allowed, the loss or the norm is not finite, a device fails, or the
    /// devices disagree on the norm (they cannot, unless a device computes differently from the
    /// others, and the run should end).
    pub fn step(&mut self, inputs: &[usize], targets: &[usize], lr: f32) -> Result<Report> {
        if self.trainers.len() == 1 {
            return self.trainers[0].step(inputs, targets, lr);
        }
        if !(lr.is_finite() && lr >= 0.0) {
            return Err(Error::invalid(format!(
                "the GPU step: the learning rate {lr} is not allowed"
            )));
        }
        let shares = self.shares(inputs, targets)?;
        let losses = on_each(&mut self.trainers, &mut self.grads, |i, trainer, grads| {
            let loss = trainer.forward_backward(shares[i].0, shares[i].1)?;
            trainer.download_gradients(grads)?;
            Ok(loss)
        })?;
        let sumsq = average(&mut self.grads);
        let mean_grads = &self.grads[0];
        let mut none = vec![(); self.trainers.len()];
        let norms = on_each(&mut self.trainers, &mut none, |_, trainer, _| {
            trainer.apply_gradients(mean_grads, sumsq, lr)
        })?;
        if norms.iter().any(|n| n.to_bits() != norms[0].to_bits()) {
            return Err(Error::invalid(format!(
                "the GPU step: the devices disagree on the norm of the gradient: {norms:?}"
            )));
        }
        Ok(Report { loss: mean(&losses), grad_norm: norms[0] })
    }

    /// Every weight of the first device, copied back to the host, in the model's order (the
    /// others have the same).
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    pub fn parameters(&mut self) -> Result<NamedWeights> {
        self.trainers[0].parameters()
    }

    /// The optimiser's moments of the first device, in the model's order.
    ///
    /// # Errors
    ///
    /// Returns an error if the device fails.
    #[allow(clippy::type_complexity)]
    pub fn moments(&mut self) -> Result<Vec<(String, Vec<f32>, Vec<f32>)>> {
        self.trainers[0].moments()
    }

    /// Puts a saved run on every device (see `Trainer::restore`). The first device checks it;
    /// the others are given what it accepted.
    ///
    /// # Errors
    ///
    /// Returns an error if `Trainer::restore` refuses or a device fails.
    pub fn restore(&mut self, saved: &SavedRun<'_>) -> Result<()> {
        for trainer in &mut self.trainers {
            trainer.restore(saved)?;
        }
        Ok(())
    }
}

/// The mean of the shares' losses, taken in `f64`.
fn mean(values: &[f32]) -> f32 {
    (values.iter().map(|&v| f64::from(v)).sum::<f64>() / values.len() as f64) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_average_is_the_mean_of_the_replicas_and_the_sum_of_its_squares() {
        // Two parameters (of 3 and 1 numbers) on two replicas.
        let mut grads =
            vec![vec![vec![1.0, -2.0, 0.5], vec![4.0]], vec![vec![3.0, 2.0, 0.5], vec![-2.0]]];
        let sumsq = average(&mut grads);
        assert_eq!(grads[0], vec![vec![2.0, 0.0, 0.5], vec![1.0]]);
        // The other replica's arrays are left as they were.
        assert_eq!(grads[1], vec![vec![3.0, 2.0, 0.5], vec![-2.0]]);
        assert_eq!(sumsq, 4.0 + 0.0 + 0.25 + 1.0);
    }

    #[test]
    fn three_replicas_are_divided_by_three_and_one_is_left_alone() {
        let mut grads = vec![vec![vec![1.0f32]], vec![vec![2.0]], vec![vec![6.0]]];
        let sumsq = average(&mut grads);
        assert_eq!(grads[0][0][0], 3.0);
        assert_eq!(sumsq, 9.0);
        let mut one = vec![vec![vec![0.5f32, -1.5]]];
        assert_eq!(average(&mut one), 0.25 + 2.25);
        assert_eq!(one[0][0], vec![0.5, -1.5]);
    }

    #[test]
    fn the_sum_of_squares_is_taken_in_f64_and_a_non_number_stays_one() {
        // 1e-4 squared is far below what f32 adds to 1.0, and f64 keeps it.
        let mut grads = vec![vec![vec![1.0f32, 1e-4]]];
        let sumsq = average(&mut grads);
        assert!(sumsq > 1.0 && (sumsq - 1.0 - 1e-8).abs() < 1e-12, "{sumsq}");
        let mut bad = vec![vec![vec![1.0f32, f32::NAN]], vec![vec![1.0, 0.0]]];
        assert!(average(&mut bad).is_nan());
    }

    #[test]
    fn a_batch_divides_among_devices_when_each_takes_whole_sequences() {
        assert!(divides(8, 1) && divides(8, 2) && divides(8, 4) && divides(8, 8) && divides(6, 3));
        assert!(!divides(8, 3) && !divides(7, 2) && !divides(1, 2) && !divides(8, 0));
        assert!(divides(0, 5));
    }

    #[test]
    fn the_mean_loss_is_taken_in_f64() {
        assert_eq!(mean(&[2.0]), 2.0);
        assert_eq!(mean(&[1.0, 2.0, 6.0]), 3.0);
        assert!((mean(&[8.35468, 8.35468]) - 8.35468).abs() < 1e-6);
    }
}
