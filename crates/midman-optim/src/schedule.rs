// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-optim.md, section "schedule.rs"
// ============================================================================
//! Learning-rate schedule: linear warmup, then cosine decay.

use midman_foundation::{Error, Result};

/// Linear warmup to `max_lr`, then cosine decay to `min_lr`, then constant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmupCosine {
    max_lr: f32,
    min_lr: f32,
    warmup_steps: u64,
    total_steps: u64,
}

impl WarmupCosine {
    /// Creates a schedule. `warmup_steps` may be 0.
    ///
    /// # Errors
    ///
    /// Returns an error unless `0 <= min_lr <= max_lr`, `max_lr` is positive and
    /// finite, and `warmup_steps < total_steps`.
    pub fn new(
        max_lr: f32,
        min_lr: f32,
        warmup_steps: u64,
        total_steps: u64,
    ) -> Result<WarmupCosine> {
        if !(max_lr.is_finite() && max_lr > 0.0) {
            return Err(Error::invalid(format!(
                "schedule: max_lr must be positive and finite, got {max_lr}"
            )));
        }
        if !(min_lr.is_finite() && min_lr >= 0.0 && min_lr <= max_lr) {
            return Err(Error::invalid(format!(
                "schedule: min_lr must be in [0, max_lr = {max_lr}], got {min_lr}"
            )));
        }
        if warmup_steps >= total_steps {
            return Err(Error::invalid(format!(
                "schedule: warmup_steps {warmup_steps} must be below total_steps {total_steps}"
            )));
        }
        Ok(WarmupCosine { max_lr, min_lr, warmup_steps, total_steps })
    }

    /// The learning rate for the optimizer step with zero-based index `step`.
    ///
    /// During warmup it is `max_lr * (step + 1) / warmup_steps`, so the first
    /// step already moves. It equals `max_lr` at step `warmup_steps` and decays
    /// along half a cosine to `min_lr` at step `total_steps`, then stays there.
    pub fn lr(&self, step: u64) -> f32 {
        let (max_lr, min_lr) = (f64::from(self.max_lr), f64::from(self.min_lr));
        if step < self.warmup_steps {
            return (max_lr * (step + 1) as f64 / self.warmup_steps as f64) as f32;
        }
        if step >= self.total_steps {
            return self.min_lr;
        }
        let progress =
            (step - self.warmup_steps) as f64 / (self.total_steps - self.warmup_steps) as f64;
        (min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())) as f32
    }

    /// The step at which the schedule reaches `min_lr` and stays.
    pub fn total_steps(&self) -> u64 {
        self.total_steps
    }
}

/// A straight-line decay of the learning rate, for finishing a run that has stopped.
///
/// The rate is `from_lr` up to step `start`, falls along a straight line to `to_lr` at step
/// `start + steps`, and stays there. It is a function of the step alone, so a run that is
/// stopped and continued in the middle of the decay follows the same line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LinearAnneal {
    start: u64,
    steps: u64,
    from_lr: f32,
    to_lr: f32,
}

impl LinearAnneal {
    /// Creates a decay over `steps` steps beginning at step `start`.
    ///
    /// # Errors
    ///
    /// Returns an error unless `steps` is above zero, `start + steps` fits in a `u64`, and
    /// `0 <= to_lr <= from_lr` with both finite (a decay never rises).
    pub fn new(start: u64, steps: u64, from_lr: f32, to_lr: f32) -> Result<LinearAnneal> {
        if steps == 0 {
            return Err(Error::invalid("anneal: steps must be above zero".to_string()));
        }
        if start.checked_add(steps).is_none() {
            return Err(Error::invalid(format!(
                "anneal: start {start} and steps {steps} are too large together"
            )));
        }
        if !(from_lr.is_finite() && to_lr.is_finite() && to_lr >= 0.0 && to_lr <= from_lr) {
            return Err(Error::invalid(format!(
                "anneal: the rate must fall from a finite from_lr to a to_lr in [0, from_lr], \
                 got {from_lr} to {to_lr}"
            )));
        }
        Ok(LinearAnneal { start, steps, from_lr, to_lr })
    }

    /// The learning rate for the optimizer step with zero-based index `step`: `from_lr` up to
    /// `start`, `to_lr` from `start + steps` on, and the straight line between them.
    pub fn lr(&self, step: u64) -> f32 {
        if step <= self.start {
            return self.from_lr;
        }
        if step >= self.end_step() {
            return self.to_lr;
        }
        let (from, to) = (f64::from(self.from_lr), f64::from(self.to_lr));
        let progress = (step - self.start) as f64 / self.steps as f64;
        (from + (to - from) * progress) as f32
    }

    /// The step the decay begins at.
    pub fn start(&self) -> u64 {
        self.start
    }

    /// The number of steps the decay takes.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// The step at which the rate reaches `to_lr`: `start + steps`.
    pub fn end_step(&self) -> u64 {
        self.start + self.steps
    }

    /// The rate the decay begins at.
    pub fn from_lr(&self) -> f32 {
        self.from_lr
    }

    /// The rate the decay ends at.
    pub fn to_lr(&self) -> f32 {
        self.to_lr
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schedule() -> WarmupCosine {
        WarmupCosine::new(1e-3, 1e-4, 4, 14).unwrap()
    }

    #[test]
    fn values_match_an_independent_calculation() {
        // Computed separately in Python (float64).
        let s = schedule();
        let expected = [
            (0, 2.5e-4),
            (1, 5.0e-4),
            (3, 1.0e-3),
            (4, 1.0e-3),
            (5, 9.779_75e-4),
            (9, 5.5e-4),
            (13, 1.220_25e-4),
            (14, 1.0e-4),
            (100, 1.0e-4),
        ];
        for (step, want) in expected {
            let got = s.lr(step);
            assert!((got - want).abs() < 1e-8, "step {step}: {got} vs {want}");
        }
    }

    #[test]
    fn warmup_rises_and_decay_never_rises() {
        let s = schedule();
        for step in 0..3 {
            assert!(s.lr(step) < s.lr(step + 1));
        }
        for step in 4..20 {
            assert!(s.lr(step + 1) <= s.lr(step) + 1e-12, "step {step}");
        }
    }

    #[test]
    fn no_warmup_starts_at_the_peak() {
        let s = WarmupCosine::new(0.5, 0.0, 0, 10).unwrap();
        assert_eq!(s.lr(0), 0.5);
        assert_eq!(s.lr(10), 0.0);
        assert_eq!(s.total_steps(), 10);
    }

    #[test]
    fn bad_arguments_are_errors() {
        assert!(WarmupCosine::new(0.0, 0.0, 0, 10).is_err());
        assert!(WarmupCosine::new(f32::NAN, 0.0, 0, 10).is_err());
        assert!(WarmupCosine::new(1.0, -0.1, 0, 10).is_err());
        assert!(WarmupCosine::new(1.0, 2.0, 0, 10).is_err());
        assert!(WarmupCosine::new(1.0, 0.0, 10, 10).is_err());
        assert!(WarmupCosine::new(1.0, 0.0, 11, 10).is_err());
        assert!(WarmupCosine::new(1.0, 0.0, 0, 0).is_err());
    }

    fn anneal() -> LinearAnneal {
        LinearAnneal::new(100, 40, 1e-3, 1e-4).unwrap()
    }

    #[test]
    fn the_anneal_is_flat_before_it_starts_and_after_it_ends() {
        let a = anneal();
        assert_eq!(a.lr(0), 1e-3);
        assert_eq!(a.lr(99), 1e-3);
        assert_eq!(a.lr(100), 1e-3);
        assert_eq!(a.lr(140), 1e-4);
        assert_eq!(a.lr(141), 1e-4);
        assert_eq!(a.lr(u64::MAX), 1e-4);
        assert_eq!((a.start(), a.steps(), a.end_step()), (100, 40, 140));
        assert_eq!((a.from_lr(), a.to_lr()), (1e-3, 1e-4));
    }

    #[test]
    fn the_anneal_is_a_straight_line_between_the_two_rates() {
        let a = anneal();
        // Against a separate float64 calculation: from - (from - to) * k / steps.
        for k in [1u64, 10, 20, 30, 39] {
            let want = 1e-3_f64 - (1e-3_f64 - 1e-4_f64) * k as f64 / 40.0;
            let got = f64::from(a.lr(100 + k));
            assert!((got - want).abs() < 1e-9, "k {k}: {got} against {want}");
        }
        assert!((f64::from(a.lr(120)) - 5.5e-4).abs() < 1e-9);
    }

    #[test]
    fn the_anneal_never_rises() {
        let a = anneal();
        for step in 90..160 {
            assert!(a.lr(step + 1) <= a.lr(step), "step {step}");
        }
    }

    #[test]
    fn an_anneal_to_the_same_rate_is_allowed_and_flat() {
        let a = LinearAnneal::new(5, 10, 2e-4, 2e-4).unwrap();
        assert!((0..30).all(|step| a.lr(step) == 2e-4));
        let to_zero = LinearAnneal::new(0, 4, 1.0, 0.0).unwrap();
        assert_eq!(to_zero.lr(2), 0.5);
        assert_eq!(to_zero.lr(4), 0.0);
    }

    #[test]
    fn bad_anneals_are_errors() {
        assert!(LinearAnneal::new(0, 0, 1e-3, 1e-4).is_err());
        assert!(LinearAnneal::new(0, 10, 1e-4, 1e-3).is_err());
        assert!(LinearAnneal::new(0, 10, f32::NAN, 0.0).is_err());
        assert!(LinearAnneal::new(0, 10, f32::INFINITY, 0.0).is_err());
        assert!(LinearAnneal::new(0, 10, 1.0, f32::NAN).is_err());
        assert!(LinearAnneal::new(0, 10, 1.0, -0.1).is_err());
        assert!(LinearAnneal::new(u64::MAX, 1, 1.0, 0.0).is_err());
        assert!(LinearAnneal::new(u64::MAX - 1, 1, 1.0, 0.0).is_ok());
    }
}
