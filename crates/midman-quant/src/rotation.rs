// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "rotation.rs"
// ============================================================================
//! The random rotation: random signs and a fast Walsh-Hadamard transform, once or more.

use midman_foundation::{Error, Result, Rng};

/// The Walsh-Hadamard transform of `x` in place, scaled so that it keeps the length of a
/// vector and is its own inverse. The length of `x` must be a power of two.
pub fn fwht(x: &mut [f32]) {
    let n = x.len();
    debug_assert!(n.is_power_of_two());
    let mut half = 1;
    while half < n {
        for block in x.chunks_exact_mut(half * 2) {
            let (low, high) = block.split_at_mut(half);
            for (a, b) in low.iter_mut().zip(high.iter_mut()) {
                let (u, v) = (*a, *b);
                *a = u + v;
                *b = u - v;
            }
        }
        half *= 2;
    }
    let scale = 1.0 / (n as f32).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// An orthogonal map of vectors of one length: `rounds` times, multiply by random signs and
/// apply the Walsh-Hadamard transform. With no rounds it is the identity.
#[derive(Debug, Clone, PartialEq)]
pub struct Rotation {
    dim: usize,
    signs: Vec<Vec<f32>>,
}

impl Rotation {
    /// The rotation made from `seed`.
    ///
    /// # Errors
    ///
    /// Returns an error if `dim` is not a power of two from 2 to 2^20, or `rounds` is over 8.
    pub fn new(dim: usize, rounds: usize, seed: u64) -> Result<Rotation> {
        if !dim.is_power_of_two() || !(2..=1 << 20).contains(&dim) {
            return Err(Error::invalid(format!(
                "dim must be a power of two from 2 to 2^20, not {dim}"
            )));
        }
        if rounds > 8 {
            return Err(Error::invalid(format!("rounds must be at most 8, not {rounds}")));
        }
        let mut rng = Rng::seed_from_u64(seed);
        let signs = (0..rounds)
            .map(|_| (0..dim).map(|_| if rng.next_u64() >> 63 == 0 { 1.0 } else { -1.0 }).collect())
            .collect();
        Ok(Rotation { dim, signs })
    }

    /// The length of the vectors.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// How many rounds.
    pub fn rounds(&self) -> usize {
        self.signs.len()
    }

    /// Rotates `x` in place.
    pub fn apply(&self, x: &mut [f32]) {
        assert_eq!(x.len(), self.dim, "a rotation of {} was given {} values", self.dim, x.len());
        for signs in &self.signs {
            for (v, s) in x.iter_mut().zip(signs) {
                *v *= s;
            }
            fwht(x);
        }
    }

    /// Undoes [`Rotation::apply`], in place.
    pub fn invert(&self, y: &mut [f32]) {
        assert_eq!(y.len(), self.dim, "a rotation of {} was given {} values", self.dim, y.len());
        for signs in self.signs.iter().rev() {
            fwht(y);
            for (v, s) in y.iter_mut().zip(signs) {
                *v *= s;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random_vector(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal()).collect()
    }

    fn norm(x: &[f32]) -> f64 {
        x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()
    }

    #[test]
    fn the_transform_is_the_hadamard_matrix_over_the_square_root_of_n() {
        let mut x = [1.0f32, 2.0, 3.0, 4.0];
        fwht(&mut x);
        assert_eq!(x, [5.0, -1.0, -2.0, 0.0]);
        let mut e = [0.0f32; 8];
        e[0] = 1.0;
        fwht(&mut e);
        let s = 1.0 / 8f32.sqrt();
        assert!(e.iter().all(|&v| (v - s).abs() < 1e-7), "{e:?}");
        let mut one = [3.0f32];
        fwht(&mut one);
        assert_eq!(one, [3.0]);
    }

    #[test]
    fn the_transform_is_its_own_inverse_and_keeps_the_length() {
        let mut rng = Rng::seed_from_u64(1);
        for n in [2usize, 4, 16, 64, 256, 1024] {
            let x = random_vector(&mut rng, n);
            let mut y = x.clone();
            fwht(&mut y);
            assert!((norm(&y) - norm(&x)).abs() < 1e-4 * norm(&x), "{n}");
            fwht(&mut y);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-4, "{n}");
            }
        }
    }

    #[test]
    fn a_rotation_is_orthogonal_and_inverted_by_invert() {
        let mut rng = Rng::seed_from_u64(2);
        for (dim, rounds) in [(2, 1), (8, 2), (64, 1), (64, 2), (64, 3), (512, 2)] {
            let r = Rotation::new(dim, rounds, 99).unwrap();
            assert_eq!((r.dim(), r.rounds()), (dim, rounds));
            let x = random_vector(&mut rng, dim);
            let mut y = x.clone();
            r.apply(&mut y);
            assert!((norm(&y) - norm(&x)).abs() < 1e-4 * norm(&x), "{dim} {rounds}");
            // Inner products are kept: that is what lets a product be taken in the rotated
            // space.
            let z = random_vector(&mut rng, dim);
            let mut w = z.clone();
            r.apply(&mut w);
            let before: f64 = x.iter().zip(&z).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            let after: f64 = y.iter().zip(&w).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
            assert!((before - after).abs() < 1e-3 * (1.0 + before.abs()), "{dim} {rounds}");
            r.invert(&mut y);
            for (a, b) in x.iter().zip(&y) {
                assert!((a - b).abs() < 1e-4, "{dim} {rounds}");
            }
        }
    }

    #[test]
    fn a_rotation_is_made_from_its_seed_and_no_rounds_is_the_identity() {
        let a = Rotation::new(64, 2, 5).unwrap();
        assert_eq!(a, Rotation::new(64, 2, 5).unwrap());
        assert_ne!(a, Rotation::new(64, 2, 6).unwrap());
        assert_ne!(a.signs[0], a.signs[1], "each round has signs of its own");
        let id = Rotation::new(16, 0, 1).unwrap();
        let mut x: Vec<f32> = (0..16).map(|i| i as f32).collect();
        let y = x.clone();
        id.apply(&mut x);
        assert_eq!(x, y);
        let plus = a.signs[0].iter().filter(|&&s| s > 0.0).count();
        assert!((20..=44).contains(&plus), "the signs are about half and half: {plus} of 64");
    }

    #[test]
    fn one_hot_vectors_are_spread_flat_by_one_round_and_more_rounds_mix_more() {
        let mut e = vec![0.0f32; 64];
        e[3] = 1.0;
        let one = Rotation::new(64, 1, 7).unwrap();
        let mut y = e.clone();
        one.apply(&mut y);
        assert!(
            y.iter().all(|v| (v.abs() - 0.125).abs() < 1e-6),
            "one round gives two values only"
        );
        let two = Rotation::new(64, 2, 7).unwrap();
        let mut z = e;
        two.apply(&mut z);
        let distinct: std::collections::BTreeSet<i64> =
            z.iter().map(|v| (v.abs() * 1e5) as i64).collect();
        assert!(distinct.len() > 3, "two rounds give more than two sizes: {}", distinct.len());
    }

    #[test]
    fn what_cannot_work_is_refused_and_a_wrong_length_panics() {
        for dim in [0usize, 1, 3, 6, 100, 1 << 21] {
            assert!(Rotation::new(dim, 1, 0).is_err(), "{dim}");
        }
        assert!(Rotation::new(64, 9, 0).is_err());
        assert!(Rotation::new(2, 8, 0).is_ok() && Rotation::new(1 << 20, 1, 0).is_ok());
        let r = Rotation::new(8, 1, 0).unwrap();
        assert!(std::panic::catch_unwind(|| r.apply(&mut [0.0; 4])).is_err());
        assert!(std::panic::catch_unwind(|| r.invert(&mut [0.0; 16])).is_err());
    }
}
