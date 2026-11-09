// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-inference.md, section "rope.rs"
// ============================================================================
//! Rotary position embeddings for one vector at a time, with a start position.

use midman_foundation::{Error, Result};

/// The rotation angles for every position up to a maximum length: the same numbers as
/// `midman_nn::RotaryTables`, which the training code uses.
#[derive(Debug, Clone)]
pub struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
    max_seq_len: usize,
}

impl Rope {
    /// Builds the tables, computing the angles in `f64` and storing them as `f32`, the way
    /// `RotaryTables::new` does. Position `p` and frequency index `i` use the angle
    /// `p * theta^(-i / half)`.
    ///
    /// # Errors
    ///
    /// Returns an error if `head_dim` is 0 or odd, `max_seq_len` is 0, or `theta` is not
    /// positive and finite.
    pub fn new(head_dim: usize, max_seq_len: usize, theta: f32) -> Result<Rope> {
        let half = head_dim / 2;
        if head_dim == 0 || half * 2 != head_dim {
            return Err(Error::invalid(format!(
                "rope: head_dim must be even and positive, got {head_dim}"
            )));
        }
        if max_seq_len == 0 {
            return Err(Error::invalid("rope: max_seq_len must be at least 1"));
        }
        if !(theta.is_finite() && theta > 0.0) {
            return Err(Error::invalid(format!(
                "rope: theta must be positive and finite, got {theta}"
            )));
        }
        let mut cos = Vec::with_capacity(max_seq_len * half);
        let mut sin = Vec::with_capacity(max_seq_len * half);
        for pos in 0..max_seq_len {
            for i in 0..half {
                let frequency = f64::from(theta).powf(-(i as f64) / half as f64);
                let angle = pos as f64 * frequency;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Ok(Rope { cos, sin, half, max_seq_len })
    }

    /// The longest sequence the tables cover.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// The cosines, `[max_seq_len, head_dim / 2]` row-major.
    pub fn cos(&self) -> &[f32] {
        &self.cos
    }

    /// The sines, `[max_seq_len, head_dim / 2]` row-major.
    pub fn sin(&self) -> &[f32] {
        &self.sin
    }

    /// Rotates one head vector `x` (of `head_dim` values) as if it sat at position `pos`.
    /// The layout is "rotate half": the pairs are `(x[i], x[i + half])`.
    ///
    /// # Panics
    ///
    /// Panics if `x` does not have `head_dim` values or `pos` is not below `max_seq_len`;
    /// the engine checks both before it calls this.
    pub fn rotate(&self, x: &mut [f32], pos: usize) {
        assert_eq!(x.len(), self.half * 2, "rope: wrong head size");
        assert!(pos < self.max_seq_len, "rope: position {pos} is past the tables");
        let cos = &self.cos[pos * self.half..(pos + 1) * self.half];
        let sin = &self.sin[pos * self.half..(pos + 1) * self.half];
        let (first, second) = x.split_at_mut(self.half);
        for (((a, b), &c), &s) in first.iter_mut().zip(second.iter_mut()).zip(cos).zip(sin) {
            let (x1, x2) = (*a, *b);
            *a = x1 * c - x2 * s;
            *b = x2 * c + x1 * s;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;
    use midman_nn::RotaryTables;
    use midman_tensor::Tensor;

    #[test]
    fn the_tables_are_the_bits_of_the_training_tables() {
        for (head_dim, len, theta) in [(8, 33, 10_000.0), (2, 5, 500_000.0), (64, 128, 10_000.0)] {
            let ours = Rope::new(head_dim, len, theta).unwrap();
            let theirs = RotaryTables::new(head_dim, len, theta).unwrap();
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(ours.cos()), bits(theirs.cos().data()), "cos {head_dim} {len}");
            assert_eq!(bits(ours.sin()), bits(theirs.sin().data()), "sin {head_dim} {len}");
        }
    }

    #[test]
    fn rotating_at_each_position_matches_the_training_rotation() {
        let (head_dim, len) = (8, 6);
        let ours = Rope::new(head_dim, len, 10_000.0).unwrap();
        let theirs = RotaryTables::new(head_dim, len, 10_000.0).unwrap();
        let mut rng = Rng::seed_from_u64(9);
        let data: Vec<f32> = (0..len * head_dim).map(|_| rng.uniform(-2.0, 2.0)).collect();
        let x = Tensor::from_vec(data.clone(), &[1, 1, len, head_dim]).unwrap();
        let expected = theirs.apply(&x).unwrap();
        let mut got = data;
        for (pos, row) in got.chunks_exact_mut(head_dim).enumerate() {
            ours.rotate(row, pos);
        }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(expected.data()));
    }

    #[test]
    fn position_zero_changes_nothing_and_length_is_kept() {
        let rope = Rope::new(4, 10, 10_000.0).unwrap();
        let mut v = [1.0, -2.0, 3.0, 0.5];
        rope.rotate(&mut v, 0);
        assert_eq!(v, [1.0, -2.0, 3.0, 0.5]);
        let before: f32 = v.iter().map(|x| x * x).sum();
        rope.rotate(&mut v, 7);
        let after: f32 = v.iter().map(|x| x * x).sum();
        assert!((before - after).abs() < 1e-5);
        assert_ne!(v, [1.0, -2.0, 3.0, 0.5]);
    }

    #[test]
    fn a_dot_product_depends_only_on_the_distance() {
        let rope = Rope::new(8, 32, 10_000.0).unwrap();
        let mut rng = Rng::seed_from_u64(5);
        let q: Vec<f32> = (0..8).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let k: Vec<f32> = (0..8).map(|_| rng.uniform(-1.0, 1.0)).collect();
        let score = |pq: usize, pk: usize| {
            let (mut a, mut b) = (q.clone(), k.clone());
            rope.rotate(&mut a, pq);
            rope.rotate(&mut b, pk);
            a.iter().zip(&b).map(|(x, y)| x * y).sum::<f32>()
        };
        assert!((score(10, 7) - score(20, 17)).abs() < 1e-4);
        assert!((score(3, 3) - score(15, 15)).abs() < 1e-4);
        assert!((score(10, 7) - score(10, 8)).abs() > 1e-4);
    }

    #[test]
    fn bad_arguments_are_refused() {
        assert!(Rope::new(0, 4, 10_000.0).is_err());
        assert!(Rope::new(3, 4, 10_000.0).is_err());
        assert!(Rope::new(4, 0, 10_000.0).is_err());
        assert!(Rope::new(4, 4, 0.0).is_err());
        assert!(Rope::new(4, 4, f32::NAN).is_err());
        assert!(Rope::new(4, 4, f32::INFINITY).is_err());
    }

    #[test]
    #[should_panic(expected = "past the tables")]
    fn a_position_past_the_tables_panics() {
        Rope::new(4, 4, 10_000.0).unwrap().rotate(&mut [0.0; 4], 4);
    }
}
