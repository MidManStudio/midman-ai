// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "codebook.rs"
// ============================================================================
//! The Lloyd-Max codebook for a coordinate of a random unit vector.

use midman_foundation::{Error, Result};

/// The number of points the density is cut into for the integrals, over the range that holds
/// all of its mass that can be seen (8 standard deviations, at most the whole of [-1, 1]).
const GRID: usize = 20_000;
/// The most Lloyd iterations.
const MAX_ITERATIONS: usize = 1000;

/// The best `2^bits` values to round to for one coordinate of a random point on the unit
/// sphere of dimension `dim`, whose density on [-1, 1] is proportional to
/// `(1 - x^2)^((dim - 3) / 2)`, found by Lloyd's algorithm. For a large `dim` that is a
/// Gaussian with variance `1 / dim`.
#[derive(Debug, Clone, PartialEq)]
pub struct Codebook {
    bits: u32,
    dim: usize,
    centroids: Vec<f32>,
    boundaries: Vec<f32>,
    distortion: f64,
}

impl Codebook {
    /// Computes the codebook. It is the same every time.
    ///
    /// # Errors
    ///
    /// Returns an error for `bits` outside 1 to 8 or `dim` outside 4 to 65,536.
    pub fn lloyd_max(bits: u32, dim: usize) -> Result<Codebook> {
        if !(1..=8).contains(&bits) {
            return Err(Error::invalid(format!("bits must be from 1 to 8, not {bits}")));
        }
        if !(4..=65_536).contains(&dim) {
            return Err(Error::invalid(format!("dim must be from 4 to 65536, not {dim}")));
        }
        let k = 1usize << bits;
        let exponent = (dim as f64 - 3.0) / 2.0;
        let sigma = 1.0 / (dim as f64).sqrt();
        let reach = (8.0 * sigma).min(1.0);
        let step = 2.0 * reach / GRID as f64;
        let mut points = Vec::with_capacity(GRID);
        let mut weights = Vec::with_capacity(GRID);
        for i in 0..GRID {
            let x = -reach + (i as f64 + 0.5) * step;
            points.push(x);
            weights.push((exponent * (1.0 - x * x).ln()).exp());
        }
        let total: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= total;
        }
        // Start with the points that cut the probability into 2^bits equal parts, at their
        // middles.
        let mut centroids = Vec::with_capacity(k);
        let (mut cumulative, mut next) = (0.0, 0usize);
        for (x, w) in points.iter().zip(&weights) {
            cumulative += w;
            while next < k && cumulative >= (next as f64 + 0.5) / k as f64 {
                centroids.push(*x);
                next += 1;
            }
        }
        while centroids.len() < k {
            centroids.push(reach);
        }
        for _ in 0..MAX_ITERATIONS {
            let boundaries: Vec<f64> = centroids.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();
            let mut sum_w = vec![0.0f64; k];
            let mut sum_wx = vec![0.0f64; k];
            let mut cell = 0usize;
            for (x, w) in points.iter().zip(&weights) {
                while cell < k - 1 && *x > boundaries[cell] {
                    cell += 1;
                }
                sum_w[cell] += w;
                sum_wx[cell] += w * x;
            }
            let mut moved = 0.0f64;
            let mut updated: Vec<f64> = (0..k)
                .map(|j| if sum_w[j] > 0.0 { sum_wx[j] / sum_w[j] } else { centroids[j] })
                .collect();
            // The density is symmetric, so the codebook is.
            for j in 0..k / 2 {
                let mean = (updated[k - 1 - j] - updated[j]) / 2.0;
                updated[j] = -mean;
                updated[k - 1 - j] = mean;
            }
            for (old, new) in centroids.iter().zip(&updated) {
                moved = moved.max((old - new).abs());
            }
            centroids = updated;
            if moved < 1e-7 * sigma {
                break;
            }
        }
        let boundaries: Vec<f64> = centroids.windows(2).map(|p| (p[0] + p[1]) / 2.0).collect();
        let mut error = 0.0f64;
        let mut cell = 0usize;
        for (x, w) in points.iter().zip(&weights) {
            while cell < k - 1 && *x > boundaries[cell] {
                cell += 1;
            }
            let d = x - centroids[cell];
            error += w * d * d;
        }
        Ok(Codebook {
            bits,
            dim,
            centroids: centroids.iter().map(|&c| c as f32).collect(),
            boundaries: boundaries.iter().map(|&b| b as f32).collect(),
            distortion: error * dim as f64,
        })
    }

    /// The number of bits for a code.
    pub fn bits(&self) -> u32 {
        self.bits
    }

    /// The dimension of the vectors this is made for.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// The values, from the smallest, in the units of a coordinate of a unit vector.
    pub fn centroids(&self) -> &[f32] {
        &self.centroids
    }

    /// The expected squared error of a random unit vector rounded coordinate by coordinate:
    /// the sum over the `dim` coordinates of the mean squared error of one.
    pub fn distortion(&self) -> f64 {
        self.distortion
    }

    /// The code of the value nearest to `x`.
    pub fn index(&self, x: f32) -> u8 {
        self.boundaries.partition_point(|&b| b < x) as u8
    }

    /// The value of a code.
    pub fn value(&self, code: u8) -> f32 {
        self.centroids[code as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Lloyd-Max values of a standard Gaussian for 1 and 2 bits (known to four places),
    /// and the mean squared error of 1 to 4 bits.
    const GAUSS_1: [f64; 1] = [0.7979];
    const GAUSS_2: [f64; 2] = [0.4528, 1.5104];
    const GAUSS_MSE: [f64; 4] = [0.3634, 0.1175, 0.03454, 0.009497];

    #[test]
    fn for_a_large_dimension_the_codebook_is_the_gaussian_one() {
        let dim = 4096;
        let scale = (dim as f64).sqrt();
        let one = Codebook::lloyd_max(1, dim).unwrap();
        assert!((f64::from(one.centroids()[1]) * scale - GAUSS_1[0]).abs() < 0.01 * GAUSS_1[0]);
        let two = Codebook::lloyd_max(2, dim).unwrap();
        let c: Vec<f64> = two.centroids().iter().map(|&v| f64::from(v) * scale).collect();
        assert!((c[2] - GAUSS_2[0]).abs() < 0.01 * GAUSS_2[0], "{c:?}");
        assert!((c[3] - GAUSS_2[1]).abs() < 0.01 * GAUSS_2[1], "{c:?}");
        for (bits, wanted) in (1u32..=4).zip(GAUSS_MSE) {
            let d = Codebook::lloyd_max(bits, dim).unwrap().distortion();
            assert!((d - wanted).abs() < 0.015 * wanted, "{bits} bits: {d} against {wanted}");
        }
    }

    #[test]
    fn a_codebook_is_sorted_symmetric_and_the_right_size() {
        for bits in 1..=8 {
            let cb = Codebook::lloyd_max(bits, 64).unwrap();
            let c = cb.centroids();
            assert_eq!(c.len(), 1 << bits);
            assert!(c.windows(2).all(|p| p[0] < p[1]), "{bits}");
            for j in 0..c.len() / 2 {
                assert!((c[j] + c[c.len() - 1 - j]).abs() < 1e-6, "{bits}");
            }
            assert!(c[0] > -1.0 && c[c.len() - 1] < 1.0);
            assert_eq!((cb.bits(), cb.dim()), (bits, 64));
        }
    }

    #[test]
    fn more_bits_means_less_distortion_and_it_is_the_same_every_time() {
        let d: Vec<f64> =
            (1..=8).map(|b| Codebook::lloyd_max(b, 128).unwrap().distortion()).collect();
        assert!(d.windows(2).all(|p| p[1] < p[0] * 0.5), "{d:?}");
        assert_eq!(Codebook::lloyd_max(3, 64).unwrap(), Codebook::lloyd_max(3, 64).unwrap());
        // The dimension matters a little: a small one has lighter tails than a Gaussian.
        let small = Codebook::lloyd_max(4, 8).unwrap().distortion();
        let large = Codebook::lloyd_max(4, 4096).unwrap().distortion();
        assert!(small < large && small > 0.5 * large, "{small} {large}");
    }

    #[test]
    fn a_value_goes_to_the_nearest_centroid() {
        let cb = Codebook::lloyd_max(3, 64).unwrap();
        for (code, &c) in cb.centroids().iter().enumerate() {
            assert_eq!(cb.index(c), code as u8);
            assert_eq!(cb.value(code as u8), c);
        }
        let c = cb.centroids();
        for j in 0..c.len() - 1 {
            let middle = (c[j] + c[j + 1]) / 2.0;
            assert_eq!(cb.index(middle - 1e-4), j as u8);
            assert_eq!(cb.index(middle + 1e-4), j as u8 + 1);
        }
        assert_eq!(cb.index(-5.0), 0);
        assert_eq!(cb.index(5.0), 7);
    }

    #[test]
    fn bits_and_dimensions_that_cannot_work_are_refused() {
        for (bits, dim) in [(0, 64), (9, 64), (4, 3), (4, 65_537)] {
            assert!(Codebook::lloyd_max(bits, dim).is_err(), "{bits} {dim}");
        }
        assert!(Codebook::lloyd_max(1, 4).is_ok() && Codebook::lloyd_max(8, 65_536).is_ok());
    }

    #[test]
    fn in_small_dimensions_the_density_is_known_exactly_and_so_is_the_one_bit_codebook() {
        // The coordinate of a random point on the sphere of dimension 4 has the semicircle
        // density, whose mean absolute value is 4 / (3 pi); in dimension 5 the density is
        // proportional to 1 - x^2, whose mean absolute value is 3 / 8.
        let four = Codebook::lloyd_max(1, 4).unwrap();
        assert!(
            (f64::from(four.centroids()[1]) - 4.0 / (3.0 * std::f64::consts::PI)).abs() < 1e-3,
            "{:?}",
            four.centroids()
        );
        let five = Codebook::lloyd_max(1, 5).unwrap();
        assert!((f64::from(five.centroids()[1]) - 0.375).abs() < 1e-3, "{:?}", five.centroids());
        // And the mean squared error of one bit is 1 - E|x|^2 per coordinate: 1/d - (E|x|)^2.
        let expected = 4.0 * (0.25 - (4.0 / (3.0 * std::f64::consts::PI)).powi(2));
        assert!(
            (four.distortion() - expected).abs() < 2e-3,
            "{} against {expected}",
            four.distortion()
        );
    }
}
