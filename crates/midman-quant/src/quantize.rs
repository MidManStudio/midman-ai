// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "quantize.rs"
// ============================================================================
//! Quantizing groups of weights and matrices of them, and the product on the packed form.

use crate::codebook::Codebook;
use crate::pack::{pack, packed_len, unpack};
use crate::rotation::Rotation;
use midman_foundation::{Error, Result};

/// How to quantize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Config {
    /// Bits for a code, from 1 to 8.
    pub bits: u32,
    /// How many weights are scaled, rotated and coded together: a power of two from 8 to 4096.
    pub group: usize,
    /// Rounds of the random rotation; 0 leaves the weights as they are.
    pub rounds: usize,
    /// The seed of the rotation.
    pub seed: u64,
}

impl Default for Config {
    fn default() -> Config {
        Config { bits: 4, group: 64, rounds: 2, seed: 0x6d69_646d_616e }
    }
}

/// A quantizer: a codebook and a rotation for one configuration.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantizer {
    config: Config,
    codebook: Codebook,
    rotation: Rotation,
}

impl Quantizer {
    /// Makes the quantizer: computes the codebook and the rotation.
    ///
    /// # Errors
    ///
    /// Returns an error if the bits, the group size or the rounds are not allowed.
    pub fn new(config: Config) -> Result<Quantizer> {
        if !config.group.is_power_of_two() || !(8..=4096).contains(&config.group) {
            return Err(Error::invalid(format!(
                "group must be a power of two from 8 to 4096, not {}",
                config.group
            )));
        }
        let codebook = Codebook::lloyd_max(config.bits, config.group)?;
        let rotation = Rotation::new(config.group, config.rounds, config.seed)?;
        Ok(Quantizer { config, codebook, rotation })
    }

    /// The configuration.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The codebook.
    pub fn codebook(&self) -> &Codebook {
        &self.codebook
    }

    /// Quantizes one group: writes a code for each weight to `codes` (a byte each, not
    /// packed) and returns the length of the group.
    ///
    /// # Panics
    ///
    /// Panics if `x` or `codes` is not as long as a group.
    pub fn quantize_group(&self, x: &[f32], codes: &mut [u8]) -> f32 {
        let group = self.config.group;
        assert_eq!((x.len(), codes.len()), (group, group), "a group has {group} weights");
        let norm = x.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt() as f32;
        let mut unit: Vec<f32> =
            if norm > 0.0 { x.iter().map(|&v| v / norm).collect() } else { vec![0.0; group] };
        self.rotation.apply(&mut unit);
        for (code, &v) in codes.iter_mut().zip(&unit) {
            *code = self.codebook.index(v);
        }
        norm
    }

    /// Makes the weights of a group from its length and codes.
    ///
    /// # Panics
    ///
    /// Panics if `codes` or `out` is not as long as a group.
    pub fn dequantize_group(&self, norm: f32, codes: &[u8], out: &mut [f32]) {
        let group = self.config.group;
        assert_eq!((codes.len(), out.len()), (group, group), "a group has {group} weights");
        for (v, &code) in out.iter_mut().zip(codes) {
            *v = self.codebook.value(code);
        }
        self.rotation.invert(out);
        for v in out.iter_mut() {
            *v *= norm;
        }
    }

    /// Quantizes a matrix of `rows` rows and `cols` columns (row-major), in groups along each
    /// row.
    ///
    /// # Errors
    ///
    /// Returns an error if the data is not `rows * cols` long, `cols` is not a multiple of the
    /// group size, or a weight is not finite.
    pub fn quantize_matrix(&self, rows: usize, cols: usize, data: &[f32]) -> Result<QuantMatrix> {
        let group = self.config.group;
        if data.len() != rows * cols {
            return Err(Error::invalid(format!(
                "{rows} x {cols} needs {} values, not {}",
                rows * cols,
                data.len()
            )));
        }
        if rows == 0 || cols == 0 || cols / group * group != cols {
            return Err(Error::invalid(format!(
                "{cols} columns are not a whole number of groups of {group}"
            )));
        }
        if let Some(at) = data.iter().position(|v| !v.is_finite()) {
            return Err(Error::invalid(format!("the weight at {at} is not finite")));
        }
        let per_row = cols / group;
        let mut norms = Vec::with_capacity(rows * per_row);
        let mut packed = Vec::with_capacity(rows * per_row * packed_len(group, self.config.bits));
        let mut codes = vec![0u8; group];
        for chunk in data.chunks_exact(group) {
            norms.push(self.quantize_group(chunk, &mut codes));
            packed.extend(pack(&codes, self.config.bits));
        }
        Ok(QuantMatrix { rows, cols, norms, packed, quantizer: self.clone() })
    }
}

/// A matrix of weights, quantized in groups along its rows: one length (f32) and one packed
/// run of codes for each group.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantMatrix {
    rows: usize,
    cols: usize,
    norms: Vec<f32>,
    packed: Vec<u8>,
    quantizer: Quantizer,
}

impl QuantMatrix {
    /// The number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The quantizer that made it, which is also what reads it.
    pub fn quantizer(&self) -> &Quantizer {
        &self.quantizer
    }

    /// The lengths of the groups, row by row.
    pub fn norms(&self) -> &[f32] {
        &self.norms
    }

    /// The packed codes, group by group.
    pub fn packed(&self) -> &[u8] {
        &self.packed
    }

    /// The bytes the matrix takes: the packed codes and the lengths.
    pub fn storage_bytes(&self) -> usize {
        self.packed.len() + self.norms.len() * 4
    }

    /// The bits a weight takes on average, lengths included.
    pub fn bits_per_weight(&self) -> f64 {
        (self.storage_bytes() * 8) as f64 / (self.rows * self.cols) as f64
    }

    fn group_codes(&self, index: usize, codes: &mut [u8]) {
        let bytes = packed_len(self.quantizer.config.group, self.quantizer.config.bits);
        unpack(&self.packed[index * bytes..(index + 1) * bytes], self.quantizer.config.bits, codes);
    }

    /// The weights, as f32 again.
    pub fn to_f32(&self) -> Vec<f32> {
        let group = self.quantizer.config.group;
        let mut out = vec![0.0f32; self.rows * self.cols];
        let mut codes = vec![0u8; group];
        for (index, chunk) in out.chunks_exact_mut(group).enumerate() {
            self.group_codes(index, &mut codes);
            self.quantizer.dequantize_group(self.norms[index], &codes, chunk);
        }
        out
    }

    /// `y = W x`, without making `W` full size. The rotation keeps inner products, so each
    /// group of `x` is rotated once, and a row is then the sum over its groups of the length
    /// of the group times the dot product of the codebook values with the rotated `x`.
    ///
    /// # Errors
    ///
    /// Returns an error if `x` is not `cols` long or `y` is not `rows` long.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) -> Result<()> {
        if x.len() != self.cols || y.len() != self.rows {
            return Err(Error::invalid(format!(
                "a {} x {} matrix takes {} values and gives {}, not {} and {}",
                self.rows,
                self.cols,
                self.cols,
                self.rows,
                x.len(),
                y.len()
            )));
        }
        let group = self.quantizer.config.group;
        let per_row = self.cols / group;
        let mut rotated = x.to_vec();
        for chunk in rotated.chunks_exact_mut(group) {
            self.quantizer.rotation.apply(chunk);
        }
        let centroids = self.quantizer.codebook.centroids();
        let mut codes = vec![0u8; group];
        for (row, out) in y.iter_mut().enumerate() {
            let mut total = 0.0f32;
            for g in 0..per_row {
                let index = row * per_row + g;
                self.group_codes(index, &mut codes);
                let dot: f32 = codes
                    .iter()
                    .zip(&rotated[g * group..(g + 1) * group])
                    .map(|(&c, &r)| centroids[c as usize] * r)
                    .sum();
                total += self.norms[index] * dot;
            }
            *out = total;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn gaussian(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal()).collect()
    }

    fn quantizer(bits: u32, group: usize) -> Quantizer {
        Quantizer::new(Config { bits, group, ..Config::default() }).unwrap()
    }

    #[test]
    fn a_group_comes_back_close_and_the_error_is_the_distortion_of_the_codebook() {
        let q = quantizer(4, 64);
        let mut rng = Rng::seed_from_u64(4);
        let (mut codes, mut out) = (vec![0u8; 64], vec![0f32; 64]);
        let mut error = 0.0f64;
        let trials = 400;
        for _ in 0..trials {
            let x = gaussian(&mut rng, 64);
            let norm = q.quantize_group(&x, &mut codes);
            assert!(codes.iter().all(|&c| c < 16));
            q.dequantize_group(norm, &codes, &mut out);
            let nx: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum();
            let e: f64 = x.iter().zip(&out).map(|(a, b)| f64::from(a - b).powi(2)).sum();
            error += e / nx;
        }
        let measured = error / f64::from(trials);
        let wanted = q.codebook().distortion();
        assert!((measured - wanted).abs() < 0.15 * wanted, "{measured} against {wanted}");
    }

    #[test]
    fn the_zero_group_and_the_length_of_a_group() {
        let q = quantizer(3, 32);
        let (mut codes, mut out) = (vec![9u8; 32], vec![1f32; 32]);
        assert_eq!(q.quantize_group(&[0.0; 32], &mut codes), 0.0);
        assert!(
            codes.iter().all(|&c| c == q.codebook().index(0.0)),
            "a group of zeros is coded as zeros: {codes:?}"
        );
        q.dequantize_group(0.0, &codes, &mut out);
        assert!(out.iter().all(|&v| v == 0.0));
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 10.0) / 7.0).collect();
        let want = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
        assert!((f64::from(q.quantize_group(&x, &mut codes)) - want).abs() < 1e-5);
        assert!(std::panic::catch_unwind(
            || quantizer(3, 32).quantize_group(&[0.0; 31], &mut [0u8; 32])
        )
        .is_err());
        assert!(std::panic::catch_unwind(|| quantizer(3, 32).dequantize_group(
            1.0,
            &[0u8; 32],
            &mut [0.0; 8]
        ))
        .is_err());
    }

    #[test]
    fn a_matrix_keeps_its_shape_and_costs_what_the_arithmetic_says() {
        let mut rng = Rng::seed_from_u64(5);
        let data = gaussian(&mut rng, 8 * 128);
        let m = quantizer(4, 64).quantize_matrix(8, 128, &data).unwrap();
        assert_eq!((m.rows(), m.cols()), (8, 128));
        assert_eq!(m.norms().len(), 16);
        assert_eq!(m.packed().len(), 16 * 32);
        assert_eq!(m.storage_bytes(), 16 * 32 + 16 * 4);
        assert!((m.bits_per_weight() - 4.5).abs() < 1e-12, "{}", m.bits_per_weight());
        let m3 = quantizer(3, 64).quantize_matrix(8, 128, &data).unwrap();
        assert!((m3.bits_per_weight() - 3.5).abs() < 1e-12);
        let m8 = quantizer(8, 32).quantize_matrix(8, 128, &data).unwrap();
        assert!(
            (m8.bits_per_weight() - 9.0).abs() < 1e-12,
            "a group of 32 pays 1 bit a weight for its length"
        );
        assert_eq!(m.to_f32().len(), data.len());
    }

    #[test]
    fn the_product_on_the_packed_form_is_the_product_of_the_decoded_weights() {
        let mut rng = Rng::seed_from_u64(6);
        for (bits, group, rows, cols) in
            [(4, 64, 5, 192), (3, 32, 4, 96), (2, 64, 3, 64), (8, 128, 2, 256), (1, 8, 6, 24)]
        {
            let data = gaussian(&mut rng, rows * cols);
            let m = quantizer(bits, group).quantize_matrix(rows, cols, &data).unwrap();
            let x = gaussian(&mut rng, cols);
            let mut y = vec![0f32; rows];
            m.matvec(&x, &mut y).unwrap();
            let w = m.to_f32();
            for r in 0..rows {
                let want: f64 =
                    (0..cols).map(|c| f64::from(w[r * cols + c]) * f64::from(x[c])).sum();
                assert!(
                    (f64::from(y[r]) - want).abs() < 1e-3 * (1.0 + want.abs()),
                    "{bits} bits row {r}: {} {want}",
                    y[r]
                );
            }
        }
    }

    #[test]
    fn a_matrix_is_made_the_same_way_every_time() {
        let mut rng = Rng::seed_from_u64(7);
        let data = gaussian(&mut rng, 4 * 64);
        let q = quantizer(4, 64);
        assert_eq!(
            q.quantize_matrix(4, 64, &data).unwrap(),
            q.quantize_matrix(4, 64, &data).unwrap()
        );
        let other = Quantizer::new(Config { seed: 1, ..Config::default() }).unwrap();
        assert_ne!(
            q.quantize_matrix(4, 64, &data).unwrap().packed(),
            other.quantize_matrix(4, 64, &data).unwrap().packed()
        );
    }

    #[test]
    fn what_cannot_be_quantized_is_refused_with_the_reason() {
        let q = quantizer(4, 64);
        let ok = vec![0.5f32; 128];
        let cases: Vec<(Result<QuantMatrix>, &str)> = vec![
            (q.quantize_matrix(2, 64, &ok), "needs 128 values, not 128"),
            (q.quantize_matrix(2, 65, &vec![0.0; 130]), "whole number of groups"),
            (q.quantize_matrix(0, 64, &[]), "whole number of groups"),
            (q.quantize_matrix(1, 0, &[]), "whole number of groups"),
            (q.quantize_matrix(2, 60, &ok), "needs 120 values, not 128"),
            (q.quantize_matrix(1, 64, &[0.0; 63]), "needs 64 values, not 63"),
        ];
        for (result, wanted) in &cases[1..] {
            let err = result.as_ref().map(|_| ()).unwrap_err().to_string();
            assert!(err.contains(wanted), "{err}");
        }
        let mut bad = ok.clone();
        bad[100] = f32::NAN;
        assert!(q
            .quantize_matrix(2, 64, &bad)
            .unwrap_err()
            .to_string()
            .contains("weight at 100 is not finite"));
        bad[100] = f32::INFINITY;
        assert!(q.quantize_matrix(2, 64, &bad).is_err());
        assert!(q.quantize_matrix(2, 64, &ok).is_ok());
        let m = q.quantize_matrix(2, 64, &ok).unwrap();
        assert!(m.matvec(&[0.0; 63], &mut [0.0; 2]).is_err());
        assert!(m.matvec(&[0.0; 64], &mut [0.0; 3]).is_err());
        assert!(m.matvec(&[0.0; 64], &mut [0.0; 2]).is_ok());
    }

    #[test]
    fn configurations_that_cannot_work_are_refused() {
        for config in [
            Config { group: 4, ..Config::default() },
            Config { group: 48, ..Config::default() },
            Config { group: 8192, ..Config::default() },
            Config { bits: 0, ..Config::default() },
            Config { bits: 9, ..Config::default() },
            Config { rounds: 9, ..Config::default() },
        ] {
            assert!(Quantizer::new(config).is_err(), "{config:?}");
        }
        assert!(Quantizer::new(Config { group: 8, rounds: 0, ..Config::default() }).is_ok());
        let d = Config::default();
        assert_eq!((d.bits, d.group, d.rounds), (4, 64, 2));
    }
}
