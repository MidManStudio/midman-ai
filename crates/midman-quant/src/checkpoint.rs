// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-quant.md, section "checkpoint.rs"
// ============================================================================
//! The round trip of a checkpoint through quantization: every weight matrix is quantized and
//! made f32 again, so the quantized model can be evaluated by the code that evaluates f32 ones.

use crate::baseline::absmax_group;
use crate::quantize::{Config, Quantizer};
use midman_checkpoint::TensorFile;
use midman_foundation::{Error, Result};
use std::collections::HashMap;

/// How a class of tensors is made.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    /// Left as they are (f32).
    Keep,
    /// Rotated, scaled and rounded to a Lloyd-Max codebook ([`Quantizer`]).
    Tq {
        /// Bits for a code.
        bits: u32,
        /// Rounds of the rotation; 0 is none.
        rounds: usize,
    },
    /// Rounded to a uniform grid with one scale for a group ([`absmax_group`]).
    Absmax {
        /// Bits for a code.
        bits: u32,
    },
}

impl Method {
    /// A short name: `f32`, `tq4`, `absmax3`.
    pub fn label(&self) -> String {
        match self {
            Method::Keep => "f32".to_string(),
            Method::Tq { bits, .. } => format!("tq{bits}"),
            Method::Absmax { bits } => format!("absmax{bits}"),
        }
    }
}

/// What is quantized and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Policy {
    /// The method for the projection matrices (the names that end in `_proj.weight`).
    pub body: Method,
    /// The method for the embedding and the head (`embed_tokens.weight`, `lm_head.weight`).
    pub head: Method,
    /// The group size wanted, a power of two from 8 to 4096; a tensor whose rows are not a
    /// multiple of it gets the largest power of two below it that they are a multiple of.
    pub group: usize,
    /// The seed of the rotation.
    pub seed: u64,
}

/// What happened to one tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct TensorReport {
    /// The name.
    pub name: String,
    /// The shape.
    pub shape: Vec<usize>,
    /// The method used (`Keep` for a tensor that was not quantized, for whatever reason).
    pub method: Method,
    /// The group size used; 0 for a tensor that was kept.
    pub group: usize,
    /// The sum of the squares of the differences.
    pub squared_error: f64,
    /// The sum of the squares of the weights.
    pub squared_norm: f64,
    /// Bits a weight takes in the quantized form, lengths and scales included.
    pub bits_per_weight: f64,
}

impl TensorReport {
    /// How many weights.
    pub fn weights(&self) -> usize {
        self.shape.iter().product()
    }
}

/// What happened to every tensor of a file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Report {
    /// One entry for each tensor, in the order of the file.
    pub tensors: Vec<TensorReport>,
}

impl Report {
    /// How many weights were quantized.
    pub fn quantized_weights(&self) -> usize {
        self.tensors.iter().filter(|t| t.method != Method::Keep).map(TensorReport::weights).sum()
    }

    /// The squared error over the squared size of all the weights that were quantized (0 if none
    /// were).
    pub fn error(&self) -> f64 {
        let (mut error, mut norm) = (0.0, 0.0);
        for t in self.tensors.iter().filter(|t| t.method != Method::Keep) {
            error += t.squared_error;
            norm += t.squared_norm;
        }
        if norm > 0.0 {
            error / norm
        } else {
            0.0
        }
    }

    /// Bits a weight takes on average over every tensor of the file, the ones that were kept
    /// (32 bits a weight) included.
    pub fn bits_per_weight(&self) -> f64 {
        let total: usize = self.tensors.iter().map(TensorReport::weights).sum();
        if total == 0 {
            return 0.0;
        }
        let bits: f64 = self.tensors.iter().map(|t| t.bits_per_weight * t.weights() as f64).sum();
        bits / total as f64
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Body,
    Head,
    Other,
}

fn class_of(name: &str) -> Class {
    if name == "embed_tokens.weight" || name == "lm_head.weight" {
        Class::Head
    } else if name.ends_with("_proj.weight") {
        Class::Body
    } else {
        Class::Other
    }
}

/// The largest power of two that is at most `wanted`, at least 8, and divides `cols`.
fn effective_group(cols: usize, wanted: usize) -> Option<usize> {
    let mut group = wanted;
    while group >= 8 {
        if cols / group * group == cols {
            return Some(group);
        }
        group /= 2;
    }
    None
}

/// The transpose of a `rows` x `cols` row-major matrix, `cols` x `rows`.
fn transpose(data: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = data[r * cols + c];
        }
    }
    out
}

/// Quantizes and decodes every tensor the policy names, and returns the file with their
/// decoded values in place of the original ones (same names, same order, same shapes, same
/// metadata) with a report.
///
/// A projection matrix is stored `[in, out]`: it is turned so that each output's weights are a
/// row, and the groups run along the input, which is the axis the product sums over. The
/// embedding and the head are stored one token to a row and quantized along the row.
///
/// # Errors
///
/// Returns an error if the policy's group size is not a power of two from 8 to 4096, if a
/// tensor to be quantized is not a matrix or has a weight that is not finite, or if the
/// quantizer refuses.
pub fn roundtrip(file: &TensorFile, policy: &Policy) -> Result<(TensorFile, Report)> {
    if !policy.group.is_power_of_two() || !(8..=4096).contains(&policy.group) {
        return Err(Error::invalid(format!(
            "the group must be a power of two from 8 to 4096, not {}",
            policy.group
        )));
    }
    let mut out = TensorFile::new();
    for (key, value) in file.metadata() {
        out.set_metadata(key.clone(), value.clone());
    }
    let mut report = Report::default();
    let mut quantizers: HashMap<(bool, usize), Quantizer> = HashMap::new();
    for tensor in file.tensors() {
        let class = class_of(tensor.name());
        let method = match class {
            Class::Body => policy.body,
            Class::Head => policy.head,
            Class::Other => Method::Keep,
        };
        let shape = tensor.shape().to_vec();
        let kept = |out: &mut TensorFile, report: &mut Report| -> Result<()> {
            out.push(tensor.name(), &shape, tensor.data())?;
            report.tensors.push(TensorReport {
                name: tensor.name().to_string(),
                shape: shape.clone(),
                method: Method::Keep,
                group: 0,
                squared_error: 0.0,
                squared_norm: 0.0,
                bits_per_weight: 32.0,
            });
            Ok(())
        };
        if method == Method::Keep {
            kept(&mut out, &mut report)?;
            continue;
        }
        if shape.len() != 2 {
            return Err(Error::invalid(format!(
                "`{}` is to be quantized and has shape {shape:?}, not a matrix",
                tensor.name()
            )));
        }
        if let Some(at) = tensor.data().iter().position(|v| !v.is_finite()) {
            return Err(Error::invalid(format!(
                "`{}` has a weight at {at} that is not finite",
                tensor.name()
            )));
        }
        let body = class == Class::Body;
        let (rows, cols) = if body { (shape[1], shape[0]) } else { (shape[0], shape[1]) };
        let Some(group) = effective_group(cols, policy.group) else {
            kept(&mut out, &mut report)?;
            continue;
        };
        let matrix = if body {
            transpose(tensor.data(), shape[0], shape[1])
        } else {
            tensor.data().to_vec()
        };
        let (decoded, bits) = match method {
            Method::Tq { bits, rounds } => {
                let quantizer = match quantizers.entry((body, group)) {
                    std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::hash_map::Entry::Vacant(e) => {
                        e.insert(Quantizer::new(Config { bits, group, rounds, seed: policy.seed })?)
                    }
                };
                let packed = quantizer.quantize_matrix(rows, cols, &matrix)?;
                (packed.to_f32(), packed.bits_per_weight())
            }
            Method::Absmax { bits } => {
                let mut decoded = vec![0.0f32; matrix.len()];
                for (x, y) in matrix.chunks_exact(group).zip(decoded.chunks_exact_mut(group)) {
                    absmax_group(x, bits, y)?;
                }
                (decoded, f64::from(bits) + 32.0 / group as f64)
            }
            Method::Keep => unreachable!("kept tensors were dealt with above"),
        };
        let squared_error: f64 =
            matrix.iter().zip(&decoded).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let squared_norm: f64 = matrix.iter().map(|&a| f64::from(a).powi(2)).sum();
        let result = if body { transpose(&decoded, rows, cols) } else { decoded };
        out.push(tensor.name(), &shape, &result)?;
        report.tensors.push(TensorReport {
            name: tensor.name().to_string(),
            shape,
            method,
            group,
            squared_error,
            squared_norm,
            bits_per_weight: bits,
        });
    }
    Ok((out, report))
}

/// The configurations to compare, with their names: the f32 file; for each width in `bits` the
/// quantizer (`tq4`), and with `ablations` also the quantizer without rotation (`tq4-norot`) and
/// the plain baseline at the same bits (`absmax4`); and, with `ablations` and 4 among the
/// widths, two rounds of rotation against one (`tq4-rounds1`) and the head at f32 and at 4 bits
/// (`tq4-head-f32`, `tq4-head4`). `head_bits` is the width of the embedding and the head in the
/// rows that are not about the head (`None` keeps them f32).
pub fn standard_grid(
    bits: &[u32],
    head_bits: Option<u32>,
    ablations: bool,
    group: usize,
    rounds: usize,
    seed: u64,
) -> Vec<(String, Policy)> {
    let policy = |body: Method, head: Method| Policy { body, head, group, seed };
    let tq = |bits: u32, rounds: usize| Method::Tq { bits, rounds };
    let head_tq = head_bits.map_or(Method::Keep, |h| tq(h, rounds));
    let mut grid = vec![("f32".to_string(), policy(Method::Keep, Method::Keep))];
    for &b in bits {
        grid.push((format!("tq{b}"), policy(tq(b, rounds), head_tq)));
        if ablations {
            grid.push((
                format!("tq{b}-norot"),
                policy(tq(b, 0), head_bits.map_or(Method::Keep, |h| tq(h, 0))),
            ));
            if b >= 2 {
                let head = match head_bits {
                    Some(h) if h >= 2 => Method::Absmax { bits: h },
                    _ => Method::Keep,
                };
                grid.push((format!("absmax{b}"), policy(Method::Absmax { bits: b }, head)));
            }
        }
    }
    if ablations && bits.contains(&4) {
        grid.push((
            "tq4-rounds1".to_string(),
            policy(tq(4, 1), head_bits.map_or(Method::Keep, |h| tq(h, 1))),
        ));
        grid.push(("tq4-head-f32".to_string(), policy(tq(4, rounds), Method::Keep)));
        grid.push(("tq4-head4".to_string(), policy(tq(4, rounds), tq(4, rounds))));
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::*;
    use midman_foundation::Rng;

    fn random(rng: &mut Rng, n: usize) -> Vec<f32> {
        (0..n).map(|_| rng.normal()).collect()
    }

    /// A file with the names of a small model: stored `[in, out]` for the projections.
    fn model_file() -> TensorFile {
        let mut rng = Rng::seed_from_u64(1);
        let mut f = TensorFile::new();
        for (name, shape) in [
            ("embed_tokens.weight", vec![32usize, 64]),
            ("blocks.0.attn_norm.weight", vec![64]),
            ("blocks.0.attn.q_proj.weight", vec![64, 64]),
            ("blocks.0.mlp.up_proj.weight", vec![64, 128]),
            ("blocks.0.mlp.down_proj.weight", vec![128, 64]),
            ("final_norm.weight", vec![64]),
        ] {
            let n: usize = shape.iter().product();
            f.push(name, &shape, &random(&mut rng, n)).unwrap();
        }
        f.set_metadata("step", "5");
        f
    }

    fn policy(body: Method, head: Method) -> Policy {
        Policy { body, head, group: 64, seed: 7 }
    }

    const TQ4: Method = Method::Tq { bits: 4, rounds: 2 };

    #[test]
    fn nothing_is_changed_when_nothing_is_quantized_and_the_file_keeps_its_names_order_and_metadata(
    ) {
        let f = model_file();
        let (same, report) = roundtrip(&f, &policy(Method::Keep, Method::Keep)).unwrap();
        assert_eq!(same.to_bytes().unwrap(), f.to_bytes().unwrap());
        assert!(report
            .tensors
            .iter()
            .all(|t| t.method == Method::Keep && t.bits_per_weight == 32.0));
        assert_eq!(
            (report.quantized_weights(), report.error(), report.bits_per_weight()),
            (0, 0.0, 32.0)
        );
        let (q, _) = roundtrip(&f, &policy(TQ4, TQ4)).unwrap();
        let names = |t: &TensorFile| {
            t.tensors()
                .iter()
                .map(|x| (x.name().to_string(), x.shape().to_vec()))
                .collect::<Vec<_>>()
        };
        assert_eq!(names(&q), names(&f));
        assert_eq!(q.metadata(), f.metadata());
    }

    #[test]
    fn a_projection_is_quantized_along_its_inputs_as_the_matrix_api_does_it() {
        let f = model_file();
        let (q, report) = roundtrip(&f, &policy(TQ4, Method::Keep)).unwrap();
        let quantizer = Quantizer::new(Config { bits: 4, group: 64, rounds: 2, seed: 7 }).unwrap();
        for (name, (inputs, outputs)) in [
            ("blocks.0.attn.q_proj.weight", (64, 64)),
            ("blocks.0.mlp.up_proj.weight", (64, 128)),
            ("blocks.0.mlp.down_proj.weight", (128, 64)),
        ] {
            let original = f.get(name).unwrap().data();
            // By hand: one row for each output, its weights across the inputs.
            let mut rows = vec![0.0f32; original.len()];
            for i in 0..inputs {
                for o in 0..outputs {
                    rows[o * inputs + i] = original[i * outputs + o];
                }
            }
            let back = quantizer.quantize_matrix(outputs, inputs, &rows).unwrap().to_f32();
            let mut want = vec![0.0f32; original.len()];
            for i in 0..inputs {
                for o in 0..outputs {
                    want[i * outputs + o] = back[o * inputs + i];
                }
            }
            assert_eq!(q.get(name).unwrap().data(), want.as_slice(), "{name}");
            assert_ne!(q.get(name).unwrap().data(), original);
        }
        // Norms and the embedding (the head policy is Keep) are as they were.
        for name in ["blocks.0.attn_norm.weight", "final_norm.weight", "embed_tokens.weight"] {
            assert_eq!(q.get(name).unwrap().data(), f.get(name).unwrap().data(), "{name}");
        }
        let body: Vec<&TensorReport> = report.tensors.iter().filter(|t| t.method == TQ4).collect();
        assert_eq!(body.len(), 3);
        assert!(body.iter().all(|t| t.group == 64 && (t.bits_per_weight - 4.5).abs() < 1e-12));
        assert_eq!(report.quantized_weights(), 64 * 64 + 64 * 128 + 128 * 64);
    }

    #[test]
    fn the_head_is_quantized_along_its_rows_and_the_report_adds_up() {
        let f = model_file();
        let (q, report) =
            roundtrip(&f, &policy(Method::Keep, Method::Tq { bits: 8, rounds: 2 })).unwrap();
        let embed = report.tensors.iter().find(|t| t.name == "embed_tokens.weight").unwrap();
        assert_eq!((embed.group, embed.shape.clone()), (64, vec![32, 64]));
        assert!((embed.bits_per_weight - 8.5).abs() < 1e-12);
        let (a, b) = (
            f.get("embed_tokens.weight").unwrap().data(),
            q.get("embed_tokens.weight").unwrap().data(),
        );
        let (e, n): (f64, f64) = (
            a.iter().zip(b).map(|(x, y)| f64::from(x - y).powi(2)).sum(),
            a.iter().map(|&x| f64::from(x).powi(2)).sum(),
        );
        assert!(
            (embed.squared_error - e).abs() < 1e-9 * (1.0 + e)
                && (embed.squared_norm - n).abs() < 1e-9 * n
        );
        assert!(e / n < 1e-3, "8 bits is close: {}", e / n);
        assert!((report.error() - e / n).abs() < 1e-12, "only the head was quantized");
        // The average counts every weight: the head at 8.5 bits, the rest at 32.
        let total = (32 * 64 + 64 + 64 * 64 + 64 * 128 + 128 * 64 + 64) as f64;
        let want = (32.0 * 64.0 * 8.5 + (total - 32.0 * 64.0) * 32.0) / total;
        assert!(
            (report.bits_per_weight() - want).abs() < 1e-9,
            "{} against {want}",
            report.bits_per_weight()
        );
    }

    #[test]
    fn the_baseline_rounds_each_group_of_an_output_with_one_scale() {
        let f = model_file();
        let (q, report) = roundtrip(&f, &policy(Method::Absmax { bits: 4 }, Method::Keep)).unwrap();
        let name = "blocks.0.attn.q_proj.weight";
        let original = f.get(name).unwrap().data();
        let mut want = vec![0.0f32; original.len()];
        for o in 0..64 {
            let row: Vec<f32> = (0..64).map(|i| original[i * 64 + o]).collect();
            let mut out = vec![0.0f32; 64];
            absmax_group(&row, 4, &mut out).unwrap();
            for i in 0..64 {
                want[i * 64 + o] = out[i];
            }
        }
        assert_eq!(q.get(name).unwrap().data(), want.as_slice());
        let t = report.tensors.iter().find(|t| t.name == name).unwrap();
        assert!((t.bits_per_weight - 4.5).abs() < 1e-12);
        assert_eq!(t.method.label(), "absmax4");
    }

    #[test]
    fn a_group_that_does_not_divide_the_inputs_gets_the_largest_one_that_does_and_a_tensor_that_cannot_is_kept(
    ) {
        assert_eq!(effective_group(128, 64), Some(64));
        assert_eq!(effective_group(48, 64), Some(16));
        assert_eq!(effective_group(96, 64), Some(32));
        assert_eq!(effective_group(8, 64), Some(8));
        assert_eq!(effective_group(12, 64), None);
        assert_eq!(effective_group(100, 8), None);
        let mut rng = Rng::seed_from_u64(2);
        let mut f = TensorFile::new();
        f.push("blocks.0.attn.k_proj.weight", &[48, 16], &random(&mut rng, 48 * 16)).unwrap();
        f.push("blocks.0.attn.v_proj.weight", &[12, 16], &random(&mut rng, 12 * 16)).unwrap();
        let (q, report) = roundtrip(&f, &policy(TQ4, Method::Keep)).unwrap();
        assert_eq!((report.tensors[0].group, report.tensors[0].method), (16, TQ4));
        assert!(
            (report.tensors[0].bits_per_weight - 6.0).abs() < 1e-12,
            "a group of 16 pays 2 bits a weight for its length"
        );
        assert_eq!((report.tensors[1].group, report.tensors[1].method), (0, Method::Keep));
        assert_eq!(
            q.get("blocks.0.attn.v_proj.weight").unwrap().data(),
            f.get("blocks.0.attn.v_proj.weight").unwrap().data()
        );
    }

    #[test]
    fn what_cannot_be_quantized_is_refused() {
        let f = model_file();
        for group in [4, 48, 8192] {
            let err = roundtrip(&f, &Policy { group, ..policy(TQ4, TQ4) }).unwrap_err().to_string();
            assert!(err.contains("power of two from 8 to 4096"), "{group}: {err}");
        }
        let mut vector = TensorFile::new();
        vector.push("blocks.0.attn.q_proj.weight", &[64], &[0.5; 64]).unwrap();
        assert!(roundtrip(&vector, &policy(TQ4, Method::Keep))
            .unwrap_err()
            .to_string()
            .contains("not a matrix"));
        let mut bad = TensorFile::new();
        let mut data = vec![0.5f32; 64 * 64];
        data[77] = f32::NAN;
        bad.push("blocks.0.attn.q_proj.weight", &[64, 64], &data).unwrap();
        assert!(roundtrip(&bad, &policy(TQ4, Method::Keep))
            .unwrap_err()
            .to_string()
            .contains("weight at 77 that is not finite"));
        // A vector is fine when nothing asks for it to be quantized.
        assert!(roundtrip(&vector, &policy(Method::Keep, Method::Keep)).is_ok());
    }

    #[test]
    fn the_grid_names_its_rows_and_asks_for_the_ablations_only_when_told() {
        let names = |g: &[(String, Policy)]| g.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
        let full = standard_grid(&[8, 4, 3, 2], Some(8), true, 64, 2, 1);
        assert_eq!(
            names(&full),
            [
                "f32",
                "tq8",
                "tq8-norot",
                "absmax8",
                "tq4",
                "tq4-norot",
                "absmax4",
                "tq3",
                "tq3-norot",
                "absmax3",
                "tq2",
                "tq2-norot",
                "absmax2",
                "tq4-rounds1",
                "tq4-head-f32",
                "tq4-head4"
            ]
        );
        let plain = standard_grid(&[8, 4, 3, 2], Some(8), false, 64, 2, 1);
        assert_eq!(names(&plain), ["f32", "tq8", "tq4", "tq3", "tq2"]);
        assert_eq!(
            names(&standard_grid(&[3], None, true, 64, 2, 1)),
            ["f32", "tq3", "tq3-norot", "absmax3"]
        );
        assert_eq!(
            names(&standard_grid(&[1], None, true, 64, 2, 1)),
            ["f32", "tq1", "tq1-norot"],
            "absmax needs 2 bits"
        );
        let get = |n: &str| full.iter().find(|(name, _)| name == n).unwrap().1;
        assert_eq!(
            get("f32"),
            Policy { body: Method::Keep, head: Method::Keep, group: 64, seed: 1 }
        );
        assert_eq!(
            get("tq4"),
            Policy {
                body: Method::Tq { bits: 4, rounds: 2 },
                head: Method::Tq { bits: 8, rounds: 2 },
                group: 64,
                seed: 1
            }
        );
        assert_eq!(get("tq4-norot").body, Method::Tq { bits: 4, rounds: 0 });
        assert_eq!(get("tq4-norot").head, Method::Tq { bits: 8, rounds: 0 });
        assert_eq!(get("absmax4").body, Method::Absmax { bits: 4 });
        assert_eq!(get("absmax4").head, Method::Absmax { bits: 8 });
        assert_eq!(get("tq4-rounds1").body, Method::Tq { bits: 4, rounds: 1 });
        assert_eq!(get("tq4-head-f32").head, Method::Keep);
        assert_eq!(get("tq4-head4").head, Method::Tq { bits: 4, rounds: 2 });
        assert_eq!(standard_grid(&[4], None, false, 64, 2, 1)[1].1.head, Method::Keep);
    }

    #[test]
    fn methods_have_short_names() {
        assert_eq!(Method::Keep.label(), "f32");
        assert_eq!(TQ4.label(), "tq4");
        assert_eq!(Method::Absmax { bits: 3 }.label(), "absmax3");
    }

    #[test]
    fn the_tied_embedding_and_a_separate_head_are_both_the_head() {
        let mut rng = Rng::seed_from_u64(3);
        let mut f = TensorFile::new();
        f.push("lm_head.weight", &[32, 64], &random(&mut rng, 32 * 64)).unwrap();
        let (q, report) =
            roundtrip(&f, &policy(Method::Keep, Method::Tq { bits: 8, rounds: 2 })).unwrap();
        assert_eq!(report.tensors[0].method, Method::Tq { bits: 8, rounds: 2 });
        assert_ne!(
            q.get("lm_head.weight").unwrap().data(),
            f.get("lm_head.weight").unwrap().data()
        );
        // A weight that is infinite is refused as one that is not a number is.
        let mut bad = TensorFile::new();
        let mut data = vec![0.5f32; 32 * 64];
        data[5] = f32::INFINITY;
        bad.push("embed_tokens.weight", &[32, 64], &data).unwrap();
        assert!(roundtrip(&bad, &policy(Method::Keep, TQ4))
            .unwrap_err()
            .to_string()
            .contains("weight at 5 that is not finite"));
    }
}
