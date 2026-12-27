// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "programs.rs"
// ============================================================================
//! The programs the probe compiles: matrix products of the model's sizes, written in StableHLO.
//!
//! A program takes `a` (rows by inner) and `b` (inner by cols) and runs a loop that adds up
//! `(a + i) x b` for `i` from 0 to `iterations - 1`. The `+ i` keeps the compiler from doing
//! the product once and multiplying by the count, and the result is the whole matrix, so no
//! sum or slice of it can be moved inside the product.

/// The sizes of one product.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// The name used by `--only` and the report.
    pub name: &'static str,
    /// Rows of the left matrix.
    pub rows: usize,
    /// Columns of the left matrix and rows of the right one.
    pub inner: usize,
    /// Columns of the right matrix.
    pub cols: usize,
}

const fn shape(name: &'static str, rows: usize, inner: usize, cols: usize) -> Shape {
    Shape { name, rows, inner, cols }
}

/// The sizes probed: the products of a training step of Mini (16 sequences of 256 tokens,
/// width 192) and of a model of about 30 million parameters (width 512), a small one that shows
/// what padding costs, and a large square one near the chip's peak.
pub const SHAPES: [Shape; 7] = [
    shape("small", 512, 192, 192),
    shape("mini-ff-up", 4096, 192, 512),
    shape("mini-ff-down", 4096, 512, 192),
    shape("mini-vocab", 4096, 192, 4096),
    shape("big-ff-up", 4096, 512, 2048),
    shape("big-vocab", 4096, 512, 8192),
    shape("square", 4096, 4096, 4096),
];

/// How the device multiplies 32-bit inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    /// The device's own choice: a TPU multiplies in bf16 and adds in 32 bits.
    Fast,
    /// Full 32-bit multiplication.
    Exact,
}

impl Precision {
    /// The name in the report.
    pub fn name(self) -> &'static str {
        match self {
            Precision::Fast => "fast",
            Precision::Exact => "exact",
        }
    }

    fn attribute(self) -> &'static str {
        match self {
            Precision::Fast => "DEFAULT",
            Precision::Exact => "HIGHEST",
        }
    }
}

/// Floating-point operations of `iterations` products: a multiply and an add per term.
pub fn flops(shape: Shape, iterations: u32) -> f64 {
    2.0 * shape.rows as f64 * shape.inner as f64 * shape.cols as f64 * f64::from(iterations)
}

/// The number of iterations that does about `gflop` billion operations, at least 1.
pub fn iterations(shape: Shape, gflop: f64) -> u32 {
    let wanted = (gflop * 1e9 / flops(shape, 1)).round();
    if wanted >= 1.0 {
        wanted.min(f64::from(i32::MAX)) as u32
    } else {
        1
    }
}

/// Every element of the result when `a` is filled with `a` and `b` with `b`:
/// `inner * b * (n * a + 0 + 1 + .. + (n - 1))`.
pub fn expected(shape: Shape, iterations: u32, a: f64, b: f64) -> f64 {
    let n = f64::from(iterations);
    shape.inner as f64 * b * (n * a + n * (n - 1.0) / 2.0)
}

/// The StableHLO module of the loop.
pub fn program(shape: Shape, precision: Precision, iterations: u32) -> String {
    let Shape { rows, inner, cols, .. } = shape;
    let a = format!("tensor<{rows}x{inner}xf32>");
    let b = format!("tensor<{inner}x{cols}xf32>");
    let c = format!("tensor<{rows}x{cols}xf32>");
    let how = precision.attribute();
    format!(
        "module @probe {{
  func.func public @main(%a: {a}, %b: {b}) -> {c} {{
    %i0 = stablehlo.constant dense<0> : tensor<i32>
    %one = stablehlo.constant dense<1> : tensor<i32>
    %n = stablehlo.constant dense<{iterations}> : tensor<i32>
    %zero = stablehlo.constant dense<0.0> : {c}
    %res:2 = stablehlo.while(%i = %i0, %sum = %zero) : tensor<i32>, {c}
      cond {{
        %more = stablehlo.compare LT, %i, %n : (tensor<i32>, tensor<i32>) -> tensor<i1>
        stablehlo.return %more : tensor<i1>
      }} do {{
        %f = stablehlo.convert %i : (tensor<i32>) -> tensor<f32>
        %wide = stablehlo.broadcast_in_dim %f, dims = [] : (tensor<f32>) -> {a}
        %x = stablehlo.add %a, %wide : {a}
        %p = stablehlo.dot_general %x, %b, contracting_dims = [1] x [0], precision = [{how}, {how}] : ({a}, {b}) -> {c}
        %more_sum = stablehlo.add %sum, %p : {c}
        %next = stablehlo.add %i, %one : tensor<i32>
        stablehlo.return %next, %more_sum : tensor<i32>, {c}
      }}
    return %res#1 : {c}
  }}
}}
"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_operations_and_the_iterations_follow_the_shape() {
        let s = shape("t", 10, 20, 30);
        assert_eq!(flops(s, 1), 12_000.0);
        assert_eq!(flops(s, 3), 36_000.0);
        assert_eq!(iterations(s, 12e-6), 1);
        assert_eq!(iterations(s, 60e-6), 5);
        assert_eq!(iterations(s, 1e-9), 1);
        assert_eq!(iterations(s, 1e30), i32::MAX as u32);
    }

    #[test]
    fn the_expected_element_adds_the_shifted_products() {
        let s = shape("t", 2, 8, 2);
        // n = 1: 8 * 0.25 * 0.5; n = 3: 8 * 0.25 * (3 * 0.5 + 3).
        assert_eq!(expected(s, 1, 0.5, 0.25), 1.0);
        assert_eq!(expected(s, 3, 0.5, 0.25), 9.0);
    }

    #[test]
    fn the_program_names_its_sizes_count_and_precision() {
        let s = shape("t", 3, 4, 5);
        let fast = program(s, Precision::Fast, 7);
        for piece in [
            "%a: tensor<3x4xf32>, %b: tensor<4x5xf32>) -> tensor<3x5xf32>",
            "dense<7> : tensor<i32>",
            "precision = [DEFAULT, DEFAULT] : (tensor<3x4xf32>, tensor<4x5xf32>) -> tensor<3x5xf32>",
            "return %res#1 : tensor<3x5xf32>",
        ] {
            assert!(fast.contains(piece), "{piece}\n{fast}");
        }
        assert!(program(s, Precision::Exact, 1).contains("precision = [HIGHEST, HIGHEST]"));
        assert_eq!((Precision::Fast.name(), Precision::Exact.name()), ("fast", "exact"));
    }

    #[test]
    fn the_shapes_have_different_names_and_hold_the_sizes_of_the_step() {
        for (i, a) in SHAPES.iter().enumerate() {
            assert!(SHAPES[i + 1..].iter().all(|b| b.name != a.name), "{}", a.name);
        }
        assert_eq!(SHAPES[3], shape("mini-vocab", 4096, 192, 4096));
    }
}
