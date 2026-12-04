// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "probe.rs"
// ============================================================================
//! The probe: what to measure, how to time it, and how to report it.
//!
//! The shapes are the matrix products of MidMan's own models (a Mini block's attention and
//! feed-forward matrices and its output head, a Small block's, for the rows of a training
//! batch) and two squares that show what the card does when the matrices are large. Each
//! kernel is timed on each shape, and its answer is checked against a reference worked out on
//! the CPU in `f64`: a fast kernel that is wrong measures nothing.

use crate::cpu;
use midman_tools::json::Value;
use std::time::Instant;

/// A matrix product to time: `m x k` by `k x n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    /// The name in reports.
    pub label: &'static str,
    /// Rows of the left matrix and of the result.
    pub m: usize,
    /// Columns of the left matrix, rows of the right.
    pub k: usize,
    /// Columns of the right matrix and of the result.
    pub n: usize,
}

impl Shape {
    /// Floating-point operations in the product: a multiply and an add for each of `m k n`.
    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.k as f64 * self.n as f64
    }
}

/// The shapes, in the order they are reported. Rows are the tokens of a training batch: 2048
/// for Mini (8 x 256), 4096 for a Small block at 16 sequences.
pub const SHAPES: [Shape; 7] = [
    Shape { label: "mini_attn", m: 2048, k: 192, n: 192 },
    Shape { label: "mini_up", m: 2048, k: 192, n: 512 },
    Shape { label: "mini_head", m: 2048, k: 192, n: 4096 },
    Shape { label: "small_up", m: 4096, k: 384, n: 1024 },
    Shape { label: "square_1024", m: 1024, k: 1024, n: 1024 },
    Shape { label: "square_2048", m: 2048, k: 2048, n: 2048 },
    Shape { label: "square_4096", m: 4096, k: 4096, n: 4096 },
];

/// The largest product, in billions of operations, the CPU is timed on: above it the CPU would
/// take minutes for a number that is already clear.
pub const CPU_MAX_GFLOP: f64 = 20.0;

/// A product is right if no checked number is off by more than this (relative, see
/// [`cpu::max_rel_err`]); `f32` sums of up to a few thousand terms are well inside it.
pub const TOLERANCE: f64 = 1e-3;

/// Billions of operations a second for `flops` done in `seconds`.
pub fn gflops(flops: f64, seconds: f64) -> f64 {
    flops / seconds / 1e9
}

/// One kernel on one shape.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The shape's name.
    pub shape: &'static str,
    /// The kernel's name.
    pub kernel: &'static str,
    /// Milliseconds for one product.
    pub ms: f64,
    /// Billions of operations a second.
    pub gflops: f64,
    /// The largest relative error against the CPU reference.
    pub error: f64,
}

impl Row {
    /// Whether the kernel's answer is within [`TOLERANCE`].
    pub fn correct(&self) -> bool {
        self.error <= TOLERANCE
    }
}

/// Times `run_batch(n)`, which does `n` products and waits for them to finish: the batch
/// doubles from one product until it takes at least `min_ms` milliseconds, and the result is
/// the seconds for one product in the last batch, with the number of products in it.
///
/// # Errors
///
/// The first error `run_batch` gives.
pub fn measure<F>(min_ms: f64, mut run_batch: F) -> Result<(f64, usize), String>
where
    F: FnMut(usize) -> Result<(), String>,
{
    // One product first, so that loading and caches are not in the number.
    run_batch(1)?;
    let mut n = 1;
    loop {
        let start = Instant::now();
        run_batch(n)?;
        let elapsed = start.elapsed().as_secs_f64();
        if elapsed * 1000.0 >= min_ms || n >= 1 << 20 {
            return Ok((elapsed / n as f64, n));
        }
        n *= 2;
    }
}

/// The CPU's number for a shape, in billions of operations a second, or `None` for a shape too
/// big to time (see [`CPU_MAX_GFLOP`]).
///
/// # Errors
///
/// The tensor library's message.
pub fn cpu_gflops(shape: &Shape) -> Result<Option<f64>, String> {
    if shape.flops() / 1e9 > CPU_MAX_GFLOP {
        return Ok(None);
    }
    let repeats = if shape.flops() / 1e9 > 2.0 { 1 } else { 3 };
    let seconds = cpu::time_tensor_matmul(shape.m, shape.k, shape.n, repeats)?;
    Ok(Some(gflops(shape.flops(), seconds)))
}

/// What the probe found, to be written as text or JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct Findings {
    /// The card's name, or empty if none was used.
    pub device: String,
    /// The card's compute capability.
    pub capability: (i32, i32),
    /// Every kernel on every shape.
    pub rows: Vec<Row>,
    /// The CPU's billions of operations a second for each shape, where timed.
    pub cpu: Vec<(&'static str, Option<f64>)>,
}

impl Findings {
    /// True if every kernel's answer was right.
    pub fn all_correct(&self) -> bool {
        self.rows.iter().all(Row::correct)
    }

    /// The fastest correct row for a shape, if any.
    pub fn best(&self, shape: &str) -> Option<&Row> {
        self.rows
            .iter()
            .filter(|r| r.shape == shape && r.correct())
            .max_by(|a, b| a.gflops.total_cmp(&b.gflops))
    }

    /// The CPU's number for a shape, if it was timed.
    pub fn cpu_for(&self, shape: &str) -> Option<f64> {
        self.cpu.iter().find(|(s, _)| *s == shape).and_then(|(_, g)| *g)
    }

    /// How many times faster the best correct kernel is than the CPU on a shape, if both are known.
    pub fn speedup(&self, shape: &str) -> Option<f64> {
        let best = self.best(shape)?;
        Some(best.gflops / self.cpu_for(shape)?)
    }

    /// A table for a person.
    pub fn text(&self) -> String {
        let mut page = format!(
            "device: {} (compute capability {}.{})\n",
            self.device, self.capability.0, self.capability.1
        );
        page.push_str(
            "shape          kernel   ms/product   GFLOP/s   error     CPU GFLOP/s   x CPU\n",
        );
        for shape in SHAPES {
            for row in self.rows.iter().filter(|r| r.shape == shape.label) {
                let cpu = self.cpu_for(shape.label).map_or("-".to_string(), |g| format!("{g:.1}"));
                let ratio = if self.best(shape.label).is_some_and(|b| b == row) {
                    self.speedup(shape.label).map_or("-".to_string(), |x| format!("{x:.0}x"))
                } else {
                    String::new()
                };
                page.push_str(&format!(
                    "{:<14} {:<8} {:>10.3} {:>9.0}   {:<8}  {:>11}   {}{}\n",
                    shape.label,
                    row.kernel,
                    row.ms,
                    row.gflops,
                    format!("{:.1e}", row.error),
                    cpu,
                    ratio,
                    if row.correct() { "" } else { "  WRONG" }
                ));
            }
        }
        page
    }

    /// The findings as a JSON value: the device, every row, the CPU numbers and the best of each shape.
    pub fn json(&self) -> Value {
        let num = |x: f64| Value::Float(x);
        let rows = self
            .rows
            .iter()
            .map(|r| {
                Value::Object(vec![
                    ("shape".to_string(), Value::String(r.shape.to_string())),
                    ("kernel".to_string(), Value::String(r.kernel.to_string())),
                    ("ms".to_string(), num(r.ms)),
                    ("gflops".to_string(), num(r.gflops)),
                    ("error".to_string(), num(r.error)),
                    ("correct".to_string(), Value::Bool(r.correct())),
                ])
            })
            .collect();
        let best = SHAPES
            .iter()
            .filter_map(|s| {
                let b = self.best(s.label)?;
                let mut fields = vec![
                    ("shape".to_string(), Value::String(s.label.to_string())),
                    ("kernel".to_string(), Value::String(b.kernel.to_string())),
                    ("gflops".to_string(), num(b.gflops)),
                ];
                if let Some(cpu) = self.cpu_for(s.label) {
                    fields.push(("cpu_gflops".to_string(), num(cpu)));
                    fields.push(("speedup".to_string(), num(b.gflops / cpu)));
                }
                Some(Value::Object(fields))
            })
            .collect();
        Value::Object(vec![
            (
                "device".to_string(),
                Value::Object(vec![
                    ("name".to_string(), Value::String(self.device.clone())),
                    ("capability_major".to_string(), Value::Int(i64::from(self.capability.0))),
                    ("capability_minor".to_string(), Value::Int(i64::from(self.capability.1))),
                ]),
            ),
            ("rows".to_string(), Value::Array(rows)),
            ("best".to_string(), Value::Array(best)),
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(shape: &'static str, kernel: &'static str, gflops: f64, error: f64) -> Row {
        Row { shape, kernel, ms: 1.0, gflops, error }
    }

    fn findings() -> Findings {
        Findings {
            device: "Test GPU".to_string(),
            capability: (7, 5),
            rows: vec![
                row("mini_up", "naive", 300.0, 1e-6),
                row("mini_up", "tiled", 900.0, 1e-6),
                row("mini_up", "regtile", 1500.0, 1e-6),
                row("square_1024", "naive", 400.0, 1e-6),
                row("square_1024", "regtile", 5000.0, 0.5),
            ],
            cpu: vec![("mini_up", Some(20.0)), ("square_1024", None)],
        }
    }

    #[test]
    fn flops_are_two_for_each_term_of_the_product() {
        assert_eq!(Shape { label: "x", m: 2, k: 3, n: 4 }.flops(), 48.0);
        assert_eq!(SHAPES[4].flops(), 2.0 * 1024.0 * 1024.0 * 1024.0);
        assert_eq!(gflops(2e9, 0.5), 4.0);
        assert!(SHAPES.iter().all(|s| s.m > 0 && s.k > 0 && s.n > 0));
        let mut labels: Vec<&str> = SHAPES.iter().map(|s| s.label).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), SHAPES.len());
    }

    #[test]
    fn the_shapes_are_the_models_own_matrices() {
        let get = |label: &str| *SHAPES.iter().find(|s| s.label == label).unwrap();
        // Mini: width 192, feed-forward 512, vocabulary 4096, 8 x 256 tokens.
        assert_eq!((get("mini_attn").m, get("mini_attn").k, get("mini_attn").n), (2048, 192, 192));
        assert_eq!((get("mini_up").k, get("mini_up").n), (192, 512));
        assert_eq!((get("mini_head").k, get("mini_head").n), (192, 4096));
        // Small: width 384, feed-forward 1024.
        assert_eq!((get("small_up").k, get("small_up").n), (384, 1024));
    }

    #[test]
    fn a_row_is_correct_up_to_the_tolerance_inclusive() {
        assert!(row("a", "b", 1.0, 0.0).correct());
        assert!(row("a", "b", 1.0, TOLERANCE).correct());
        assert!(!row("a", "b", 1.0, TOLERANCE * 1.01).correct());
    }

    #[test]
    fn measure_doubles_the_batch_until_the_window_is_filled_and_reports_one_product() {
        let mut sizes = Vec::new();
        let (seconds, n) = measure(30.0, |n| {
            sizes.push(n);
            std::thread::sleep(std::time::Duration::from_millis(5 * n as u64));
            Ok(())
        })
        .unwrap();
        // A warm-up of one, then 1, 2, 4, 8 products: 5, 10, 20, 40 ms; the last passes 30 ms.
        assert_eq!(sizes, [1, 1, 2, 4, 8]);
        assert_eq!(n, 8);
        assert!((0.004..0.012).contains(&seconds), "{seconds}");
    }

    #[test]
    fn measure_gives_up_at_the_first_error_whenever_it_comes() {
        assert_eq!(measure(10.0, |_| Err("no device".to_string())).unwrap_err(), "no device");
        let mut calls = 0;
        let error = measure(10.0, |_| {
            calls += 1;
            if calls == 3 {
                Err("lost".to_string())
            } else {
                Ok(())
            }
        })
        .unwrap_err();
        assert_eq!((error.as_str(), calls), ("lost", 3));
    }

    #[test]
    fn the_cpu_is_timed_only_on_shapes_it_can_do_in_seconds() {
        let small = Shape { label: "s", m: 32, k: 16, n: 8 };
        assert!(cpu_gflops(&small).unwrap().unwrap() > 0.0);
        let big = SHAPES[6];
        assert!(big.flops() / 1e9 > CPU_MAX_GFLOP);
        assert_eq!(cpu_gflops(&big).unwrap(), None);
        // The 2048 square is 17 billion operations, under the limit; 2 x 4096 x 4096 x 1024 is above.
        assert!(SHAPES[5].flops() / 1e9 < CPU_MAX_GFLOP);
    }

    #[test]
    fn the_best_row_is_the_fastest_correct_one_and_the_speedup_uses_it() {
        let f = findings();
        assert_eq!(f.best("mini_up").unwrap().kernel, "regtile");
        // The fastest row of the square is wrong, so the naive one is the best.
        assert_eq!(f.best("square_1024").unwrap().kernel, "naive");
        assert!(f.best("nothing").is_none());
        assert_eq!(f.speedup("mini_up"), Some(75.0));
        assert_eq!(f.speedup("square_1024"), None);
        assert!(!f.all_correct());
        let mut ok = f.clone();
        ok.rows.pop();
        assert!(ok.all_correct());
    }

    #[test]
    fn the_text_has_a_line_for_each_row_marks_the_best_and_the_wrong() {
        let text = findings().text();
        assert!(text.starts_with("device: Test GPU (compute capability 7.5)\n"));
        assert_eq!(text.lines().count(), 2 + 5);
        let regtile =
            text.lines().find(|l| l.starts_with("mini_up") && l.contains("regtile")).unwrap();
        assert!(regtile.trim_end().ends_with("75x"), "{regtile}");
        let naive = text.lines().find(|l| l.starts_with("mini_up") && l.contains("naive")).unwrap();
        assert!(!naive.contains('x') || !naive.trim_end().ends_with('x'), "{naive}");
        let wrong =
            text.lines().find(|l| l.starts_with("square_1024") && l.contains("regtile")).unwrap();
        assert!(wrong.ends_with("WRONG"), "{wrong}");
        assert!(text.contains("20.0"));
    }

    #[test]
    fn the_json_has_the_device_every_row_and_the_best_of_each_shape() {
        let json = midman_tools::json::to_json(&findings().json());
        let parsed = midman_tools::json::parse(&json).unwrap();
        let device = parsed.get("device").unwrap();
        assert_eq!(device.get("name").and_then(Value::as_str), Some("Test GPU"));
        assert_eq!(device.get("capability_major").and_then(Value::as_i64), Some(7));
        assert_eq!(parsed.get("rows").and_then(Value::as_array).unwrap().len(), 5);
        let best = parsed.get("best").and_then(Value::as_array).unwrap();
        assert_eq!(best.len(), 2);
        let up = best
            .iter()
            .find(|b| b.get("shape").and_then(Value::as_str) == Some("mini_up"))
            .unwrap();
        assert_eq!(up.get("kernel").and_then(Value::as_str), Some("regtile"));
        assert_eq!(up.get("speedup").and_then(Value::as_f64), Some(75.0));
        let square = best
            .iter()
            .find(|b| b.get("shape").and_then(Value::as_str) == Some("square_1024"))
            .unwrap();
        assert!(square.get("speedup").is_none());
    }
}
