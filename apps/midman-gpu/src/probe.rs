// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "probe.rs"
// ============================================================================
//! The probe: what to measure, how to time it, and how to report it.
//!
//! The shapes are the matrix products of one training step of the Mini model, with each operand
//! stored the way the step stores it and how often the step runs it, and three squares that show
//! what the card does when the matrices are large. Each kernel is timed on each shape, NVIDIA's
//! `cuBLAS` beside ours when the card's machine has it, and every answer is checked against a
//! reference worked out on the CPU in `f64`: a fast kernel that is wrong measures nothing.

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
    /// Whether the left matrix is stored `k x m`, so that its transpose is what is multiplied.
    pub a_t: bool,
    /// Whether the right matrix is stored `n x k`.
    pub b_t: bool,
    /// How often one training step of the Mini model runs this product (0: it does not).
    pub per_step: u32,
}

impl Shape {
    /// Floating-point operations in the product: a multiply and an add for each of `m k n`.
    pub fn flops(&self) -> f64 {
        2.0 * self.m as f64 * self.k as f64 * self.n as f64
    }
}

const fn shape(
    label: &'static str,
    (m, k, n): (usize, usize, usize),
    (a_t, b_t): (bool, bool),
    per_step: u32,
) -> Shape {
    Shape { label, m, k, n, a_t, b_t, per_step }
}

/// The shapes, in the order they are reported: the forward pass of a Mini step (width 192,
/// feed-forward 512, vocabulary 4096, six layers, 8 x 256 = 2048 rows for each card), the
/// gradients of the layers' inputs, the gradients of the weights, and the squares.
pub const SHAPES: [Shape; 15] = [
    shape("mini_attn", (2048, 192, 192), (false, false), 24),
    shape("mini_up", (2048, 192, 512), (false, false), 12),
    shape("mini_down", (2048, 512, 192), (false, false), 6),
    shape("mini_head", (2048, 192, 4096), (false, true), 1),
    shape("attn_dx", (2048, 192, 192), (false, true), 24),
    shape("down_dx", (2048, 192, 512), (false, true), 6),
    shape("up_dx", (2048, 512, 192), (false, true), 12),
    shape("head_dx", (2048, 4096, 192), (false, false), 1),
    shape("attn_dw", (192, 2048, 192), (true, false), 24),
    shape("up_dw", (192, 2048, 512), (true, false), 12),
    shape("down_dw", (512, 2048, 192), (true, false), 6),
    shape("head_dw", (4096, 2048, 192), (true, false), 1),
    shape("square_1024", (1024, 1024, 1024), (false, false), 0),
    shape("square_2048", (2048, 2048, 2048), (false, false), 0),
    shape("square_4096", (4096, 4096, 4096), (false, false), 0),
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
    /// What could not be measured, and why.
    pub notes: Vec<String>,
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

    /// The kernels that were timed, in the order of their first row.
    pub fn kernels(&self) -> Vec<&'static str> {
        let mut names = Vec::new();
        for row in &self.rows {
            if !names.contains(&row.kernel) {
                names.push(row.kernel);
            }
        }
        names
    }

    /// The milliseconds `kernel` would take for the matrix products of one training step, or
    /// `None` if it has no right answer for one of them.
    pub fn step_ms(&self, kernel: &str) -> Option<f64> {
        SHAPES
            .iter()
            .filter(|s| s.per_step > 0)
            .map(|s| {
                let row = self.rows.iter().find(|r| r.shape == s.label && r.kernel == kernel)?;
                row.correct().then_some(row.ms * f64::from(s.per_step))
            })
            .sum()
    }

    /// A table for a person.
    pub fn text(&self) -> String {
        let mut page = format!(
            "device: {} (compute capability {}.{})\n",
            self.device, self.capability.0, self.capability.1
        );
        page.push_str(
            "shape          kernel       ms/product   GFLOP/s   error     CPU GFLOP/s   x CPU\n",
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
                    "{:<14} {:<12} {:>10.3} {:>9.0}   {:<8}  {:>11}   {}{}\n",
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
        let steps: Vec<(&str, f64)> =
            self.kernels().into_iter().filter_map(|k| Some((k, self.step_ms(k)?))).collect();
        if !steps.is_empty() {
            page.push_str("the matrix products of one Mini training step on one card:\n");
            for (kernel, ms) in steps {
                page.push_str(&format!("  {kernel:<12} {ms:>8.1} ms\n"));
            }
        }
        for note in &self.notes {
            page.push_str(&format!("note: {note}\n"));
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
            (
                "step".to_string(),
                Value::Array(
                    self.kernels()
                        .into_iter()
                        .filter_map(|k| {
                            Some(Value::Object(vec![
                                ("kernel".to_string(), Value::String(k.to_string())),
                                ("ms".to_string(), num(self.step_ms(k)?)),
                            ]))
                        })
                        .collect(),
                ),
            ),
            (
                "notes".to_string(),
                Value::Array(self.notes.iter().map(|n| Value::String(n.clone())).collect()),
            ),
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
            notes: Vec::new(),
        }
    }

    #[test]
    fn flops_are_two_for_each_term_of_the_product() {
        assert_eq!(shape("x", (2, 3, 4), (false, false), 0).flops(), 48.0);
        assert_eq!(SHAPES[12].flops(), 2.0 * 1024.0 * 1024.0 * 1024.0);
        assert_eq!(gflops(2e9, 0.5), 4.0);
        assert!(SHAPES.iter().all(|s| s.m > 0 && s.k > 0 && s.n > 0));
        let mut labels: Vec<&str> = SHAPES.iter().map(|s| s.label).collect();
        labels.sort_unstable();
        labels.dedup();
        assert_eq!(labels.len(), SHAPES.len());
    }

    #[test]
    fn the_shapes_of_a_step_are_those_of_the_mini_model() {
        let config = midman_model_config::Preset::Mini.config(4096);
        let (d, f, v, layers) =
            (config.d_model, config.d_ff, config.vocab_size, config.n_layers as u32);
        assert_eq!(config.n_kv_heads, config.n_heads, "the keys are as wide as the queries");
        let get = |label: &str| *SHAPES.iter().find(|s| s.label == label).unwrap();
        let sizes = |label: &str| {
            let s = get(label);
            ((s.m, s.k, s.n), (s.a_t, s.b_t), s.per_step)
        };
        let rows = 2048;
        // Forward: q, k, v and o; gate and up; down; the output, against the tied embedding.
        assert_eq!(sizes("mini_attn"), ((rows, d, d), (false, false), 4 * layers));
        assert_eq!(sizes("mini_up"), ((rows, d, f), (false, false), 2 * layers));
        assert_eq!(sizes("mini_down"), ((rows, f, d), (false, false), layers));
        assert_eq!(sizes("mini_head"), ((rows, d, v), (false, true), 1));
        // Backward, to the inputs: by the transpose of each weight.
        assert_eq!(sizes("attn_dx"), ((rows, d, d), (false, true), 4 * layers));
        assert_eq!(sizes("down_dx"), ((rows, d, f), (false, true), layers));
        assert_eq!(sizes("up_dx"), ((rows, f, d), (false, true), 2 * layers));
        assert_eq!(sizes("head_dx"), ((rows, v, d), (false, false), 1));
        // Backward, to the weights: the transpose of the input by the gradient.
        assert_eq!(sizes("attn_dw"), ((d, rows, d), (true, false), 4 * layers));
        assert_eq!(sizes("up_dw"), ((d, rows, f), (true, false), 2 * layers));
        assert_eq!(sizes("down_dw"), ((f, rows, d), (true, false), layers));
        assert_eq!(sizes("head_dw"), ((v, rows, d), (true, false), 1));
        // The two gradients of a layer cost what its forward products do.
        let total: f64 = SHAPES.iter().map(|s| s.flops() * f64::from(s.per_step)).sum();
        assert_eq!(total, 3.0 * 14_092_861_440.0);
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
        let small = shape("s", (32, 16, 8), (false, false), 0);
        assert!(cpu_gflops(&small).unwrap().unwrap() > 0.0);
        let big = SHAPES[14];
        assert!(big.flops() / 1e9 > CPU_MAX_GFLOP);
        assert_eq!(cpu_gflops(&big).unwrap(), None);
        // The 2048 square is 17 billion operations, under the limit; 2 x 4096 x 4096 x 1024 is above.
        assert!(SHAPES[13].flops() / 1e9 < CPU_MAX_GFLOP);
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
    fn a_steps_time_is_every_product_as_often_as_the_step_runs_it() {
        let mut f = findings();
        // Not every shape of a step is there, so there is no total.
        assert_eq!(f.step_ms("regtile"), None);
        f.rows = SHAPES.iter().map(|s| row(s.label, "one", 1.0, 0.0)).collect();
        f.rows.extend(SHAPES.iter().map(|s| Row { ms: 0.5, ..row(s.label, "two", 2.0, 0.0) }));
        // 24 + 12 + 6 + 1 + 24 + 6 + 12 + 1 + 24 + 12 + 6 + 1 products, the squares in none.
        assert_eq!(f.step_ms("one"), Some(129.0));
        assert_eq!(f.step_ms("two"), Some(64.5));
        assert_eq!(f.kernels(), ["one", "two"]);
        let text = f.text();
        assert!(
            text.contains("one Mini training step on one card:\n  one             129.0 ms\n  two              64.5 ms\n"),
            "{text}"
        );
        let json = midman_tools::json::parse(&midman_tools::json::to_json(&f.json())).unwrap();
        let steps = json.get("step").and_then(Value::as_array).unwrap();
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[1].get("kernel").and_then(Value::as_str), Some("two"));
        assert_eq!(steps[1].get("ms").and_then(Value::as_f64), Some(64.5));
        // One wrong answer in a step's shape takes that kernel's total away, and only its.
        f.rows[0].error = 1.0;
        assert_eq!(f.step_ms("one"), None);
        assert_eq!(f.step_ms("two"), Some(64.5));
        // A wrong square changes nothing: no step runs it.
        f.rows[0].error = 0.0;
        f.rows[12].error = 1.0;
        assert_eq!(f.step_ms("one"), Some(129.0));
    }

    #[test]
    fn a_note_is_in_the_text_and_the_json() {
        let mut f = findings();
        f.notes.push("cuBLAS was not there".to_string());
        assert!(f.text().ends_with("note: cuBLAS was not there\n"), "{}", f.text());
        let json = midman_tools::json::parse(&midman_tools::json::to_json(&f.json())).unwrap();
        let notes = json.get("notes").and_then(Value::as_array).unwrap();
        assert_eq!(notes[0].as_str(), Some("cuBLAS was not there"));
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
