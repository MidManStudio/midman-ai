// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "probe.rs"
// ============================================================================
//! Runs every shape in every precision on the first device of a plugin and times it.

use crate::pjrt::{Client, Plugin};
use crate::programs::{self, Precision, Shape};
use std::time::Instant;

/// The values the matrices are filled with; exact in bf16, so the check holds there too.
const A: f64 = 0.5;
const B: f64 = 0.25;

/// What to run.
#[derive(Debug, Clone, PartialEq)]
pub struct Settings {
    /// About how many billion operations one timed run does.
    pub gflop: f64,
    /// Timed runs of each program; the middle time is reported.
    pub repeat: u32,
    /// The sizes to run.
    pub shapes: Vec<Shape>,
}

/// The result of one program.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// The sizes of the product.
    pub shape: Shape,
    /// How the inputs were multiplied.
    pub precision: Precision,
    /// Products in one timed run.
    pub iterations: u32,
    /// The middle of the timed runs.
    pub seconds: f64,
    /// Billions of operations a second.
    pub gflops: f64,
    /// Whether the first element of the first run was what the program computes.
    pub correct: bool,
}

/// What the device is and what it did.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The platform the plugin names, such as `tpu`.
    pub platform: String,
    /// The API version of the plugin, `(major, minor)`.
    pub api: (i32, i32),
    /// Devices the process can address.
    pub devices: usize,
    /// One row for each program.
    pub rows: Vec<Row>,
}

/// The middle value of the times (the upper middle for an even number).
pub fn median(times: &mut [f64]) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// Whether `got` is `want` to within a part in a thousand.
pub fn close_to(got: f32, want: f64) -> bool {
    (f64::from(got) - want).abs() <= want.abs() * 1e-3
}

/// Runs the probe; `progress` is called with each row as it is done.
///
/// # Errors
///
/// The device or the compiler refuses something; the message says what.
pub fn run(
    plugin: &Plugin,
    settings: &Settings,
    progress: &mut dyn FnMut(&Row),
) -> Result<Report, String> {
    let client = Client::new(plugin)?;
    let mut report = Report {
        platform: client.platform()?,
        api: plugin.version(),
        devices: client.devices(),
        rows: Vec::new(),
    };
    for &shape in &settings.shapes {
        let a =
            client.upload(&vec![A as f32; shape.rows * shape.inner], shape.rows, shape.inner)?;
        let b =
            client.upload(&vec![B as f32; shape.inner * shape.cols], shape.inner, shape.cols)?;
        for precision in [Precision::Fast, Precision::Exact] {
            let iterations = programs::iterations(shape, settings.gflop);
            let program = client.compile(&programs::program(shape, precision, iterations))?;
            // The first run is not timed: it includes what is done once.
            let first = program.run(&[&a, &b])?.read(shape.rows * shape.cols)?;
            let correct = close_to(first[0], programs::expected(shape, iterations, A, B));
            let mut times = Vec::new();
            for _ in 0..settings.repeat.max(1) {
                let start = Instant::now();
                program.run(&[&a, &b])?;
                times.push(start.elapsed().as_secs_f64());
            }
            let seconds = median(&mut times);
            let gflops = programs::flops(shape, iterations) / seconds.max(1e-9) / 1e9;
            let row = Row { shape, precision, iterations, seconds, gflops, correct };
            progress(&row);
            report.rows.push(row);
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_middle_time_is_taken() {
        assert_eq!(median(&mut [3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 3.0);
        assert_eq!(median(&mut [5.0]), 5.0);
    }

    #[test]
    fn a_value_is_right_within_a_part_in_a_thousand() {
        assert!(close_to(100.0, 100.0));
        assert!(close_to(100.09, 100.0));
        assert!(!close_to(100.2, 100.0));
        assert!(!close_to(99.8, 100.0));
        assert!(!close_to(f32::NAN, 100.0));
    }
}
