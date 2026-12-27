// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tpu.md, section "tests/cpu_plugin.rs"
// ============================================================================
//! The whole probe against a real PJRT plugin. Skipped unless `MIDMAN_PJRT_PLUGIN` names one
//! (a CPU plugin is enough), so the ordinary test run needs no plugin.

use midman_tools::json::{parse, Value};

#[test]
fn a_real_plugin_compiles_runs_and_computes_the_right_numbers() {
    let Ok(plugin) = std::env::var("MIDMAN_PJRT_PLUGIN") else {
        eprintln!("MIDMAN_PJRT_PLUGIN is not set: skipped");
        return;
    };
    let args: Vec<String> = [
        "probe",
        "--plugin",
        &plugin,
        "--gflop",
        "0.4",
        "--repeat",
        "2",
        "--only",
        "small,mini-ff-up",
        "--json",
    ]
    .iter()
    .map(|a| (*a).to_string())
    .collect();
    let (mut out, mut err) = (Vec::new(), Vec::new());
    let code = midman_tpu::run(&args, &mut out, &mut err);
    let (out, err) = (String::from_utf8(out).unwrap(), String::from_utf8(err).unwrap());
    assert_eq!(code, 0, "{out}\n{err}");
    let report = parse(out.trim()).unwrap();
    assert_eq!(report.get("ok").and_then(Value::as_bool), Some(true));
    assert!(report.get("devices").and_then(Value::as_i64).unwrap() >= 1);
    let rows = report.get("results").and_then(Value::as_array).unwrap();
    assert_eq!(rows.len(), 4);
    for row in rows {
        assert_eq!(row.get("correct").and_then(Value::as_bool), Some(true), "{row:?}");
        // The rate is the operations of all the iterations over the time.
        let number = |key: &str| row.get(key).and_then(Value::as_f64).unwrap();
        let done = 2.0 * number("rows") * number("inner") * number("cols") * number("iterations");
        assert!((number("gflops") * number("seconds") * 1e9 / done - 1.0).abs() < 1e-6, "{row:?}");
    }
    // `small` does 37.7 million operations a time: 0.4 GFLOP is 11 iterations.
    assert_eq!(rows[0].get("iterations").and_then(Value::as_i64), Some(11));
}
