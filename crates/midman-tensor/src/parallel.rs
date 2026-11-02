// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-tensor.md, section "parallel.rs"
// ============================================================================
//! Splitting work over threads without changing a single result.
//!
//! The work of this crate that can be shared is of one shape: a block of rows, each row
//! computed on its own from inputs that are only read. [`par_rows`] cuts such a block into
//! runs of whole rows and gives each run to a thread. Every row is computed by the same code
//! in the same order whatever the number of threads, so the numbers that come out are the
//! same bits for 1 thread and for 64. Nothing is summed across threads.
//!
//! The number of threads is a process-wide setting, [`set_threads`], that starts at 1, so a
//! program that never calls it runs exactly as before. Work too small to pay for starting
//! a thread stays on the calling thread.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering};

/// The most threads one operation is given.
const MAX_THREADS: usize = 256;

/// Work below this many multiply-adds (or about as many exponentials, see the callers) is not
/// worth the cost of starting a thread, which is a few tens of microseconds.
pub(crate) const MIN_PARALLEL_WORK: usize = 1 << 18;

static THREADS: AtomicUsize = AtomicUsize::new(1);

thread_local! {
    /// A setting for this thread only, set by [`with_threads`]; 0 means none.
    static OVERRIDE: Cell<usize> = const { Cell::new(0) };
}

/// Sets how many threads one operation may use (clamped to 1 through 256). The default is 1.
///
/// Results are bit-identical for every value, so changing it only changes how fast things run.
pub fn set_threads(threads: usize) {
    THREADS.store(threads.clamp(1, MAX_THREADS), Ordering::Relaxed);
}

/// How many threads one operation may use on this thread right now.
pub fn threads() -> usize {
    match OVERRIDE.with(Cell::get) {
        0 => THREADS.load(Ordering::Relaxed),
        n => n,
    }
}

/// The number of threads the machine offers (1 if it cannot say).
pub fn available_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Runs `f` with [`threads`] returning `threads` (clamped to 1 through 256) on the calling
/// thread, then puts the old setting back, also if `f` panics. It does not touch other
/// threads or the process-wide setting, so tests and benchmarks can compare thread counts
/// side by side.
pub fn with_threads<R>(threads: usize, f: impl FnOnce() -> R) -> R {
    struct Restore(usize);
    impl Drop for Restore {
        fn drop(&mut self) {
            OVERRIDE.with(|cell| cell.set(self.0));
        }
    }
    let previous = OVERRIDE.with(|cell| cell.replace(threads.clamp(1, MAX_THREADS)));
    let _restore = Restore(previous);
    f()
}

/// Calls `f(first_row, rows)` on runs of whole rows of `data` (each `row_len` long), at most
/// `threads` runs, as even as possible, in row order. With one run, or with less than
/// `min_work` of work in all (`work_per_row` times the number of rows), `f(0, data)` is called
/// once on the calling thread.
///
/// `f` must compute each row from the row's own index and read-only inputs, and write only
/// its rows; then the output does not depend on `threads`. A run executes with the thread
/// setting at 1, so a call to [`par_rows`] inside `f` stays on its own thread.
pub(crate) fn par_rows_with<T, F>(
    threads: usize,
    min_work: usize,
    data: &mut [T],
    row_len: usize,
    work_per_row: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    if row_len == 0 {
        f(0, data);
        return;
    }
    debug_assert_eq!(data.len() % row_len, 0, "par_rows: data is not whole rows");
    let rows = data.len() / row_len;
    let runs = threads.min(rows);
    if runs <= 1 || rows.saturating_mul(work_per_row) < min_work {
        f(0, data);
        return;
    }
    let (base, extra) = (rows / runs, rows % runs);
    std::thread::scope(|scope| {
        let mut rest = data;
        let mut first_row = 0;
        let mut own = None;
        for run in 0..runs {
            let take = base + usize::from(run < extra);
            let (head, tail) = rest.split_at_mut(take * row_len);
            rest = tail;
            if run == 0 {
                own = Some((first_row, head));
            } else {
                let f = &f;
                let start = first_row;
                scope.spawn(move || with_threads(1, || f(start, head)));
            }
            first_row += take;
        }
        if let Some((start, head)) = own {
            with_threads(1, || f(start, head));
        }
    });
}

/// [`par_rows_with`] with the current [`threads`] and the usual minimum of work.
pub(crate) fn par_rows<T, F>(data: &mut [T], row_len: usize, work_per_row: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    par_rows_with(threads(), MIN_PARALLEL_WORK, data, row_len, work_per_row, f);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// Held by the tests that read or change the process-wide setting, so they do not meet.
    static GLOBAL_SETTING: Mutex<()> = Mutex::new(());

    /// Sets the process-wide thread count for a test and puts the old one back.
    struct GlobalThreads(usize);

    impl GlobalThreads {
        fn set(threads: usize) -> Self {
            let old = super::THREADS.swap(threads, Ordering::Relaxed);
            GlobalThreads(old)
        }
    }

    impl Drop for GlobalThreads {
        fn drop(&mut self) {
            super::THREADS.store(self.0, Ordering::Relaxed);
        }
    }

    /// Records every call as `(first_row, rows)`.
    fn calls(
        threads: usize,
        min_work: usize,
        rows: usize,
        work_per_row: usize,
    ) -> Vec<(usize, usize)> {
        let mut data = vec![0u32; rows * 3];
        let log = Mutex::new(Vec::new());
        par_rows_with(threads, min_work, &mut data, 3, work_per_row, |first, block| {
            log.lock().unwrap().push((first, block.len() / 3));
            for (i, row) in block.chunks_exact_mut(3).enumerate() {
                for v in row.iter_mut() {
                    *v = (first + i) as u32 + 1;
                }
            }
        });
        // Every row was written once, by the call that was given its index.
        for (r, row) in data.chunks_exact(3).enumerate() {
            assert_eq!(row, [r as u32 + 1; 3], "row {r}");
        }
        let mut log = log.into_inner().unwrap();
        log.sort_unstable();
        log
    }

    #[test]
    fn one_thread_or_little_work_is_one_call_on_everything() {
        assert_eq!(calls(1, 0, 10, 1000), [(0, 10)]);
        assert_eq!(calls(8, 1000, 10, 99), [(0, 10)]); // 990 < 1000
        assert_eq!(calls(8, 0, 1, 1000), [(0, 1)]);
        assert_eq!(calls(8, 0, 0, 1000), [(0, 0)]);
    }

    #[test]
    fn rows_are_cut_as_evenly_as_possible_in_order() {
        assert_eq!(calls(4, 0, 10, 1), [(0, 3), (3, 3), (6, 2), (8, 2)]);
        assert_eq!(calls(3, 0, 9, 1), [(0, 3), (3, 3), (6, 3)]);
        assert_eq!(calls(8, 0, 3, 1), [(0, 1), (1, 1), (2, 1)]);
        assert_eq!(calls(2, 0, 7, 1), [(0, 4), (4, 3)]);
    }

    #[test]
    fn work_exactly_at_the_minimum_is_shared() {
        assert_eq!(calls(2, 1000, 10, 100).len(), 2); // 1000 is not below 1000
        assert_eq!(calls(2, 1001, 10, 100).len(), 1);
    }

    #[test]
    fn every_row_is_written_once_for_many_shapes() {
        for threads in [1, 2, 3, 5, 8, 16] {
            for rows in [0, 1, 2, 3, 7, 16, 17, 100] {
                let log = calls(threads, 0, rows, 1);
                let covered: usize = log.iter().map(|&(_, n)| n).sum();
                assert_eq!(covered, rows, "threads {threads}, rows {rows}");
                assert!(log.len() <= threads.max(1));
            }
        }
    }

    #[test]
    fn a_zero_row_length_is_one_call() {
        let mut data: Vec<f32> = Vec::new();
        let log = Mutex::new(0);
        par_rows_with(4, 0, &mut data, 0, 1, |_, _| *log.lock().unwrap() += 1);
        assert_eq!(*log.lock().unwrap(), 1);
    }

    #[test]
    fn a_run_sees_one_thread_so_nested_calls_stay_put() {
        // With the process-wide setting at 3, a run on a spawned thread or on the caller's
        // thread must still see 1, or a nested call would start threads inside threads.
        let _lock = GLOBAL_SETTING.lock().unwrap();
        let _setting = GlobalThreads::set(3);
        let seen = Mutex::new(Vec::new());
        let mut data = vec![0u8; 8];
        par_rows_with(4, 0, &mut data, 1, 1, |_, _| seen.lock().unwrap().push(threads()));
        assert_eq!(*seen.lock().unwrap(), [1, 1, 1, 1]);
    }

    #[test]
    fn with_threads_sets_and_restores_on_this_thread_only() {
        let _lock = GLOBAL_SETTING.lock().unwrap();
        let outside = threads();
        with_threads(5, || {
            assert_eq!(threads(), 5);
            with_threads(2, || assert_eq!(threads(), 2));
            assert_eq!(threads(), 5);
            // Another thread sees the process-wide setting, not this override.
            let other = std::thread::spawn(threads).join().unwrap();
            assert_eq!(other, outside);
        });
        assert_eq!(threads(), outside);
        with_threads(0, || assert_eq!(threads(), 1));
        with_threads(100_000, || assert_eq!(threads(), 256));
    }

    #[test]
    fn with_threads_restores_after_a_panic() {
        let _lock = GLOBAL_SETTING.lock().unwrap();
        let outside = threads();
        let result = std::panic::catch_unwind(|| with_threads(7, || panic!("boom")));
        assert!(result.is_err());
        assert_eq!(threads(), outside);
    }

    #[test]
    fn the_machine_offers_at_least_one_thread() {
        assert!(available_threads() >= 1);
    }

    #[test]
    fn a_panic_in_a_run_reaches_the_caller() {
        let result = std::panic::catch_unwind(|| {
            let mut data = vec![0u8; 8];
            par_rows_with(4, 0, &mut data, 1, 1, |first, _| assert_ne!(first, 4, "boom"));
        });
        assert!(result.is_err());
    }
}
