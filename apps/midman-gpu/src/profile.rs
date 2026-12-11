// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "profile.rs"
// ============================================================================
//! Where the time of a step goes: a [`Device`] that wraps another and, while it is recording,
//! waits for the device after every launch and adds the time to the kernel that was launched.
//!
//! A card runs launches behind the host's back, so the time of a launch call says nothing; the
//! wait after it does. Waiting after every launch makes a step slower (each wait costs the
//! driver's latency, tens of microseconds), so the recorded steps are not the speed of a normal
//! step: the table is for the shares and the time per launch, and the `check` reports the normal
//! step's time beside it. When it is not recording the wrapper only passes everything on.

use crate::device::{Arg, Device, Kernel};
use crate::ops::Launch;
use midman_foundation::Result;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::time::{Duration, Instant};

/// The row of the uploads, after those of the kernels.
const UPLOAD: usize = Kernel::ALL.len();
/// The row of the downloads.
const DOWNLOAD: usize = Kernel::ALL.len() + 1;
/// Every row: the kernels, the uploads, the downloads.
const ROWS: usize = Kernel::ALL.len() + 2;

/// What a row is called.
fn label(row: usize) -> &'static str {
    match row {
        UPLOAD => "(upload)",
        DOWNLOAD => "(download)",
        _ => Kernel::ALL[row].name(),
    }
}

/// The launches of one kernel and the time they took.
#[derive(Debug, Clone, Copy, Default)]
struct Row {
    count: u64,
    time: Duration,
}

/// What the wrapper and its recorder share.
#[derive(Debug)]
struct State {
    on: Cell<bool>,
    rows: RefCell<[Row; ROWS]>,
}

impl State {
    fn add(&self, row: usize, time: Duration) {
        let mut rows = self.rows.borrow_mut();
        rows[row].count += 1;
        rows[row].time += time;
    }
}

/// One line of the table: a kernel (or the uploads, or the downloads) and what it cost.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// The kernel's name in the source, or `(upload)` or `(download)`.
    pub name: &'static str,
    /// How many times it ran while recording.
    pub launches: u64,
    /// The seconds those launches took, each with the wait after it.
    pub seconds: f64,
}

/// A device that is another one, with a recorder beside it.
#[derive(Debug)]
pub struct Profiled<D: Device> {
    inner: D,
    state: Rc<State>,
}

/// The handle that starts and stops the recording and reads the table.
#[derive(Debug, Clone)]
pub struct Recorder {
    state: Rc<State>,
}

impl<D: Device> Profiled<D> {
    /// Wraps `inner`. It records nothing until [`Recorder::start`].
    pub fn new(inner: D) -> (Profiled<D>, Recorder) {
        let state =
            Rc::new(State { on: Cell::new(false), rows: RefCell::new([Row::default(); ROWS]) });
        (Profiled { inner, state: Rc::clone(&state) }, Recorder { state })
    }
}

impl Recorder {
    /// Empties the table and starts recording.
    pub fn start(&self) {
        *self.state.rows.borrow_mut() = [Row::default(); ROWS];
        self.state.on.set(true);
    }

    /// Stops recording; the table stays.
    pub fn stop(&self) {
        self.state.on.set(false);
    }

    /// What was recorded: the rows that ran, the longest first (a tie in the order of the
    /// source).
    pub fn lines(&self) -> Vec<Line> {
        let rows = self.state.rows.borrow();
        let mut lines: Vec<Line> = (0..ROWS)
            .filter(|i| rows[*i].count > 0)
            .map(|i| Line {
                name: label(i),
                launches: rows[i].count,
                seconds: rows[i].time.as_secs_f64(),
            })
            .collect();
        lines.sort_by(|a, b| b.seconds.total_cmp(&a.seconds));
        lines
    }
}

impl<D: Device> Device for Profiled<D> {
    type Buffer = D::Buffer;

    fn alloc_f32(&mut self, n: usize) -> Result<D::Buffer> {
        self.inner.alloc_f32(n)
    }

    fn alloc_i32(&mut self, n: usize) -> Result<D::Buffer> {
        self.inner.alloc_i32(n)
    }

    fn alloc_f64(&mut self, n: usize) -> Result<D::Buffer> {
        self.inner.alloc_f64(n)
    }

    fn upload_f32(&mut self, buffer: &mut D::Buffer, data: &[f32]) -> Result<()> {
        let started = Instant::now();
        self.inner.upload_f32(buffer, data)?;
        self.record(UPLOAD, started)
    }

    fn upload_i32(&mut self, buffer: &mut D::Buffer, data: &[i32]) -> Result<()> {
        let started = Instant::now();
        self.inner.upload_i32(buffer, data)?;
        self.record(UPLOAD, started)
    }

    fn upload_f64(&mut self, buffer: &mut D::Buffer, data: &[f64]) -> Result<()> {
        let started = Instant::now();
        self.inner.upload_f64(buffer, data)?;
        self.record(UPLOAD, started)
    }

    fn download_f32(&mut self, buffer: &D::Buffer, out: &mut [f32]) -> Result<()> {
        let started = Instant::now();
        self.inner.download_f32(buffer, out)?;
        self.record(DOWNLOAD, started)
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, D::Buffer>],
    ) -> Result<()> {
        if !self.state.on.get() {
            return self.inner.launch(kernel, launch, args);
        }
        let started = Instant::now();
        self.inner.launch(kernel, launch, args)?;
        self.inner.finish()?;
        self.state.add(kernel as usize, started.elapsed());
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        self.inner.finish()
    }
}

impl<D: Device> Profiled<D> {
    /// Adds the time since `started` to `row` if the recording is on. A copy has waited for the
    /// device already, so there is nothing more to wait for.
    fn record(&self, row: usize, started: Instant) -> Result<()> {
        if self.state.on.get() {
            self.state.add(row, started.elapsed());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops;

    /// A device that does nothing, takes a known time over a launch and counts what it is asked.
    #[derive(Default)]
    struct Fake {
        launches: Vec<Kernel>,
        finished: usize,
        uploads: usize,
        downloads: usize,
        pause: Duration,
        fail_launch: bool,
    }

    impl Device for Fake {
        type Buffer = ();

        fn alloc_f32(&mut self, _n: usize) -> Result<()> {
            Ok(())
        }

        fn alloc_i32(&mut self, _n: usize) -> Result<()> {
            Ok(())
        }

        fn alloc_f64(&mut self, _n: usize) -> Result<()> {
            Ok(())
        }

        fn upload_f32(&mut self, _b: &mut (), _d: &[f32]) -> Result<()> {
            self.uploads += 1;
            Ok(())
        }

        fn upload_i32(&mut self, _b: &mut (), _d: &[i32]) -> Result<()> {
            self.uploads += 1;
            Ok(())
        }

        fn upload_f64(&mut self, _b: &mut (), _d: &[f64]) -> Result<()> {
            self.uploads += 1;
            Ok(())
        }

        fn download_f32(&mut self, _b: &(), _o: &mut [f32]) -> Result<()> {
            self.downloads += 1;
            Ok(())
        }

        fn launch(&mut self, kernel: Kernel, _l: Launch, _a: &[Arg<'_, ()>]) -> Result<()> {
            if self.fail_launch {
                return Err(midman_foundation::Error::invalid("the launch failed"));
            }
            self.launches.push(kernel);
            std::thread::sleep(self.pause);
            Ok(())
        }

        fn finish(&mut self) -> Result<()> {
            self.finished += 1;
            Ok(())
        }
    }

    fn geometry() -> Launch {
        Launch { grid: (1, 1, 1), block: (1, 1, 1) }
    }

    #[test]
    fn nothing_is_recorded_or_waited_for_until_the_recording_starts() {
        let (mut device, recorder) = Profiled::new(Fake::default());
        device.launch(Kernel::Matmul, geometry(), &[]).unwrap();
        device.upload_f32(&mut (), &[]).unwrap();
        device.download_f32(&(), &mut []).unwrap();
        assert!(recorder.lines().is_empty());
        assert_eq!((device.inner.launches.len(), device.inner.finished), (1, 0));
        assert_eq!((device.inner.uploads, device.inner.downloads), (1, 1));
    }

    #[test]
    fn a_recorded_launch_waits_and_its_wait_is_added_to_its_kernel() {
        let fake = Fake { pause: Duration::from_millis(3), ..Fake::default() };
        let (mut device, recorder) = Profiled::new(fake);
        recorder.start();
        device.launch(Kernel::Matmul, geometry(), &[]).unwrap();
        device.launch(Kernel::Matmul, geometry(), &[]).unwrap();
        device.launch(Kernel::AttnFwd, geometry(), &[]).unwrap();
        recorder.stop();
        assert_eq!(device.inner.finished, 3);
        let lines = recorder.lines();
        assert_eq!(
            lines.iter().map(|l| (l.name, l.launches)).collect::<Vec<_>>(),
            [("matmul", 2), ("attn_fwd", 1)]
        );
        assert!(lines[0].seconds >= 0.006 && lines[1].seconds >= 0.003, "{lines:?}");
        assert!(lines[0].seconds < 0.5, "{lines:?}");
        // Stopped: nothing more is added or waited for.
        device.launch(Kernel::Matmul, geometry(), &[]).unwrap();
        assert_eq!(device.inner.finished, 3);
        assert_eq!(recorder.lines()[0].launches, 2);
    }

    #[test]
    fn copies_are_recorded_under_their_own_names_and_start_empties_the_table() {
        let (mut device, recorder) = Profiled::new(Fake::default());
        recorder.start();
        device.upload_f32(&mut (), &[]).unwrap();
        device.upload_i32(&mut (), &[]).unwrap();
        device.upload_f64(&mut (), &[]).unwrap();
        device.download_f32(&(), &mut []).unwrap();
        let counts: Vec<(&str, u64)> =
            recorder.lines().iter().map(|l| (l.name, l.launches)).collect();
        assert!(
            counts.contains(&("(upload)", 3)) && counts.contains(&("(download)", 1)),
            "{counts:?}"
        );
        recorder.start();
        assert!(recorder.lines().is_empty());
    }

    #[test]
    fn the_longest_comes_first_and_every_kernel_has_its_own_row() {
        let (mut device, recorder) = Profiled::new(Fake::default());
        recorder.start();
        for kernel in Kernel::ALL {
            device.launch(kernel, geometry(), &[]).unwrap();
        }
        let lines = recorder.lines();
        assert_eq!(lines.len(), Kernel::ALL.len());
        let mut names: Vec<&str> = lines.iter().map(|l| l.name).collect();
        names.sort_unstable();
        let mut want: Vec<&str> = ops::ENTRIES.to_vec();
        want.sort_unstable();
        assert_eq!(names, want);
        assert!(lines.windows(2).all(|w| w[0].seconds >= w[1].seconds));
        // The row labels are the entries, in order, then the two copies.
        for (i, kernel) in Kernel::ALL.iter().enumerate() {
            assert_eq!(label(i), kernel.name());
        }
        assert_eq!((label(UPLOAD), label(DOWNLOAD)), ("(upload)", "(download)"));
        assert_eq!(ROWS, Kernel::ALL.len() + 2);
    }

    #[test]
    fn a_launch_that_fails_is_not_recorded_and_the_error_comes_through() {
        let fake = Fake { fail_launch: true, ..Fake::default() };
        let (mut device, recorder) = Profiled::new(fake);
        recorder.start();
        let e = device.launch(Kernel::Add, geometry(), &[]).unwrap_err();
        assert!(e.to_string().contains("the launch failed"), "{e}");
        assert!(recorder.lines().is_empty());
        assert_eq!(device.inner.finished, 0);
    }

    #[test]
    fn finish_is_passed_on() {
        let (mut device, _) = Profiled::new(Fake::default());
        device.finish().unwrap();
        assert_eq!(device.inner.finished, 1);
    }
}
