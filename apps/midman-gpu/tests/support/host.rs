// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/support/host.rs"
// ============================================================================
//! The host device: a C++ program built from the kernel source that runs each launch thread by
//! thread on the CPU, as it is told over a pipe. Shared by the tests that run a training step
//! without a card (`step_host.rs`, `train_host.rs`); each includes it with `#[path]`.

#![allow(dead_code)]

use midman_foundation::Error;
use midman_gpu::device::{check_args, parameters, Arg, ArgKind, Device, Kernel};
use midman_gpu::ops::{self, Launch};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;

const SERVER: &str = r#"
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <functional>

struct dim3 { unsigned x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
static __thread dim3 threadIdx;
static __thread dim3 blockIdx;
static dim3 blockDim;
static dim3 gridDim;
static pthread_barrier_t barrier_;
static pthread_mutex_t atomic_lock = PTHREAD_MUTEX_INITIALIZER;
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() pthread_barrier_wait(&barrier_)
static float atomicAdd(float* p, float v) {
    pthread_mutex_lock(&atomic_lock); float old = *p; *p = old + v; pthread_mutex_unlock(&atomic_lock); return old;
}
static double atomicAdd(double* p, double v) {
    pthread_mutex_lock(&atomic_lock); double old = *p; *p = old + v; pthread_mutex_unlock(&atomic_lock); return old;
}

KERNEL_SOURCE

struct Job { unsigned tx, ty, bx, by, bz; std::function<void()>* body; };
static void* thread_main(void* p) {
    Job* job = (Job*)p;
    threadIdx.x = job->tx; threadIdx.y = job->ty; threadIdx.z = 0;
    blockIdx.x = job->bx; blockIdx.y = job->by; blockIdx.z = job->bz;
    (*job->body)();
    return nullptr;
}
static void launch(unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, std::function<void()> body) {
    blockDim.x = bx; blockDim.y = by; blockDim.z = 1;
    gridDim.x = gx; gridDim.y = gy; gridDim.z = gz;
    unsigned threads = bx * by;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 512 * 1024);
    for (unsigned at = 0; at < gy * gz; at++) {
        unsigned y = at % gy, z = at / gy;
        for (unsigned x = 0; x < gx; x++) {
            pthread_barrier_init(&barrier_, nullptr, threads);
            std::vector<pthread_t> ids(threads);
            std::vector<Job> jobs(threads);
            for (unsigned t = 0; t < threads; t++) {
                jobs[t] = Job{t % bx, t / bx, x, y, z, &body};
                if (pthread_create(&ids[t], &attr, thread_main, &jobs[t]) != 0) { fprintf(stderr, "cannot start a thread\n"); exit(2); }
            }
            for (unsigned t = 0; t < threads; t++) pthread_join(ids[t], nullptr);
            pthread_barrier_destroy(&barrier_);
        }
    }
}

static float f32_of(unsigned long long s) { unsigned u = (unsigned)s; float f; memcpy(&f, &u, 4); return f; }

static std::vector<std::vector<unsigned char>> mems;

static void dispatch(unsigned k, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, const unsigned long long* S) {
    switch (k) {
DISPATCH
    default: fprintf(stderr, "no kernel %u\n", k); exit(2);
    }
}

static void need(void* p, size_t n) { if (fread(p, 1, n, stdin) != n) exit(0); }
static unsigned char u8() { unsigned char v; need(&v, 1); return v; }
static unsigned u32() { unsigned v; need(&v, 4); return v; }
static unsigned long long u64() { unsigned long long v; need(&v, 8); return v; }
static void ack() { unsigned char z = 0; fwrite(&z, 1, 1, stdout); fflush(stdout); }

int main() {
    for (;;) {
        int c = fgetc(stdin);
        if (c == EOF || c == 'Q') return 0;
        if (c == 'A') {
            unsigned size = u32();
            unsigned long long n = u64();
            mems.push_back(std::vector<unsigned char>(n * size + size, 0));
            // Every buffer has one more element than asked for, so a write past the end is seen.
            unsigned id = (unsigned)mems.size() - 1;
            fwrite(&id, 4, 1, stdout); fflush(stdout);
        } else if (c == 'U') {
            unsigned id = u32();
            std::vector<unsigned char>& m = mems.at(id);
            unsigned long long n = u64();
            need(m.data(), n);
            ack();
        } else if (c == 'D') {
            unsigned id = u32();
            unsigned long long n = u64();
            fwrite(mems.at(id).data(), 1, n, stdout); fflush(stdout);
        } else if (c == 'G') {
            // The guard: the bytes after the first n of buffer id.
            unsigned id = u32();
            unsigned long long n = u64();
            unsigned size = u32();
            const std::vector<unsigned char>& m = mems.at(id);
            int ok = 1;
            for (unsigned i = 0; i < size; i++) if (m[n + i] != 0) ok = 0;
            unsigned char z = (unsigned char)ok; fwrite(&z, 1, 1, stdout); fflush(stdout);
        } else if (c == 'L') {
            unsigned k = u32();
            unsigned gx = u32(), gy = u32(), gz = u32(), bx = u32(), by = u32();
            unsigned count = u32();
            std::vector<unsigned long long> S(count);
            for (unsigned i = 0; i < count; i++) {
                unsigned char tag = u8();
                unsigned long long v = u64();
                S[i] = tag == 0 ? (unsigned long long)mems.at((size_t)v).data() : v;
            }
            dispatch(k, gx, gy, gz, bx, by, S.data());
            ack();
        } else {
            fprintf(stderr, "bad command %d\n", c); return 2;
        }
    }
}
"#;

/// The C++ `case` that unpacks a launch of `kernel` as the kernel's own declaration says.
fn dispatch_case(kernel: Kernel) -> String {
    let args: Vec<String> = parameters(kernel)
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, p)| match p.kind {
            ArgKind::Buffer => format!("({})S[{i}]", p.ctype),
            ArgKind::I32 => format!("(int)S[{i}]"),
            ArgKind::I64 => format!("(long long)S[{i}]"),
            ArgKind::F32 => format!("f32_of(S[{i}])"),
        })
        .collect();
    format!(
        "    case {}: launch(gx, gy, gz, bx, by, [&]() {{ {}({}); }}); break;\n",
        kernel as usize,
        kernel.name(),
        args.join(", ")
    )
}

fn server_binary() -> Option<&'static PathBuf> {
    static BUILT: OnceLock<Option<PathBuf>> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            let cxx = ["c++", "g++"]
                .into_iter()
                .find(|c| Command::new(c).arg("--version").output().is_ok());
            let Some(cxx) = cxx else {
                eprintln!("skipping the step tests: no C++ compiler (c++ or g++) on the path");
                return None;
            };
            let dir = std::env::temp_dir().join(format!("midman-gpu-step-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let cases: String = Kernel::ALL.iter().map(|&k| dispatch_case(k)).collect();
            let source = SERVER.replace("KERNEL_SOURCE", ops::SOURCE).replace("DISPATCH", &cases);
            std::fs::write(dir.join("server.cpp"), source).unwrap();
            let exe = dir.join("server");
            let built = Command::new(cxx)
                .args(["-O1", "-std=c++17", "-pthread", "-o"])
                .arg(&exe)
                .arg(dir.join("server.cpp"))
                .output()
                .unwrap();
            assert!(
                built.status.success(),
                "the server does not build:\n{}",
                String::from_utf8_lossy(&built.stderr)
            );
            Some(exe)
        })
        .as_ref()
}

/// A buffer of the host device: its number in the server and what it holds.
pub struct HostBuffer {
    pub(crate) id: u32,
    pub(crate) elements: usize,
    pub(crate) size: usize,
}

/// A device that runs the kernel source on the CPU in a separate process.
pub struct HostDevice {
    child: Child,
    to: ChildStdin,
    from: ChildStdout,
    buffers: Vec<(u32, usize, usize)>,
    /// How many kernels were launched.
    pub launches: usize,
}

impl HostDevice {
    /// Builds the server (once per test process) and starts it; `None` where there is no C++ compiler.
    pub fn start() -> Option<HostDevice> {
        let exe = server_binary()?;
        let mut child = Command::new(exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("the server starts");
        let to = child.stdin.take().unwrap();
        let from = child.stdout.take().unwrap();
        Some(HostDevice { child, to, from, buffers: Vec::new(), launches: 0 })
    }

    fn send(&mut self, bytes: &[u8]) -> midman_foundation::Result<()> {
        self.to
            .write_all(bytes)
            .and_then(|()| self.to.flush())
            .map_err(|e| Error::invalid(format!("the server is gone: {e}")))
    }

    fn read(&mut self, n: usize) -> midman_foundation::Result<Vec<u8>> {
        let mut bytes = vec![0u8; n];
        self.from
            .read_exact(&mut bytes)
            .map_err(|e| Error::invalid(format!("the server did not answer: {e}")))?;
        Ok(bytes)
    }

    fn alloc(&mut self, size: usize, n: usize) -> midman_foundation::Result<HostBuffer> {
        let mut command = vec![b'A'];
        command.extend((size as u32).to_le_bytes());
        command.extend((n as u64).to_le_bytes());
        self.send(&command)?;
        let id = u32::from_le_bytes(self.read(4)?.try_into().unwrap());
        self.buffers.push((id, n, size));
        Ok(HostBuffer { id, elements: n, size })
    }

    fn upload(
        &mut self,
        buffer: &HostBuffer,
        bytes: &[u8],
        count: usize,
    ) -> midman_foundation::Result<()> {
        if count != buffer.elements {
            return Err(Error::invalid(format!(
                "an upload of {count} numbers into a buffer of {}",
                buffer.elements
            )));
        }
        let mut command = vec![b'U'];
        command.extend(buffer.id.to_le_bytes());
        command.extend((bytes.len() as u64).to_le_bytes());
        command.extend(bytes);
        self.send(&command)?;
        self.read(1).map(|_| ())
    }

    /// Whether every buffer still has its zeroed guard element after the last one asked for.
    pub fn guards_intact(&mut self) -> bool {
        let buffers = self.buffers.clone();
        buffers.into_iter().all(|(id, n, size)| {
            let mut command = vec![b'G'];
            command.extend(id.to_le_bytes());
            command.extend(((n * size) as u64).to_le_bytes());
            command.extend((size as u32).to_le_bytes());
            self.send(&command).unwrap();
            self.read(1).unwrap()[0] == 1
        })
    }
}

impl Drop for HostDevice {
    fn drop(&mut self) {
        let _ = self.to.write_all(b"Q");
        let _ = self.child.wait();
    }
}

impl Device for HostDevice {
    type Buffer = HostBuffer;

    fn alloc_f32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.alloc(4, n)
    }

    fn alloc_i32(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.alloc(4, n)
    }

    fn alloc_f64(&mut self, n: usize) -> midman_foundation::Result<HostBuffer> {
        self.alloc(8, n)
    }

    fn upload_f32(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[f32],
    ) -> midman_foundation::Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload(buffer, &bytes, data.len())
    }

    fn upload_i32(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[i32],
    ) -> midman_foundation::Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload(buffer, &bytes, data.len())
    }

    fn upload_f64(
        &mut self,
        buffer: &mut HostBuffer,
        data: &[f64],
    ) -> midman_foundation::Result<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.upload(buffer, &bytes, data.len())
    }

    fn download_f32(
        &mut self,
        buffer: &HostBuffer,
        out: &mut [f32],
    ) -> midman_foundation::Result<()> {
        if out.len() != buffer.elements || buffer.size != 4 {
            return Err(Error::invalid("a download into an array of another length"));
        }
        let mut command = vec![b'D'];
        command.extend(buffer.id.to_le_bytes());
        command.extend(((out.len() * 4) as u64).to_le_bytes());
        self.send(&command)?;
        let bytes = self.read(out.len() * 4)?;
        for (o, chunk) in out.iter_mut().zip(bytes.chunks(4)) {
            *o = f32::from_le_bytes(chunk.try_into().unwrap());
        }
        Ok(())
    }

    fn launch(
        &mut self,
        kernel: Kernel,
        launch: Launch,
        args: &[Arg<'_, HostBuffer>],
    ) -> midman_foundation::Result<()> {
        check_args(kernel, args)?;
        let mut command = vec![b'L'];
        for v in [
            kernel as u32,
            launch.grid.0,
            launch.grid.1,
            launch.grid.2,
            launch.block.0,
            launch.block.1,
            args.len() as u32,
        ] {
            command.extend(v.to_le_bytes());
        }
        for arg in args {
            let (tag, value): (u8, u64) = match arg {
                Arg::Buffer(b) => (0, u64::from(b.id)),
                Arg::I32(v) => (1, i64::from(*v) as u64),
                Arg::I64(v) => (2, *v as u64),
                Arg::F32(v) => (3, u64::from(v.to_bits())),
            };
            command.push(tag);
            command.extend(value.to_le_bytes());
        }
        self.send(&command)?;
        self.launches += 1;
        self.read(1).map(|_| ())
    }
}
