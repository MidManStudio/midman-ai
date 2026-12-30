// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/kernels_host.rs"
// ============================================================================
//! Runs the probe's CUDA kernels on the CPU before a GPU is spent on them.
//!
//! The kernels are plain CUDA C, so with a few macros a C++ compiler builds them: `__global__`
//! is nothing, `__shared__` is `static`, `float4` is a struct of four floats, `atomicAdd` takes a
//! lock, `threadIdx` and `blockIdx` are per-thread variables and `__syncthreads()` is a barrier.
//! The harness starts a real thread for every CUDA thread of a block, block after block, over the
//! grid `Kernel::grid` gives (and over grids cut along `k` by hand), calls the kernel and compares
//! the product with a reference worked out in `double`: on sizes that do and do not divide the
//! tiles, with each operand stored by rows and by columns, and with and without `beta`.
//!
//! The kernel the training step runs (`train`) is not here: `tests/ops_host.rs` runs it.
//!
//! The test needs a C++ compiler (`c++` or `g++`) and skips, saying so, where there is none.

use midman_gpu::kernels::{strides, Kernel, KERNELS};
use std::path::PathBuf;
use std::process::Command;

const HARNESS: &str = r#"
#include <pthread.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>

struct dim3 { unsigned x, y, z; };
struct alignas(16) float4 { float x, y, z, w; };
static __thread dim3 threadIdx;
static __thread dim3 blockIdx;
static dim3 blockDim;
static dim3 gridDim;
static pthread_barrier_t barrier_;
static pthread_mutex_t atomic_ = PTHREAD_MUTEX_INITIALIZER;
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __syncthreads() pthread_barrier_wait(&barrier_)
static void atomicAdd(float* p, float v) {
    pthread_mutex_lock(&atomic_);
    *p += v;
    pthread_mutex_unlock(&atomic_);
}

KERNEL_SOURCES

typedef void (*Fn)(const float*, const float*, float*, int, int, int, int, int, int, int, float);

struct Job { unsigned tx, ty, bx, by, bz; Fn fn; const float* a; const float* b; float* c; const int* s; float beta; };

static void* thread_main(void* p) {
    Job* j = (Job*)p;
    threadIdx.x = j->tx; threadIdx.y = j->ty; threadIdx.z = 0;
    blockIdx.x = j->bx; blockIdx.y = j->by; blockIdx.z = j->bz;
    const int* s = j->s;
    j->fn(j->a, j->b, j->c, s[0], s[1], s[2], s[3], s[4], s[5], s[6], j->beta);
    return nullptr;
}

// One case: the sizes, how the operands are stored and their strides, beta, and the grid.
struct Case { int m, k, n, at, bt, a_rs, a_cs, b_rs, b_cs; float beta; unsigned gx, gy, gz; };

// `n` floats that end where a page nobody may touch begins (up to 12 bytes short of it, so that
// they start on 16 bytes): a kernel that reads or writes past its matrix stops the program.
struct Guarded {
    float* p; void* base; size_t len;
    explicit Guarded(size_t n) {
        size_t page = (size_t)sysconf(_SC_PAGESIZE);
        size_t bytes = (n * 4 + 15) / 16 * 16;
        size_t pages = (bytes + page - 1) / page;
        len = (pages + 1) * page;
        base = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED || mprotect((char*)base + pages * page, page, PROT_NONE) != 0) { printf("no guard page\\n"); exit(2); }
        p = (float*)((char*)base + pages * page - bytes);
    }
    ~Guarded() { munmap(base, len); }
};

static unsigned long long state = 88172645463325252ULL;
static float next_float() {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (float)((state >> 11) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

// The largest error of `fn` on a case, divided by one plus the size of the right number.
static double run(Fn fn, unsigned bx, unsigned by, const Case& t) {
    int m = t.m, k = t.k, n = t.n;
    // The operands as they are (by rows), then as the case stores them.
    std::vector<float> a(m * k), b(k * n), before(m * n);
    Guarded ga(m * k), gb(k * n), gc(m * n);
    float* sa = ga.p;
    float* sb = gb.p;
    float* c = gc.p;
    for (auto& v : a) v = next_float();
    for (auto& v : b) v = next_float();
    for (int i = 0; i < m; i++)
        for (int l = 0; l < k; l++) sa[t.at ? l * m + i : i * k + l] = a[i * k + l];
    for (int l = 0; l < k; l++)
        for (int j = 0; j < n; j++) sb[t.bt ? j * k + l : l * n + j] = b[l * n + j];
    for (auto& v : before) v = next_float();
    // A kernel may not read c when beta is 0 (so it holds rubbish), except that a grid cut
    // along k only adds into c, which the launcher has then cleared or scaled.
    for (int i = 0; i < m * n; i++) c[i] = t.gz > 1 ? t.beta * before[i] : (t.beta != 0.0f ? before[i] : NAN);
    int sizes[7] = { m, k, n, t.a_rs, t.a_cs, t.b_rs, t.b_cs };

    blockDim.x = bx; blockDim.y = by; blockDim.z = 1;
    gridDim.x = t.gx; gridDim.y = t.gy; gridDim.z = t.gz;
    unsigned threads = bx * by;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256 * 1024);
    for (unsigned z = 0; z < t.gz; z++) {
        for (unsigned y = 0; y < t.gy; y++) {
            for (unsigned x = 0; x < t.gx; x++) {
                pthread_barrier_init(&barrier_, nullptr, threads);
                std::vector<pthread_t> ids(threads);
                std::vector<Job> jobs(threads);
                for (unsigned i = 0; i < threads; i++) {
                    blockIdx.x = x;
                    jobs[i] = Job{i % bx, i / bx, x, y, z, fn, sa, sb, c, sizes, t.beta};
                    if (pthread_create(&ids[i], &attr, thread_main, &jobs[i]) != 0) { printf("cannot start a thread\\n"); exit(2); }
                }
                for (unsigned i = 0; i < threads; i++) pthread_join(ids[i], nullptr);
                pthread_barrier_destroy(&barrier_);
            }
        }
    }
    double worst = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double want = t.beta != 0.0f ? (double)t.beta * (double)before[i * n + j] : 0.0;
            for (int l = 0; l < k; l++) want += (double)a[i * k + l] * (double)b[l * n + j];
            double err = std::fabs(c[i * n + j] - want) / (1.0 + std::fabs(want));
            if (std::isnan(err)) err = 1e30;
            if (err > worst) worst = err;
        }
    }
    return worst;
}

int main() {
    int failures = 0;
KERNEL_RUNS
    return failures;
}
"#;

/// `(m, k, n, a_t, b_t, beta, layers)`; `layers` 0 takes the grid the kernel gives, any other
/// number cuts `k` into that many, for kernels that may be cut.
type Case = (usize, usize, usize, bool, bool, f32, u32);

const CASES: &[Case] = &[
    // Sizes that do and do not divide the tiles and the steps of k.
    (1, 1, 1, false, false, 0.0, 0),
    (5, 7, 3, false, false, 0.0, 0),
    (37, 53, 29, false, false, 0.0, 0),
    (64, 64, 64, false, false, 0.0, 0),
    (100, 17, 130, false, false, 0.0, 0),
    (2, 200, 3, false, false, 0.0, 0),
    (130, 32, 140, false, false, 0.5, 0),
    // Operands stored by columns, with sizes that leave the 16-byte loads unaligned too.
    (132, 48, 68, true, false, 0.0, 0),
    (132, 48, 68, false, true, 0.0, 0),
    (68, 36, 132, true, true, 0.5, 0),
    (37, 53, 29, true, false, 0.0, 0),
    (37, 53, 29, false, true, 0.0, 0),
    // Cut along k by the kernel's own rule (k of 600 gives two layers).
    (68, 600, 72, true, false, 0.0, 0),
    // Cut by hand: more layers than there are steps of k, so some have nothing to do.
    (37, 53, 29, false, false, 0.0, 3),
    (64, 64, 64, true, false, 0.5, 2),
    (20, 33, 70, false, true, 0.0, 7),
];

/// The grid for a case, or `None` where the case cuts `k` and the kernel may not.
fn grid(kernel: &Kernel, case: &Case) -> Option<(u32, u32, u32)> {
    let (m, k, n, .., layers) = *case;
    let (x, y, z) = kernel.grid(m, k, n);
    match layers {
        0 => Some((x, y, z)),
        _ => kernel.split.then_some((x, y, layers)),
    }
}

fn compiler() -> Option<&'static str> {
    ["c++", "g++"].into_iter().find(|c| Command::new(c).arg("--version").output().is_ok())
}

fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("midman-gpu-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The harness with these kernels in it, each run on `cases`.
fn harness(kernels: &[Kernel], cases: &[Case]) -> String {
    // Two entries of the table may share a source, which may be in the file only once.
    let mut sources: Vec<&str> = Vec::new();
    for k in kernels {
        if !sources.contains(&k.source) {
            sources.push(k.source);
        }
    }
    let mut runs = String::new();
    for k in kernels {
        let list: Vec<String> = cases
            .iter()
            .filter_map(|case| {
                let (x, y, z) = grid(k, case)?;
                let &(m, kk, n, a_t, b_t, beta, _) = case;
                let (at, bt) = (u8::from(a_t), u8::from(b_t));
                let [a_rs, a_cs, b_rs, b_cs] = strides(m, kk, n, a_t, b_t);
                Some(format!(
                    "{{{m}, {kk}, {n}, {at}, {bt}, {a_rs}, {a_cs}, {b_rs}, {b_cs}, {beta:?}f, {x}, {y}, {z}}}"
                ))
            })
            .collect();
        runs.push_str(&format!(
            "    {{\n        static const Case cases[] = {{ {} }};\n        double worst = 0;\n        \
             for (const Case& t : cases) {{ double e = run({}, {}, {}, t); if (e > worst) worst = e; }}\n        \
             printf(\"{} worst %.3e\\n\", worst);\n        if (worst > 1e-4) failures++;\n    }}\n",
            list.join(", "),
            k.entry,
            k.block.0,
            k.block.1,
            k.name,
        ));
    }
    HARNESS.replace("KERNEL_SOURCES", &sources.join("\n")).replace("KERNEL_RUNS", &runs)
}

fn run_harness(name: &str, source: &str) -> Option<(bool, String)> {
    let cxx = compiler().or_else(|| {
        eprintln!("skipping {name}: no C++ compiler (c++ or g++) on the path");
        None
    })?;
    let dir = workdir(name);
    let src = dir.join("harness.cpp");
    let bin = dir.join("harness");
    std::fs::write(&src, source).unwrap();
    let built = Command::new(cxx)
        .args(["-O1", "-std=c++17", "-pthread", "-w", "-o"])
        .arg(&bin)
        .arg(&src)
        .output()
        .unwrap();
    assert!(
        built.status.success(),
        "the kernels did not compile as C++:\n{}",
        String::from_utf8_lossy(&built.stderr)
    );
    let ran = Command::new(&bin).output().unwrap();
    let text = String::from_utf8_lossy(&ran.stdout).to_string();
    let _ = std::fs::remove_dir_all(&dir);
    Some((ran.status.success(), text))
}

/// The kernels of the probe that are not the training step's own.
fn pipelined() -> Vec<Kernel> {
    KERNELS.iter().copied().filter(|k| k.name != "train").collect()
}

#[test]
fn every_kernel_computes_the_product_however_the_operands_are_stored_and_cut() {
    let kernels = pipelined();
    assert_eq!(kernels.len(), 4);
    let Some((ok, text)) = run_harness("all", &harness(&kernels, CASES)) else { return };
    for k in kernels {
        assert!(text.contains(&format!("{} worst", k.name)), "{} did not run:\n{text}", k.name);
    }
    assert!(ok, "a kernel is wrong:\n{text}");
}

/// `pipe44` with one piece of its source changed, run on `cases`: whether it passed.
fn broken(name: &str, from: &str, to: &str, cases: &[Case]) -> Option<(bool, String)> {
    let kernel = *KERNELS.iter().find(|k| k.name == "pipe44").unwrap();
    let source = kernel.source.replacen(from, to, 1);
    assert_ne!(source, kernel.source, "`{from}` is not in the kernel");
    let kernel = Kernel { source: Box::leak(source.into_boxed_str()), ..kernel };
    run_harness(name, &harness(&[kernel], cases))
}

#[test]
fn the_harness_notices_a_kernel_that_drops_the_last_partial_step_of_k() {
    // A wrong answer must be seen, or the test above proves nothing.
    let Some((ok, text)) = broken("short", "t < kend; t += BK", "t + BK <= kend; t += BK", CASES)
    else {
        return;
    };
    assert!(!ok, "a broken kernel passed:\n{text}");
    let worst: f64 = text.split_whitespace().nth(2).and_then(|w| w.parse().ok()).unwrap();
    assert!(worst > 0.01, "{text}");
}

#[test]
fn the_harness_notices_a_kernel_that_skips_the_barrier_between_its_two_buffers() {
    // Without it a fast thread overwrites a buffer a slow one is still reading: the answer
    // must come out wrong on at least one of a few runs. Several steps of k give the race room.
    let cases: &[Case] = &[(64, 400, 64, false, false, 0.0, 1)];
    let mut caught = false;
    for _ in 0..6 {
        let run = broken("nobarrier", "__syncthreads();\n        now ^= 1;", "now ^= 1;", cases);
        let Some((ok, _)) = run else { return };
        if !ok {
            caught = true;
            break;
        }
    }
    assert!(caught, "a kernel without its barrier passed six runs");
}
