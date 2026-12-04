// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/kernels_host.rs"
// ============================================================================
//! Runs every CUDA kernel on the CPU before a GPU is spent on it.
//!
//! The kernels are plain CUDA C, so with a few macros a C++ compiler builds them: `__global__`
//! is nothing, `__shared__` is `static`, `threadIdx` and `blockIdx` are per-thread variables, and
//! `__syncthreads()` is a barrier. The harness starts a real thread for every CUDA thread of a
//! block, block after block, calls the kernel and compares the product with a reference worked
//! out in `double`, on sizes that do not divide the tiles (so the edges are tested) and on
//! one that does. A kernel that gets the tiling, the edges or a barrier wrong fails here.
//!
//! The test needs a C++ compiler (`c++` or `g++`) and skips, saying so, where there is none.

use midman_gpu::kernels::KERNELS;
use std::path::PathBuf;
use std::process::Command;

const HARNESS: &str = r#"
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <functional>

struct dim3 { unsigned x, y, z; };
static __thread dim3 threadIdx;
static __thread dim3 blockIdx;
static dim3 blockDim;
static dim3 gridDim;
static pthread_barrier_t barrier_;
#define __global__
#define __shared__ static
#define __syncthreads() pthread_barrier_wait(&barrier_)

KERNEL_SOURCES

struct Job { unsigned tx, ty, bx, by; std::function<void()>* body; };

static void* thread_main(void* p) {
    Job* job = (Job*)p;
    threadIdx.x = job->tx; threadIdx.y = job->ty; threadIdx.z = 0;
    blockIdx.x = job->bx; blockIdx.y = job->by; blockIdx.z = 0;
    (*job->body)();
    return nullptr;
}

// Runs `body` for every thread of every block of the grid, one block at a time.
static void launch(unsigned gx, unsigned gy, unsigned bx, unsigned by, std::function<void()> body) {
    blockDim.x = bx; blockDim.y = by; blockDim.z = 1;
    gridDim.x = gx; gridDim.y = gy; gridDim.z = 1;
    unsigned threads = bx * by;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 256 * 1024);
    for (unsigned y = 0; y < gy; y++) {
        for (unsigned x = 0; x < gx; x++) {
            pthread_barrier_init(&barrier_, nullptr, threads);
            std::vector<pthread_t> ids(threads);
            std::vector<Job> jobs(threads);
            for (unsigned t = 0; t < threads; t++) {
                jobs[t] = Job{t % bx, t / bx, x, y, &body};
                if (pthread_create(&ids[t], &attr, thread_main, &jobs[t]) != 0) { printf("cannot start a thread\n"); exit(2); }
            }
            for (unsigned t = 0; t < threads; t++) pthread_join(ids[t], nullptr);
            pthread_barrier_destroy(&barrier_);
        }
    }
}

typedef void (*Kernel)(const float*, const float*, float*, int, int, int);

static unsigned long long state = 88172645463325252ULL;
static float next_float() {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return (float)((state >> 11) & 0xFFFFFF) / 8388608.0f - 1.0f;
}

int main() {
    struct Case { int m, k, n; };
    std::vector<Case> cases = {{1,1,1},{5,7,3},{37,53,29},{64,64,64},{100,17,130},{33,70,65},{2,200,3}};
    struct Entry { const char* name; Kernel fn; unsigned bx, by, tile_n, tile_m; };
    std::vector<Entry> entries = { KERNEL_ENTRIES };
    int failures = 0;
    for (auto& e : entries) {
        double worst = 0;
        for (auto& c : cases) {
            std::vector<float> a(c.m * c.k), b(c.k * c.n), out(c.m * c.n, -12345.0f);
            for (auto& v : a) v = next_float();
            for (auto& v : b) v = next_float();
            unsigned gx = (c.n + e.tile_n - 1) / e.tile_n, gy = (c.m + e.tile_m - 1) / e.tile_m;
            launch(gx, gy, e.bx, e.by, [&]() { e.fn(a.data(), b.data(), out.data(), c.m, c.k, c.n); });
            for (int i = 0; i < c.m; i++) {
                for (int j = 0; j < c.n; j++) {
                    double want = 0;
                    for (int t = 0; t < c.k; t++) want += (double)a[i * c.k + t] * (double)b[t * c.n + j];
                    double got = out[i * c.n + j];
                    double err = std::fabs(got - want) / (1.0 + std::fabs(want));
                    if (err > worst) worst = err;
                }
            }
        }
        printf("%s worst %.3e\n", e.name, worst);
        if (worst > 1e-4) failures++;
    }
    return failures;
}
"#;

fn compiler() -> Option<&'static str> {
    ["c++", "g++"].into_iter().find(|c| Command::new(c).arg("--version").output().is_ok())
}

fn workdir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("midman-gpu-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// The harness with these kernels in it.
fn harness(kernels: &[(&str, &str, u32, u32, u32, u32, &str)]) -> String {
    let sources: Vec<String> = kernels.iter().map(|k| k.6.to_string()).collect();
    let entries: Vec<String> = kernels
        .iter()
        .map(|(name, entry, bx, by, tn, tm, _)| {
            format!("{{\"{name}\", {entry}, {bx}, {by}, {tn}, {tm}}}")
        })
        .collect();
    HARNESS
        .replace("KERNEL_SOURCES", &sources.join("\n"))
        .replace("KERNEL_ENTRIES", &entries.join(", "))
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

fn all_kernels() -> Vec<(&'static str, &'static str, u32, u32, u32, u32, &'static str)> {
    KERNELS
        .iter()
        .map(|k| (k.name, k.entry, k.block.0, k.block.1, k.tile_n, k.tile_m, k.source))
        .collect()
}

#[test]
fn every_kernel_computes_the_product_on_sizes_that_do_and_do_not_divide_the_tiles() {
    let Some((ok, text)) = run_harness("all", &harness(&all_kernels())) else { return };
    for k in KERNELS {
        assert!(text.contains(&format!("{} worst", k.name)), "{} did not run:\n{text}", k.name);
    }
    assert!(ok, "a kernel is wrong:\n{text}");
}

#[test]
fn the_harness_notices_a_kernel_that_drops_the_last_partial_tile() {
    // The tiled kernel that rounds the number of tiles down leaves out the end of every row
    // whose length does not divide the tile: a wrong answer here must be seen, or the test
    // above proves nothing.
    let broken = KERNELS[1].source.replace("(k + TILE - 1) / TILE", "k / TILE");
    assert_ne!(broken, KERNELS[1].source);
    let kernels = [("tiled", KERNELS[1].entry, 32, 32, 32, 32, broken.as_str())];
    let Some((ok, text)) = run_harness("broken", &harness(&kernels)) else { return };
    assert!(!ok, "a broken kernel passed:\n{text}");
    // It is the sizes that do not divide the tile that show it: the worst error is large.
    let worst: f64 = text.split_whitespace().nth(2).and_then(|w| w.parse().ok()).unwrap();
    assert!(worst > 0.01, "{text}");
}

#[test]
fn the_harness_notices_a_kernel_that_skips_a_barrier() {
    // Without the second barrier a fast thread overwrites the shared tile while a slow one is
    // still reading it: the answer must come out wrong, on at least one of many runs.
    let broken = KERNELS[2].source.replacen("__syncthreads();\n    }", "}", 1);
    assert_ne!(broken, KERNELS[2].source);
    let kernels = [("regtile", KERNELS[2].entry, 16, 16, 64, 64, broken.as_str())];
    let mut caught = false;
    for _ in 0..6 {
        let Some((ok, _)) = run_harness("nobarrier", &harness(&kernels)) else { return };
        if !ok {
            caught = true;
            break;
        }
    }
    assert!(caught, "a kernel without its closing barrier passed six runs");
}
