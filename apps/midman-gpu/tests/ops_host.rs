// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "tests/ops_host.rs"
// ============================================================================
//! Runs every training kernel of `ops.rs` on the CPU and compares it with the CPU model.
//!
//! The kernels are plain CUDA C, so with a few macros a C++ compiler builds them (see
//! `kernels_host.rs`): a real thread for every CUDA thread of a block, block after block. Here
//! the inputs are made in Rust, written to a file, run by a small C++ driver that launches the
//! kernels with the geometry `ops.rs` gives, and read back. What each kernel should write is
//! worked out with the CPU model's own operations (`rms_norm`, `RotaryTables`,
//! `causal_attention`, `silu`, `cross_entropy`, `AdamW`, `clip_global_norm`) and their gradients
//! from the autograd, not with a second copy of the formulas. A kernel that gets an index, an
//! edge, a stride, a barrier or a derivative wrong fails here.
//!
//! The test needs a C++ compiler (`c++` or `g++`) and skips, saying so, where there is none.

use midman_foundation::Rng;
use midman_gpu::ops::{self, Launch};
use midman_nn::{causal_attention, rms_norm, RotaryTables};
use midman_optim::{clip_global_norm, global_norm, AdamW};
use midman_tensor::{Parameter, Tensor};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

const DRIVER: &str = r#"
#include <pthread.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <map>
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
                if (pthread_create(&ids[t], &attr, thread_main, &jobs[t]) != 0) { printf("cannot start a thread\n"); exit(2); }
            }
            for (unsigned t = 0; t < threads; t++) pthread_join(ids[t], nullptr);
            pthread_barrier_destroy(&barrier_);
        }
    }
}

struct Buf { unsigned kind; std::vector<unsigned char> raw; };
static std::map<std::string, Buf> bufs;
static float* F(const std::string& n) { return (float*)bufs.at(n).raw.data(); }
static int* I(const std::string& n) { return (int*)bufs.at(n).raw.data(); }
static double* D(const std::string& n) { return (double*)bufs.at(n).raw.data(); }
// Launches with the geometry (gx, gy, gz, bx, by, bz) the test put in the buffer `g`.
static void run(const std::string& g, std::function<void()> body) {
    int* a = I(g);
    launch(a[0], a[1], a[2], a[3], a[4], body);
}

int main(int argc, char** argv) {
    if (argc != 4) { printf("usage: driver op in out\n"); return 2; }
    std::string op = argv[1];
    FILE* in = fopen(argv[2], "rb");
    if (!in) { printf("no input\n"); return 2; }
    unsigned count;
    if (fread(&count, 4, 1, in) != 1) return 2;
    std::vector<std::string> order;
    for (unsigned i = 0; i < count; i++) {
        unsigned nlen, kind; unsigned long long n;
        if (fread(&nlen, 4, 1, in) != 1) return 2;
        std::string name(nlen, ' ');
        if (fread(&name[0], 1, nlen, in) != nlen) return 2;
        if (fread(&kind, 4, 1, in) != 1 || fread(&n, 8, 1, in) != 1) return 2;
        Buf b; b.kind = kind; b.raw.resize(n * (kind == 2 ? 8 : 4));
        if (n && fread(b.raw.data(), 1, b.raw.size(), in) != b.raw.size()) return 2;
        bufs[name] = b; order.push_back(name);
    }
    fclose(in);

    if (op == "matmul") {
        int* p = I("p");
        run("g0", [&]() { matmul(F("a"), F("b"), F("c"), p[0], p[1], p[2], p[3], p[4], p[5], p[6], F("beta")[0]); });
    } else if (op == "embed") {
        int* p = I("p");
        run("g0", [&]() { embed_fwd(F("table"), I("ids"), F("out"), p[0], p[1]); });
        run("g0", [&]() { embed_bwd(F("dout"), I("ids"), F("dtable"), p[0], p[1]); });
    } else if (op == "rmsnorm") {
        int* p = I("p");
        run("g0", [&]() { rmsnorm_fwd(F("x"), F("w"), F("y"), F("inv"), p[0], p[1], F("eps")[0]); });
        run("g0", [&]() { rmsnorm_bwd_dx(F("x"), F("w"), F("dy"), F("inv"), F("dx"), p[0], p[1]); });
        run("g1", [&]() { rmsnorm_bwd_dw(F("x"), F("dy"), F("inv"), F("dw"), p[0], p[1]); });
    } else if (op == "rope_fwd") {
        int* p = I("p");
        run("g0", [&]() { rope_fwd(F("x"), F("cs"), F("sn"), p[0], p[1], p[2], p[3]); });
    } else if (op == "rope_bwd") {
        int* p = I("p");
        run("g0", [&]() { rope_bwd(F("dx"), F("cs"), F("sn"), p[0], p[1], p[2], p[3]); });
    } else if (op == "attn") {
        int* p = I("p");
        run("g0", [&]() { attn_fwd(F("q"), F("k"), F("v"), F("out"), F("lse"), p[0], p[1], p[2], p[3], p[4]); });
        run("g1", [&]() { attn_bwd_prep(F("dout"), F("out"), F("dsum"), p[0] * p[1] * p[2], p[4]); });
        run("g0", [&]() { attn_bwd_dq(F("q"), F("k"), F("v"), F("dout"), F("lse"), F("dsum"), F("dq"), p[0], p[1], p[2], p[3], p[4]); });
        run("g2", [&]() { attn_bwd_dkv(F("q"), F("k"), F("v"), F("dout"), F("lse"), F("dsum"), F("dk"), F("dv"), p[0], p[1], p[2], p[3], p[4]); });
    } else if (op == "swiglu") {
        long long n = I("p")[0];
        run("g0", [&]() { swiglu_fwd(F("gate"), F("up"), F("act"), n); });
        run("g0", [&]() { swiglu_bwd(F("gate"), F("up"), F("dact"), F("dgate"), F("dup"), n); });
    } else if (op == "elementwise") {
        long long n = I("p")[0];
        run("g0", [&]() { add(F("a"), F("b"), F("c"), n); });
        run("g0", [&]() { add_inplace(F("a2"), F("b"), n); });
        run("g0", [&]() { copy_f(F("a"), F("cp"), n); });
        run("g0", [&]() { zero_f(F("z"), n); });
    } else if (op == "ce") {
        int* p = I("p");
        run("g0", [&]() { ce_fwd_bwd(F("logits"), I("targets"), F("dlogits"), F("row_loss"), p[0], p[1]); });
        run("g1", [&]() { mean_f(F("row_loss"), F("loss"), p[0]); });
    } else if (op == "clip") {
        int* p = I("p");
        run("g0", [&]() { sumsq(F("x0"), (long long)p[0], D("acc")); });
        run("g1", [&]() { sumsq(F("x1"), (long long)p[1], D("acc")); });
        run("g2", [&]() { clip_factor(D("acc"), F("max")[0], F("out")); });
    } else if (op == "adamw") {
        long long n = I("p")[0];
        float* h = F("h");
        run("g0", [&]() { adamw(F("x"), F("g"), F("m"), F("v"), n, F("clip"), h[0], h[1], h[2], h[3], h[4], h[5]); });
    } else {
        printf("unknown op %s\n", op.c_str());
        return 2;
    }

    FILE* out = fopen(argv[3], "wb");
    if (!out) return 2;
    unsigned c = (unsigned)order.size();
    fwrite(&c, 4, 1, out);
    for (auto& name : order) {
        Buf& b = bufs[name];
        unsigned nlen = (unsigned)name.size();
        unsigned long long n = b.raw.size() / (b.kind == 2 ? 8 : 4);
        fwrite(&nlen, 4, 1, out); fwrite(name.data(), 1, nlen, out);
        fwrite(&b.kind, 4, 1, out); fwrite(&n, 8, 1, out);
        fwrite(b.raw.data(), 1, b.raw.size(), out);
    }
    fclose(out);
    return 0;
}
"#;

/// A buffer the driver reads and writes back.
#[derive(Debug, Clone)]
enum Data {
    F(Vec<f32>),
    I(Vec<i32>),
    D(Vec<f64>),
}

fn compiler() -> Option<&'static str> {
    ["c++", "g++"].into_iter().find(|c| Command::new(c).arg("--version").output().is_ok())
}

/// The built driver, made once for the whole process; None if there is no compiler.
fn driver() -> Option<&'static PathBuf> {
    static BUILT: OnceLock<Option<PathBuf>> = OnceLock::new();
    BUILT
        .get_or_init(|| {
            let cxx = compiler().or_else(|| {
                eprintln!("skipping the kernel tests: no C++ compiler (c++ or g++) on the path");
                None
            })?;
            let dir = std::env::temp_dir().join(format!("midman-gpu-ops-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let source = DRIVER.replace("KERNEL_SOURCE", ops::SOURCE);
            std::fs::write(dir.join("driver.cpp"), source).unwrap();
            let exe = dir.join("driver");
            let built = Command::new(cxx)
                .args(["-O1", "-std=c++17", "-pthread", "-o"])
                .arg(&exe)
                .arg(dir.join("driver.cpp"))
                .output()
                .unwrap();
            assert!(
                built.status.success(),
                "the kernels do not build as C++:\n{}",
                String::from_utf8_lossy(&built.stderr)
            );
            Some(exe)
        })
        .as_ref()
}

fn geometry(name: &str, launch: Launch) -> (String, Data) {
    let (g, b) = (launch.grid, launch.block);
    (
        name.to_string(),
        Data::I(vec![g.0 as i32, g.1 as i32, g.2 as i32, b.0 as i32, b.1 as i32, b.2 as i32]),
    )
}

fn floats(name: &str, v: &[f32]) -> (String, Data) {
    (name.to_string(), Data::F(v.to_vec()))
}

fn ints(name: &str, v: &[i32]) -> (String, Data) {
    (name.to_string(), Data::I(v.to_vec()))
}

/// What is put after the last number of every buffer: a kernel that writes past the end of any
/// array overwrites it, and `run_driver` says which.
const GUARD: f32 = 7777.0;

/// Runs `op` of the driver on these buffers and returns all of them as the kernels left them.
/// Every buffer is given one more number than it has, a guard that must still be there after
/// the kernels have run. None if there is no compiler.
fn run_driver(op: &str, inputs: Vec<(String, Data)>) -> Option<HashMap<String, Data>> {
    let exe = driver()?;
    let inputs: Vec<(String, Data)> = inputs
        .into_iter()
        .map(|(name, data)| {
            let data = match data {
                Data::F(mut v) => {
                    v.push(GUARD);
                    Data::F(v)
                }
                Data::I(mut v) => {
                    v.push(GUARD as i32);
                    Data::I(v)
                }
                Data::D(mut v) => {
                    v.push(f64::from(GUARD));
                    Data::D(v)
                }
            };
            (name, data)
        })
        .collect();
    let dir = exe.parent().unwrap();
    let tag = format!("{op}-{:?}", std::thread::current().id()).replace(['(', ')'], "");
    let (infile, outfile) = (dir.join(format!("{tag}.in")), dir.join(format!("{tag}.out")));
    let mut bytes = Vec::new();
    bytes.extend((inputs.len() as u32).to_le_bytes());
    for (name, data) in &inputs {
        bytes.extend((name.len() as u32).to_le_bytes());
        bytes.extend(name.as_bytes());
        let (kind, count) = match data {
            Data::F(v) => (0u32, v.len()),
            Data::I(v) => (1, v.len()),
            Data::D(v) => (2, v.len()),
        };
        bytes.extend(kind.to_le_bytes());
        bytes.extend((count as u64).to_le_bytes());
        match data {
            Data::F(v) => v.iter().for_each(|x| bytes.extend(x.to_le_bytes())),
            Data::I(v) => v.iter().for_each(|x| bytes.extend(x.to_le_bytes())),
            Data::D(v) => v.iter().for_each(|x| bytes.extend(x.to_le_bytes())),
        }
    }
    std::fs::write(&infile, bytes).unwrap();
    let done = Command::new(exe).args([op]).arg(&infile).arg(&outfile).output().unwrap();
    assert!(
        done.status.success(),
        "the driver failed on {op}: {}{}",
        String::from_utf8_lossy(&done.stdout),
        String::from_utf8_lossy(&done.stderr)
    );
    let raw = std::fs::read(&outfile).unwrap();
    let mut at = 0usize;
    let mut take = |n: usize| {
        let s = &raw[at..at + n];
        at += n;
        s.to_vec()
    };
    let count = u32::from_le_bytes(take(4).try_into().unwrap());
    let mut out = HashMap::new();
    for _ in 0..count {
        let nlen = u32::from_le_bytes(take(4).try_into().unwrap()) as usize;
        let name = String::from_utf8(take(nlen)).unwrap();
        let kind = u32::from_le_bytes(take(4).try_into().unwrap());
        let n = u64::from_le_bytes(take(8).try_into().unwrap()) as usize;
        let data = match kind {
            0 => Data::F(
                take(n * 4).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            ),
            1 => Data::I(
                take(n * 4).chunks(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect(),
            ),
            _ => Data::D(
                take(n * 8).chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect(),
            ),
        };
        let (data, guard_kept) = match data {
            Data::F(mut v) => {
                let ok = v.pop() == Some(GUARD);
                (Data::F(v), ok)
            }
            Data::I(mut v) => {
                let ok = v.pop() == Some(GUARD as i32);
                (Data::I(v), ok)
            }
            Data::D(mut v) => {
                let ok = v.pop() == Some(f64::from(GUARD));
                (Data::D(v), ok)
            }
        };
        assert!(guard_kept, "{op}: a kernel wrote past the end of the array {name}");
        out.insert(name, data);
    }
    let _ = std::fs::remove_file(infile);
    let _ = std::fs::remove_file(outfile);
    Some(out)
}

fn f(map: &HashMap<String, Data>, name: &str) -> Vec<f32> {
    match &map[name] {
        Data::F(v) => v.clone(),
        other => panic!("{name} is not floats: {other:?}"),
    }
}

/// Numbers from -1 to 1, the same for the same seed.
fn random(n: usize, seed: u64) -> Vec<f32> {
    let mut rng = Rng::seed_from_u64(seed);
    (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect()
}

/// The largest difference divided by one plus the wanted number's size must be within `tol`.
fn close(what: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{what}: {} numbers, wanted {}", got.len(), want.len());
    let mut worst = 0.0f32;
    let mut at = 0;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let err = (g - w).abs() / (1.0 + w.abs());
        if err.is_nan() || err > worst {
            worst = if err.is_nan() { f32::INFINITY } else { err };
            at = i;
        }
    }
    assert!(
        worst <= tol,
        "{what}: worst difference {worst:e} at {at} (got {}, wanted {})",
        got[at],
        want[at]
    );
}

fn tensor(v: &[f32], shape: &[usize]) -> Tensor {
    Tensor::from_vec(v.to_vec(), shape).unwrap()
}

#[test]
fn the_matrix_product_is_right_for_every_layout_every_edge_and_with_or_without_accumulating() {
    if driver().is_none() {
        return;
    }
    // The last two have a k long enough for the launch to cut it into layers.
    let sizes = [
        (1, 1, 1),
        (5, 7, 3),
        (37, 53, 29),
        (64, 64, 64),
        (100, 17, 130),
        (33, 70, 65),
        (37, 512, 29),
        (68, 600, 72),
    ];
    assert_eq!(ops::matmul(68, 600, 72, 1.0).0.grid.2, 2);
    for (case, &(m, k, n)) in sizes.iter().enumerate() {
        for (trans_a, trans_b) in [(false, false), (false, true), (true, false), (true, true)] {
            for beta in [0.0f32, 0.5, 1.0] {
                let seed = (case * 10) as u64 + 1;
                let a = random(m * k, seed);
                let b = random(k * n, seed + 1);
                // c starts as nonsense that must not be read when beta is 0.
                let (launch, zero_first) = ops::matmul(m, k, n, beta);
                let c0: Vec<f32> =
                    if beta == 0.0 { vec![f32::NAN; m * n] } else { random(m * n, seed + 2) };
                // What the step does before a cut product with a beta of 0.
                let given = if zero_first { vec![0.0; m * n] } else { c0.clone() };
                // a' is m x k and b' is k x n; `a` and `b` hold them stored as they are or transposed.
                let a_at = |r: usize, i: usize| if trans_a { a[i * m + r] } else { a[r * k + i] };
                let b_at = |i: usize, j: usize| if trans_b { b[j * k + i] } else { b[i * n + j] };
                let (a_rs, a_cs) = if trans_a { (1, m) } else { (k, 1) };
                let (b_rs, b_cs) = if trans_b { (1, k) } else { (n, 1) };
                let mut want = vec![0.0f32; m * n];
                for r in 0..m {
                    for j in 0..n {
                        let dot: f64 =
                            (0..k).map(|i| f64::from(a_at(r, i)) * f64::from(b_at(i, j))).sum();
                        let old = if beta == 0.0 {
                            0.0
                        } else {
                            f64::from(beta) * f64::from(c0[r * n + j])
                        };
                        want[r * n + j] = (dot + old) as f32;
                    }
                }
                let out = run_driver(
                    "matmul",
                    vec![
                        floats("a", &a),
                        floats("b", &b),
                        floats("c", &given),
                        floats("beta", &[beta]),
                        ints(
                            "p",
                            &[
                                m as i32,
                                k as i32,
                                n as i32,
                                a_rs as i32,
                                a_cs as i32,
                                b_rs as i32,
                                b_cs as i32,
                            ],
                        ),
                        geometry("g0", launch),
                    ],
                )
                .unwrap();
                close(
                    &format!("matmul {m}x{k}x{n} transposed a {trans_a} b {trans_b} beta {beta}"),
                    &f(&out, "c"),
                    &want,
                    2e-4,
                );
            }
        }
    }
}

#[test]
fn the_embedding_gathers_rows_and_the_gradient_adds_rows_that_name_the_same_token() {
    if driver().is_none() {
        return;
    }
    let (n, d, vocab) = (11usize, 5usize, 6usize);
    let table = random(vocab * d, 3);
    let ids: Vec<i32> = vec![2, 0, 2, 5, 5, 5, 1, 0, 3, 2, 4];
    let dout = random(n * d, 4);
    let usize_ids: Vec<usize> = ids.iter().map(|&i| i as usize).collect();
    let want = tensor(&table, &[vocab, d]).embedding(&usize_ids, &[n]).unwrap();
    let mut want_grad = vec![0.0f32; vocab * d];
    for (r, &id) in usize_ids.iter().enumerate() {
        for c in 0..d {
            want_grad[id * d + c] += dout[r * d + c];
        }
    }
    let out = run_driver(
        "embed",
        vec![
            floats("table", &table),
            ints("ids", &ids),
            floats("out", &vec![f32::NAN; n * d]),
            floats("dout", &dout),
            floats("dtable", &vec![0.0; vocab * d]),
            ints("p", &[n as i32, d as i32]),
            geometry("g0", ops::linear(n * d)),
        ],
    )
    .unwrap();
    close("embedding", &f(&out, "out"), want.data(), 1e-6);
    close("embedding gradient", &f(&out, "dtable"), &want_grad, 1e-5);
}

#[test]
fn the_norm_and_its_gradients_match_the_cpu_norm_and_its_autograd() {
    if driver().is_none() {
        return;
    }
    for (rows, d) in [(1usize, 1usize), (9, 20), (300, 33)] {
        let eps = 0.05f32;
        let x = random(rows * d, 5);
        let w = random(d, 6).iter().map(|v| v + 1.5).collect::<Vec<f32>>();
        let dy = random(rows * d, 7);
        let (xt, wt) =
            (tensor(&x, &[rows, d]).leaf_requiring_grad(), tensor(&w, &[d]).leaf_requiring_grad());
        let y = rms_norm(&xt, &wt, eps).unwrap();
        let grads = y.mul(&tensor(&dy, &[rows, d])).unwrap().sum_all().backward().unwrap();
        // dx and dw are added to what is there, so they start as something.
        let dx0 = random(rows * d, 8);
        let dw0 = random(d, 9);
        let want_dx: Vec<f32> =
            grads.get(&xt).unwrap().iter().zip(&dx0).map(|(a, b)| a + b).collect();
        let want_dw: Vec<f32> =
            grads.get(&wt).unwrap().iter().zip(&dw0).map(|(a, b)| a + b).collect();
        let out = run_driver(
            "rmsnorm",
            vec![
                floats("x", &x),
                floats("w", &w),
                floats("dy", &dy),
                floats("y", &vec![f32::NAN; rows * d]),
                floats("inv", &vec![f32::NAN; rows]),
                floats("dx", &dx0),
                floats("dw", &dw0),
                floats("eps", &[eps]),
                ints("p", &[rows as i32, d as i32]),
                geometry("g0", ops::linear(rows)),
                geometry("g1", ops::linear(d)),
            ],
        )
        .unwrap();
        close(&format!("norm {rows}x{d}"), &f(&out, "y"), y.data(), 1e-4);
        close(&format!("norm dx {rows}x{d}"), &f(&out, "dx"), &want_dx, 3e-4);
        close(&format!("norm dw {rows}x{d}"), &f(&out, "dw"), &want_dw, 3e-4);
    }
}

#[test]
fn the_rotation_and_its_inverse_match_the_cpu_rotary_tables() {
    if driver().is_none() {
        return;
    }
    let (batch, t, heads, hd) = (2usize, 5usize, 3usize, 8usize);
    let rows = batch * t;
    let rope = RotaryTables::new(hd, 8, 10_000.0).unwrap();
    let x = random(rows * heads * hd, 10);
    let dy = random(rows * heads * hd, 11);
    // The layout is [batch, time, heads, head size]; the CPU rotates [batch, heads, time, head size].
    let xt = tensor(&x, &[batch, t, heads, hd]).leaf_requiring_grad();
    let turned =
        rope.apply(&xt.permute(&[0, 2, 1, 3]).unwrap()).unwrap().permute(&[0, 2, 1, 3]).unwrap();
    let grads =
        turned.mul(&tensor(&dy, &[batch, t, heads, hd])).unwrap().sum_all().backward().unwrap();
    let common = |x: &[f32]| {
        vec![
            floats("cs", rope.cos().data()),
            floats("sn", rope.sin().data()),
            ints("p", &[rows as i32, heads as i32, hd as i32, t as i32]),
            geometry("g0", ops::linear(rows * heads * (hd / 2))),
            floats(if x.is_empty() { "unused" } else { "x" }, x),
        ]
    };
    let forward = run_driver("rope_fwd", common(&x)).unwrap();
    close("rope", &f(&forward, "x"), turned.data(), 1e-5);
    let mut backward_inputs = common(&[]);
    backward_inputs.push(floats("dx", &dy));
    let backward = run_driver("rope_bwd", backward_inputs).unwrap();
    close("rope gradient", &f(&backward, "dx"), grads.get(&xt).unwrap(), 1e-5);
}

#[test]
fn attention_and_its_three_gradients_match_the_cpu_attention_for_every_head_sharing() {
    if driver().is_none() {
        return;
    }
    // (batch, time, heads, key/value heads, head size, spread): one key/value head for each query
    // head, two query heads for each, and all of them for one; a head size that is not 8; and
    // scores so large (a spread of 20 on q and k puts them in the hundreds) that a softmax
    // which does not subtract the running maximum overflows, as the CPU's one does not.
    for (batch, t, heads, kv, hd, spread) in [
        (2usize, 6usize, 4usize, 4usize, 8usize, 1.0f32),
        (2, 6, 4, 2, 8, 1.0),
        (1, 9, 4, 1, 32, 1.0),
        (1, 1, 2, 1, 4, 1.0),
        (1, 8, 2, 1, 8, 20.0),
        // The tiled versions (heads of 16, 32 and 64), on times that are not a block of 64: one
        // block and a half, a block and one more query, exactly a block, three blocks; tiles of
        // 64, 32 and 16 keys, so that a block runs through several; key/value heads shared by two
        // query heads; and the large scores again.
        (1, 70, 4, 2, 16, 1.0),
        (1, 64, 2, 1, 16, 1.0),
        (2, 40, 4, 2, 32, 1.0),
        (1, 130, 2, 1, 32, 1.0),
        (1, 66, 4, 2, 64, 1.0),
        (1, 65, 2, 1, 64, 20.0),
        // A time that is a block and one query, at scores of the usual size, where the one query's
        // block has a tile that starts at the query itself (its key is the query's own, which the
        // large scores above put far from the largest weight): heads of 16 (tiles of 64) and 64
        // (tiles of 16).
        (1, 65, 2, 1, 16, 1.0),
        (1, 65, 2, 2, 64, 1.0),
        // The largest head, which has no tiled version.
        (1, 5, 2, 1, 128, 1.0),
    ] {
        let rows = batch * t;
        let widen = |v: Vec<f32>| v.into_iter().map(|x| x * spread).collect::<Vec<f32>>();
        let (q, k, v) = (
            widen(random(rows * heads * hd, 12)),
            widen(random(rows * kv * hd, 13)),
            random(rows * kv * hd, 14),
        );
        let dout = random(rows * heads * hd, 15);
        let qt = tensor(&q, &[batch, t, heads, hd]).leaf_requiring_grad();
        let kt = tensor(&k, &[batch, t, kv, hd]).leaf_requiring_grad();
        let vt = tensor(&v, &[batch, t, kv, hd]).leaf_requiring_grad();
        let attended = causal_attention(
            &qt.permute(&[0, 2, 1, 3]).unwrap(),
            &kt.permute(&[0, 2, 1, 3]).unwrap(),
            &vt.permute(&[0, 2, 1, 3]).unwrap(),
        )
        .unwrap()
        .permute(&[0, 2, 1, 3])
        .unwrap();
        let grads = attended
            .mul(&tensor(&dout, &[batch, t, heads, hd]))
            .unwrap()
            .sum_all()
            .backward()
            .unwrap();
        let out = run_driver(
            "attn",
            vec![
                floats("q", &q),
                floats("k", &k),
                floats("v", &v),
                floats("dout", &dout),
                floats("out", &vec![f32::NAN; rows * heads * hd]),
                floats("lse", &vec![f32::NAN; rows * heads]),
                floats("dsum", &vec![f32::NAN; rows * heads]),
                floats("dq", &vec![f32::NAN; rows * heads * hd]),
                floats("dk", &vec![f32::NAN; rows * kv * hd]),
                floats("dv", &vec![f32::NAN; rows * kv * hd]),
                ints("p", &[batch as i32, t as i32, heads as i32, kv as i32, hd as i32]),
                geometry("g0", ops::attention(batch * heads, t)),
                geometry("g1", ops::linear(rows * heads)),
                geometry("g2", ops::attention(batch * kv, t)),
            ],
        )
        .unwrap();
        let tag = format!("attention b{batch} t{t} h{heads} kv{kv} d{hd} spread {spread}");
        close(&tag, &f(&out, "out"), attended.data(), 2e-4);
        close(&format!("{tag} dq"), &f(&out, "dq"), grads.get(&qt).unwrap(), 5e-4);
        close(&format!("{tag} dk"), &f(&out, "dk"), grads.get(&kt).unwrap(), 5e-4);
        close(&format!("{tag} dv"), &f(&out, "dv"), grads.get(&vt).unwrap(), 5e-4);
    }
}

#[test]
fn the_gated_activation_and_its_gradients_match_the_cpu_ones() {
    if driver().is_none() {
        return;
    }
    let n = 700usize;
    let (gate, up, dact) = (random(n, 16), random(n, 17), random(n, 18));
    let (gt, ut) =
        (tensor(&gate, &[n]).leaf_requiring_grad(), tensor(&up, &[n]).leaf_requiring_grad());
    let act = gt.silu().mul(&ut).unwrap();
    let grads = act.mul(&tensor(&dact, &[n])).unwrap().sum_all().backward().unwrap();
    let out = run_driver(
        "swiglu",
        vec![
            floats("gate", &gate),
            floats("up", &up),
            floats("dact", &dact),
            floats("act", &vec![f32::NAN; n]),
            floats("dgate", &vec![f32::NAN; n]),
            floats("dup", &vec![f32::NAN; n]),
            ints("p", &[n as i32]),
            geometry("g0", ops::linear(n)),
        ],
    )
    .unwrap();
    close("activation", &f(&out, "act"), act.data(), 1e-5);
    close("gate gradient", &f(&out, "dgate"), grads.get(&gt).unwrap(), 1e-4);
    close("up gradient", &f(&out, "dup"), grads.get(&ut).unwrap(), 1e-4);
}

#[test]
fn add_copy_and_zero_do_exactly_that_and_stop_at_the_end() {
    if driver().is_none() {
        return;
    }
    let n = 513usize;
    let (a, b) = (random(n, 19), random(n, 20));
    // One number past the end of each output holds a sentinel that must still be there.
    let sentinel = 7777.0f32;
    let guarded = |v: Vec<f32>| {
        let mut v = v;
        v.push(sentinel);
        v
    };
    let out = run_driver(
        "elementwise",
        vec![
            floats("a", &guarded(a.clone())),
            floats("b", &guarded(b.clone())),
            floats("c", &guarded(vec![f32::NAN; n])),
            floats("a2", &guarded(a.clone())),
            floats("cp", &guarded(vec![f32::NAN; n])),
            floats("z", &guarded(vec![3.0; n])),
            ints("p", &[n as i32]),
            geometry("g0", ops::linear(n)),
        ],
    )
    .unwrap();
    let sum: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    close("add", &f(&out, "c")[..n], &sum, 1e-7);
    close("add in place", &f(&out, "a2")[..n], &sum, 1e-7);
    close("copy", &f(&out, "cp")[..n], &a, 0.0);
    assert!(f(&out, "z")[..n].iter().all(|&x| x == 0.0));
    for name in ["c", "a2", "cp", "z"] {
        assert_eq!(f(&out, name)[n], sentinel, "{name} was written past its end");
    }
}

#[test]
fn the_loss_and_its_gradient_match_the_cpu_cross_entropy() {
    if driver().is_none() {
        return;
    }
    let (n, v) = (13usize, 11usize);
    let logits: Vec<f32> = random(n * v, 21).iter().map(|x| x * 6.0).collect();
    let targets: Vec<usize> = (0..n).map(|i| (i * 5 + 3) % v).collect();
    let lt = tensor(&logits, &[n, v]).leaf_requiring_grad();
    let loss = lt.cross_entropy(&targets).unwrap();
    let grads = loss.clone().backward().unwrap();
    let out = run_driver(
        "ce",
        vec![
            floats("logits", &logits),
            ints("targets", &targets.iter().map(|&t| t as i32).collect::<Vec<_>>()),
            floats("dlogits", &vec![f32::NAN; n * v]),
            floats("row_loss", &vec![f32::NAN; n]),
            floats("loss", &[f32::NAN]),
            ints("p", &[n as i32, v as i32]),
            geometry("g0", ops::linear(n)),
            geometry("g1", ops::single()),
        ],
    )
    .unwrap();
    close("loss", &f(&out, "loss"), &[loss.item().unwrap()], 1e-5);
    close("loss gradient", &f(&out, "dlogits"), grads.get(&lt).unwrap(), 1e-5);
}

#[test]
fn the_global_norm_and_the_clipping_factor_match_the_cpu_clip() {
    if driver().is_none() {
        return;
    }
    // 5,000 numbers take three blocks; 37 take one: the blocks add up through one atomic sum.
    let (x0, x1) = (random(5000, 22), random(37, 23));
    let cpu = vec![x0.clone(), x1.clone()];
    let norm = global_norm(&cpu);
    for max_norm in [0.5f32, norm * 2.0] {
        let mut clipped = cpu.clone();
        clip_global_norm(&mut clipped, max_norm).unwrap();
        let want_factor = clipped[0][0] / x0[0];
        let out = run_driver(
            "clip",
            vec![
                floats("x0", &x0),
                floats("x1", &x1),
                (String::from("acc"), Data::D(vec![0.0])),
                floats("max", &[max_norm]),
                floats("out", &[f32::NAN, f32::NAN]),
                ints("p", &[x0.len() as i32, x1.len() as i32]),
                geometry("g0", ops::sum_of_squares(x0.len())),
                geometry("g1", ops::sum_of_squares(x1.len())),
                geometry("g2", ops::single()),
            ],
        )
        .unwrap();
        let result = f(&out, "out");
        close(&format!("norm for a limit of {max_norm}"), &result[1..], &[norm], 1e-6);
        close(&format!("factor for a limit of {max_norm}"), &result[..1], &[want_factor], 1e-5);
    }
    // Three blocks really were launched for the long array.
    assert_eq!(ops::sum_of_squares(5000).grid.0, 3);
}

#[test]
fn three_optimiser_steps_match_the_cpu_optimiser_for_a_matrix_and_a_norm_weight() {
    if driver().is_none() {
        return;
    }
    let (beta1, beta2, eps, weight_decay) = (0.9f32, 0.95f32, 1e-8f32, 0.1f32);
    let clip = 0.7f32;
    let shapes: [&[usize]; 2] = [&[6, 5], &[7]];
    let mut cpu_params: Vec<Parameter> = shapes
        .iter()
        .enumerate()
        .map(|(i, s)| {
            let n: usize = s.iter().product();
            Parameter::new(format!("p{i}"), tensor(&random(n, 30 + i as u64), s))
        })
        .collect();
    let mut cpu = AdamW::new(beta1, beta2, eps, weight_decay).unwrap();
    // The device state, carried from one step to the next the way the driver returns it.
    let mut device: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = cpu_params
        .iter()
        .map(|p| (p.data().to_vec(), vec![0.0; p.numel()], vec![0.0; p.numel()]))
        .collect();
    for (step, lr) in [0.01f32, 0.02, 0.005].into_iter().enumerate() {
        let grads: Vec<Vec<f32>> = cpu_params
            .iter()
            .enumerate()
            .map(|(i, p)| random(p.numel(), 40 + (step * 2 + i) as u64))
            .collect();
        let scaled: Vec<Vec<f32>> =
            grads.iter().map(|g| g.iter().map(|x| x * clip).collect()).collect();
        let mut refs: Vec<&mut Parameter> = cpu_params.iter_mut().collect();
        cpu.step(&mut refs, &scaled, lr).unwrap();
        let (step_size, bias2_sqrt) = ops::adamw_scalars(beta1, beta2, lr, step as u64 + 1);
        for (i, p) in cpu_params.iter().enumerate() {
            let decay = ops::decay_factor(lr, weight_decay, p.shape().len());
            let (x, m, v) = device[i].clone();
            let out = run_driver(
                "adamw",
                vec![
                    floats("x", &x),
                    floats("g", &grads[i]),
                    floats("m", &m),
                    floats("v", &v),
                    floats("clip", &[clip]),
                    floats("h", &[beta1, beta2, eps, decay, step_size, bias2_sqrt]),
                    ints("p", &[p.numel() as i32]),
                    geometry("g0", ops::linear(p.numel())),
                ],
            )
            .unwrap();
            device[i] = (f(&out, "x"), f(&out, "m"), f(&out, "v"));
            close(&format!("parameter {i} after step {step}"), &device[i].0, p.data(), 1e-6);
        }
        for (name, m, v) in cpu.moments() {
            let i: usize = name[1..].parse().unwrap();
            close(&format!("first moment {name} step {step}"), &device[i].1, m, 1e-6);
            close(&format!("second moment {name} step {step}"), &device[i].2, v, 1e-6);
        }
    }
}
