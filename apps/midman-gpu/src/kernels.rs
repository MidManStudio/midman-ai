// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "kernels.rs"
// ============================================================================
//! The matrix-product kernels the probe times: `c = a x b (+ beta c)` for `f32` matrices, each
//! operand stored by rows or by columns, as the training step needs them.
//!
//! - `train`: the kernel the training step runs today (`matmul` of [`crate::ops::SOURCE`]), so
//!   that the others are measured against what they would replace;
//! - `pipe44`, `pipe84`, `pipe88`: the same block of 16 x 16 threads with three things added.
//!   The next tile of each operand is fetched while the current one is multiplied, into a
//!   second buffer in shared memory, and operands are read four numbers at a time: both are
//!   what NVIDIA's open CUTLASS library does on this generation of cards (the code here is our
//!   own). And a product whose output is too small to fill a card is cut along `k`, each layer
//!   of blocks adding its part into `c`. The digits are the outputs one thread computes, rows
//!   by columns: 4 x 4, 8 x 4 and 8 x 8;
//! - `pipe44-whole`: `pipe44` without the cut along `k`, to see what the cut is worth.
//!
//! The source is plain CUDA C that also compiles as C++ with a few macros, which is how
//! `tests/kernels_host.rs` runs every kernel on the CPU, thread by thread, and compares it with
//! a reference before any GPU time is spent.

/// Every kernel here takes `(a, b, c, m, k, n, a_rs, a_cs, b_rs, b_cs, beta)`: element `(i, t)`
/// of the `m x k` left operand is `a[i * a_rs + t * a_cs]`, element `(t, j)` of the `k x n`
/// right one is `b[t * b_rs + j * b_cs]`, and `c` is `m x n` by rows. One of each operand's two
/// strides is 1, as [`strides`] gives them: the pipelined kernels read along that side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernel {
    /// The name in reports.
    pub name: &'static str,
    /// The entry point (`extern "C" __global__`) in [`Kernel::source`].
    pub entry: &'static str,
    /// CUDA C source holding the entry point.
    pub source: &'static str,
    /// Threads in a block: x then y.
    pub block: (u32, u32),
    /// Columns of the output one block computes.
    pub tile_n: u32,
    /// Rows of the output one block computes.
    pub tile_m: u32,
    /// Whether the grid may have layers in z, each taking a part of `k`. With more than one the
    /// kernel only adds into `c`, so `c` must hold `beta * c` (zeros for a `beta` of 0) before.
    pub split: bool,
}

/// About how many blocks a grid should have before it is left uncut: two for each of the 40
/// multiprocessors of a T4.
pub const SPLIT_BLOCKS: u32 = 80;

/// The least of `k` a layer of a cut product is given: below this the start and the end of a
/// block, and the clearing of `c`, are not worth it.
pub const MIN_SPLIT_K: usize = 256;

impl Kernel {
    /// The grid for an `m x k` by `k x n` product: blocks in x (columns) and y (rows), rounded
    /// up, and the layers along `k`.
    pub fn grid(&self, m: usize, k: usize, n: usize) -> (u32, u32, u32) {
        let blocks = |total: usize, tile: u32| {
            u32::try_from(total.div_ceil(tile as usize)).unwrap_or(u32::MAX)
        };
        let (x, y) = (blocks(n, self.tile_n), blocks(m, self.tile_m));
        if !self.split {
            return (x, y, 1);
        }
        let wanted = SPLIT_BLOCKS.div_ceil(x.saturating_mul(y).max(1));
        let most = u32::try_from(k / MIN_SPLIT_K).unwrap_or(u32::MAX).max(1);
        (x, y, wanted.min(most))
    }
}

/// `[a_rs, a_cs, b_rs, b_cs]` for an `m x k` by `k x n` product: `a_t` says the left operand is
/// stored `k x m`, `b_t` that the right one is stored `n x k`.
pub fn strides(m: usize, k: usize, n: usize, a_t: bool, b_t: bool) -> [usize; 4] {
    let [a_rs, a_cs] = if a_t { [1, m] } else { [k, 1] };
    let [b_rs, b_cs] = if b_t { [1, k] } else { [n, 1] };
    [a_rs, a_cs, b_rs, b_cs]
}

/// The source of a pipelined kernel whose threads each compute `$tm` x `$tn` outputs. The two
/// helpers are guarded so that several of these sources can be one translation unit.
macro_rules! pipe {
    ($entry:literal, $tm:literal, $tn:literal) => {
        concat!(
            r#"
#ifndef PM_HELPERS
#define PM_HELPERS
// Four numbers side by side from p[off], of which the first `count` exist; the rest read as zero.
// One 16-byte load when all four are there and aligned.
static __device__ __forceinline__ float4 pm_load4(const float* p, long long off, int count) {
    if (count >= 4 && (((unsigned long long)(p + off)) & 15ULL) == 0) {
        return *(const float4*)(p + off);
    }
    float4 v;
    v.x = count > 0 ? p[off] : 0.0f;
    v.y = count > 1 ? p[off + 1] : 0.0f;
    v.z = count > 2 ? p[off + 2] : 0.0f;
    v.w = count > 3 ? p[off + 3] : 0.0f;
    return v;
}
// A tile of an operand is 16 steps of k by `width` of its other side. Element (kc, w) of the
// operand is p[kc * ks + w * ws], where ks or ws is 1. Each thread of the 256 fetches width / 64
// runs of four, along the side whose stride that is.
static __device__ __forceinline__ void pm_fetch(float4* got, int width, const float* p, int ks, int ws,
                                                int t, int kend, int base, int wmax, int tid) {
    for (int l = 0; l < width / 64; l++) {
        int q = tid + l * 256;
        if (ks == 1) {
            int w = base + q / 4;
            int kc = t + (q % 4) * 4;
            got[l] = pm_load4(p, (long long)w * ws + kc, w < wmax ? kend - kc : 0);
        } else {
            int kc = t + q / (width / 4);
            int w = base + (q % (width / 4)) * 4;
            got[l] = pm_load4(p, (long long)kc * ks + w, kc < kend ? wmax - w : 0);
        }
    }
}
// Puts what pm_fetch got where the sums read it: tile[step of k][w].
static __device__ __forceinline__ void pm_place(float* tile, const float4* got, int width, int ks, int tid) {
    for (int l = 0; l < width / 64; l++) {
        int q = tid + l * 256;
        int at = ks == 1 ? (q % 4) * 4 * width + q / 4 : (q / (width / 4)) * width + (q % (width / 4)) * 4;
        int step = ks == 1 ? width : 1;
        tile[at] = got[l].x;
        tile[at + step] = got[l].y;
        tile[at + 2 * step] = got[l].z;
        tile[at + 3 * step] = got[l].w;
    }
}
#endif

extern "C" __global__ void "#,
            $entry,
            r#"(const float* a, const float* b, float* c, int m, int k, int n,
        int a_rs, int a_cs, int b_rs, int b_cs, float beta) {
    const int TM = "#,
            $tm,
            r#";
    const int TN = "#,
            $tn,
            r#";
    const int BM = 16 * TM;
    const int BN = 16 * TN;
    const int BK = 16;
    __shared__ float as[2][BK][BM];
    __shared__ float bs[2][BK][BN];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row_base = blockIdx.y * BM;
    int col_base = blockIdx.x * BN;
    // The part of k this layer of blocks takes, in whole tiles.
    int layers = (int)gridDim.z;
    int part = ((k + layers - 1) / layers + BK - 1) / BK * BK;
    int k0 = (int)blockIdx.z * part;
    if (k0 >= k) {
        return;
    }
    int kend = k0 + part < k ? k0 + part : k;
    float acc[TM][TN];
    #pragma unroll
    for (int x = 0; x < TM; x++) {
        #pragma unroll
        for (int y = 0; y < TN; y++) {
            acc[x][y] = 0.0f;
        }
    }
    float4 ga[BM / 64];
    float4 gb[BN / 64];
    pm_fetch(ga, BM, a, a_cs, a_rs, k0, kend, row_base, m, tid);
    pm_fetch(gb, BN, b, b_rs, b_cs, k0, kend, col_base, n, tid);
    pm_place(&as[0][0][0], ga, BM, a_cs, tid);
    pm_place(&bs[0][0][0], gb, BN, b_rs, tid);
    __syncthreads();
    int now = 0;
    for (int t = k0; t < kend; t += BK) {
        int next = t + BK;
        // Issued here and needed only after the sums, so the memory is read while they run.
        if (next < kend) {
            pm_fetch(ga, BM, a, a_cs, a_rs, next, kend, row_base, m, tid);
            pm_fetch(gb, BN, b, b_rs, b_cs, next, kend, col_base, n, tid);
        }
        for (int i = 0; i < BK; i++) {
            float ra[TM];
            float rb[TN];
            #pragma unroll
            for (int x = 0; x < TM; x++) {
                ra[x] = as[now][i][ty * TM + x];
            }
            #pragma unroll
            for (int y = 0; y < TN; y++) {
                rb[y] = bs[now][i][tx * TN + y];
            }
            #pragma unroll
            for (int x = 0; x < TM; x++) {
                #pragma unroll
                for (int y = 0; y < TN; y++) {
                    acc[x][y] += ra[x] * rb[y];
                }
            }
        }
        if (next < kend) {
            pm_place(&as[now ^ 1][0][0], ga, BM, a_cs, tid);
            pm_place(&bs[now ^ 1][0][0], gb, BN, b_rs, tid);
        }
        __syncthreads();
        now ^= 1;
    }
    #pragma unroll
    for (int x = 0; x < TM; x++) {
        #pragma unroll
        for (int y = 0; y < TN; y++) {
            int r = row_base + ty * TM + x;
            int cc = col_base + tx * TN + y;
            if (r < m && cc < n) {
                long long o = (long long)r * n + cc;
                if (layers == 1) {
                    c[o] = acc[x][y] + (beta != 0.0f ? beta * c[o] : 0.0f);
                } else {
                    atomicAdd(c + o, acc[x][y]);
                }
            }
        }
    }
}
"#
        )
    };
}

/// 4 x 4 outputs for each thread: 64 x 64 for a block.
pub const PIPE44: &str = pipe!("matmul_pipe44", 4, 4);
/// 8 rows by 4 columns for each thread: 128 x 64 for a block.
pub const PIPE84: &str = pipe!("matmul_pipe84", 8, 4);
/// 8 x 8 outputs for each thread: 128 x 128 for a block.
pub const PIPE88: &str = pipe!("matmul_pipe88", 8, 8);

/// Every kernel, the training step's own first.
pub const KERNELS: [Kernel; 5] = [
    Kernel {
        name: "train",
        entry: "matmul",
        source: crate::ops::SOURCE,
        block: (16, 16),
        tile_n: 64,
        tile_m: 64,
        split: false,
    },
    Kernel {
        name: "pipe44-whole",
        entry: "matmul_pipe44",
        source: PIPE44,
        block: (16, 16),
        tile_n: 64,
        tile_m: 64,
        split: false,
    },
    Kernel {
        name: "pipe44",
        entry: "matmul_pipe44",
        source: PIPE44,
        block: (16, 16),
        tile_n: 64,
        tile_m: 64,
        split: true,
    },
    Kernel {
        name: "pipe84",
        entry: "matmul_pipe84",
        source: PIPE84,
        block: (16, 16),
        tile_n: 64,
        tile_m: 128,
        split: true,
    },
    Kernel {
        name: "pipe88",
        entry: "matmul_pipe88",
        source: PIPE88,
        block: (16, 16),
        tile_n: 128,
        tile_m: 128,
        split: true,
    },
];

/// The arguments of `cublasSgemm`, NVIDIA's own product, for a row-major `c = a x b`. It reads
/// matrices by columns, so to it our `c` is its transpose (`n x m`), which is `b^T x a^T`: our
/// `b` goes first and our `a` second.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ByColumns {
    /// Whether the first operand (our `b`) is to be transposed.
    pub transpose_first: bool,
    /// Whether the second operand (our `a`) is to be transposed.
    pub transpose_second: bool,
    /// Rows of the result as it sees it: our `n`.
    pub m: usize,
    /// Columns of the result as it sees it: our `m`.
    pub n: usize,
    /// The inner size.
    pub k: usize,
    /// The leading dimension of the first operand.
    pub lda: usize,
    /// The leading dimension of the second operand.
    pub ldb: usize,
    /// The leading dimension of the result.
    pub ldc: usize,
}

/// See [`ByColumns`]. `a_t` says `a` is stored `k x m`, and `b_t` that `b` is stored `n x k`.
pub fn by_columns(m: usize, k: usize, n: usize, a_t: bool, b_t: bool) -> ByColumns {
    ByColumns {
        transpose_first: b_t,
        transpose_second: a_t,
        m: n,
        n: m,
        k,
        lda: if b_t { k } else { n },
        ldb: if a_t { m } else { k },
        ldc: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu;

    fn kernel(name: &str) -> Kernel {
        *KERNELS.iter().find(|k| k.name == name).unwrap()
    }

    #[test]
    fn the_grid_covers_the_output_rounded_up_with_columns_first() {
        let whole = kernel("pipe44-whole");
        assert_eq!(whole.grid(64, 16, 64), (1, 1, 1));
        assert_eq!(whole.grid(65, 16, 64), (1, 2, 1));
        assert_eq!(whole.grid(64, 16, 65), (2, 1, 1));
        assert_eq!(whole.grid(1, 1, 1), (1, 1, 1));
        assert_eq!(whole.grid(2048, 192, 192), (3, 32, 1));
        assert_eq!(kernel("pipe88").grid(2048, 192, 4096), (32, 16, 1));
        assert_eq!(kernel("pipe84").grid(129, 16, 65), (2, 2, 1));
    }

    #[test]
    fn strides_say_how_each_operand_is_stored() {
        assert_eq!(strides(2, 3, 5, false, false), [3, 1, 5, 1]);
        assert_eq!(strides(2, 3, 5, true, false), [1, 2, 5, 1]);
        assert_eq!(strides(2, 3, 5, false, true), [3, 1, 1, 3]);
        assert_eq!(strides(2, 3, 5, true, true), [1, 2, 1, 3]);
    }

    #[test]
    fn only_a_small_output_with_a_long_k_is_cut_and_only_by_a_kernel_that_may() {
        // A weight gradient: nine blocks, and k of 2048 allows eight layers.
        assert_eq!(kernel("pipe44").grid(192, 2048, 192), (3, 3, 8));
        assert_eq!(kernel("pipe44-whole").grid(192, 2048, 192), (3, 3, 1));
        assert_eq!(kernel("train").grid(192, 2048, 192), (3, 3, 1));
        // 24 blocks want four layers to reach 80.
        assert_eq!(kernel("pipe44").grid(192, 2048, 512), (8, 3, 4));
        // Enough blocks already, or k too short: not cut.
        assert_eq!(kernel("pipe44").grid(4096, 2048, 192), (3, 64, 1));
        assert_eq!(kernel("pipe44").grid(64, 511, 64), (1, 1, 1));
        assert_eq!(kernel("pipe44").grid(64, 512, 64), (1, 1, 2));
        assert_eq!(kernel("pipe44").grid(64, 100_000, 64), (1, 1, 80));
    }

    #[test]
    fn each_kernel_is_cuda_source_with_its_own_entry_point_and_a_block_the_card_allows() {
        let mut names = Vec::new();
        for k in KERNELS {
            let entry = format!("extern \"C\" __global__ void {}(", k.entry);
            assert!(k.source.contains(&entry), "{}", k.name);
            assert_eq!((k.block, k.tile_m % 16, k.tile_n % 16), ((16, 16), 0, 0), "{}", k.name);
            assert!(!names.contains(&k.name));
            names.push(k.name);
        }
        assert_eq!(names, ["train", "pipe44-whole", "pipe44", "pipe84", "pipe88"]);
        // Each pipelined source says what its tile is, and both buffers fit the 48 KiB a block
        // may declare.
        for k in &KERNELS[1..] {
            let outputs = format!("const int TM = {};", k.tile_m / 16);
            assert!(k.source.contains(&outputs), "{}", k.name);
            let outputs = format!("const int TN = {};", k.tile_n / 16);
            assert!(k.source.contains(&outputs), "{}", k.name);
            assert!(2 * 16 * (k.tile_m + k.tile_n) * 4 <= 48 * 1024, "{}", k.name);
            assert_eq!(k.source.matches("__shared__").count(), 2, "{}", k.name);
        }
    }

    /// `c = op(a) x op(b)` for matrices stored by columns, as the BLAS defines it.
    fn blas(args: ByColumns, a: &[f32], b: &[f32]) -> Vec<f32> {
        let mut c = vec![f32::NAN; args.ldc * args.n];
        for j in 0..args.n {
            for i in 0..args.m {
                let mut sum = 0.0;
                for l in 0..args.k {
                    let x = if args.transpose_first {
                        a[i * args.lda + l]
                    } else {
                        a[l * args.lda + i]
                    };
                    let y = if args.transpose_second {
                        b[l * args.ldb + j]
                    } else {
                        b[j * args.ldb + l]
                    };
                    sum += x * y;
                }
                c[j * args.ldc + i] = sum;
            }
        }
        c
    }

    #[test]
    fn the_blas_arguments_give_the_row_major_product_for_every_way_of_storing_it() {
        let (m, k, n) = (3, 5, 7);
        let a = cpu::random_matrix(1, m, k);
        let b = cpu::random_matrix(2, k, n);
        let want = cpu::matmul_ref(&a, &b, m, k, n);
        for a_t in [false, true] {
            for b_t in [false, true] {
                let stored_a = if a_t { cpu::transpose(&a, m, k) } else { a.clone() };
                let stored_b = if b_t { cpu::transpose(&b, k, n) } else { b.clone() };
                let got = blas(by_columns(m, k, n, a_t, b_t), &stored_b, &stored_a);
                assert!(cpu::max_rel_err(&got, &want) < 1e-5, "a_t {a_t}, b_t {b_t}");
            }
        }
    }
}
