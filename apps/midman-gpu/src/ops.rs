// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "ops.rs"
// ============================================================================
//! The CUDA kernels of a MidMan training step, and how each is launched.
//!
//! Every operation of the model's forward pass, its backward pass and the optimiser is here as
//! plain CUDA C that is also C++, so `tests/ops_host.rs` runs each one on the CPU and compares
//! it with the CPU model's own operations and gradients before a GPU is spent on it. Arrays are
//! row-major `f32`; activations are `[rows, width]` with `rows = batch x time`, and the heads
//! of a row sit side by side (`[rows, heads x head_size]`).

/// Threads in a block for every kernel that gives each thread one element or one row.
pub const BLOCK: u32 = 256;

/// The size of the largest head the attention kernels hold in registers (the plain versions: the
/// tiled ones are for heads of 16, 32 and 64).
pub const MAX_HEAD: usize = 128;

/// How a kernel is launched: blocks in the grid and threads in a block, each in x, y, z.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Launch {
    /// Blocks in x, y, z.
    pub grid: (u32, u32, u32),
    /// Threads in x, y, z.
    pub block: (u32, u32, u32),
}

/// `blocks` rounded up from `total` in tiles of `tile`, at least one, saturating.
fn blocks(total: usize, tile: u32) -> u32 {
    u32::try_from(total.div_ceil(tile as usize).max(1)).unwrap_or(u32::MAX)
}

/// One thread for each of `n` elements (or rows, or queries): blocks of [`BLOCK`] in a line.
pub fn linear(n: usize) -> Launch {
    Launch { grid: (blocks(n, BLOCK), 1, 1), block: (BLOCK, 1, 1) }
}

/// The matrix product of an `m x n` output: 64 x 64 tiles, a block of 16 x 16 threads for each.
pub fn matmul(m: usize, k: usize, n: usize, beta: f32) -> (Launch, bool) {
    let (x, y, mut z) = product_grid(m, k, n, 64, 64);
    // Layers only add into c: right for a c that is zeroed first and for a beta of 1.
    if beta != 0.0 && beta != 1.0 {
        z = 1;
    }
    (Launch { grid: (x, y, z), block: (16, 16, 1) }, z > 1 && beta == 0.0)
}

/// About how many blocks a matrix product should have before it is left uncut: two for each of
/// the 40 multiprocessors of a T4.
pub const SPLIT_BLOCKS: u32 = 80;

/// The least of `k` a layer of a cut product is given: below this the start and the end of a
/// block are not worth it.
pub const MIN_SPLIT_K: usize = 256;

/// The blocks in x (columns), y (rows) and z of an `m x k` by `k x n` product whose blocks
/// compute `tile_m x tile_n` outputs: z is above 1, cutting `k`, when the output alone would not
/// fill the card.
pub fn product_grid(m: usize, k: usize, n: usize, tile_m: u32, tile_n: u32) -> (u32, u32, u32) {
    let (x, y) = (blocks(n, tile_n), blocks(m, tile_m));
    let wanted = SPLIT_BLOCKS.div_ceil(x.saturating_mul(y).max(1));
    let most = u32::try_from(k / MIN_SPLIT_K).unwrap_or(u32::MAX).max(1);
    (x, y, wanted.min(most))
}

/// The sum of squares of `n` numbers: blocks of [`BLOCK`] threads, each thread taking several
/// numbers, and at most 1,024 blocks (the kernel's threads step through the array).
pub fn sum_of_squares(n: usize) -> Launch {
    Launch { grid: (blocks(n, BLOCK * 8).min(1024), 1, 1), block: (BLOCK, 1, 1) }
}

/// Threads in a block of the attention kernels: one for each query (or key) of a run of
/// `ATT_B` of them along the time. The kernel source has the same number as `ATT_B`.
pub const ATTN_BLOCK: u32 = 64;

/// The most blocks a grid may have in y, which the attention launches use for the heads.
pub const MAX_GRID_Y: usize = 65_535;

/// The attention kernels (`attn_fwd`, `attn_bwd_dq`, `attn_bwd_dkv`): blocks of [`ATTN_BLOCK`]
/// threads along the time `t`, in x, and one row of them for each of `heads` in y: for the
/// forward pass and the gradient of the queries `batch * heads` (query heads), for the gradient of
/// the keys and values `batch * kv_heads`. `heads` is at most [`MAX_GRID_Y`].
pub fn attention(heads: usize, t: usize) -> Launch {
    Launch {
        grid: (blocks(t, ATTN_BLOCK), u32::try_from(heads.max(1)).unwrap_or(u32::MAX), 1),
        block: (ATTN_BLOCK, 1, 1),
    }
}

/// A kernel that one thread does alone (a mean, the clipping factor).
pub fn single() -> Launch {
    Launch { grid: (1, 1, 1), block: (1, 1, 1) }
}

/// The two numbers the `adamw` kernel needs for a step, worked out as `midman-optim` works them
/// out: `lr / (1 - beta1^t)` and `sqrt(1 - beta2^t)`, with `t` the step counted from 1.
pub fn adamw_scalars(beta1: f32, beta2: f32, lr: f32, step: u64) -> (f32, f32) {
    let t = step as f64;
    let bias1 = (1.0 - f64::from(beta1).powf(t)) as f32;
    let bias2_sqrt = (1.0 - f64::from(beta2).powf(t)).sqrt() as f32;
    (lr / bias1, bias2_sqrt)
}

/// The factor a parameter is multiplied by before the step: weight decay applies to matrices
/// and embeddings (two axes or more) and not to the weights of the norms.
pub fn decay_factor(lr: f32, weight_decay: f32, axes: usize) -> f32 {
    if axes >= 2 {
        1.0 - lr * weight_decay
    } else {
        1.0
    }
}

/// The NVRTC target for a card of this compute capability: the kernels use `atomicAdd` on
/// doubles, which cards from 6.0 on have, so older ones are refused with a reason. A capability
/// that is not listed gets the nearest one below it (PTX runs on later cards).
///
/// # Errors
///
/// A message when the card is older than 6.0.
pub fn nvrtc_arch(major: i32, minor: i32) -> std::result::Result<&'static str, String> {
    match (major, minor) {
        (m, n) if m < 6 => Err(format!(
            "the card has compute capability {m}.{n}; the training kernels need 6.0 or newer (atomicAdd on doubles)"
        )),
        (6, _) => Ok("compute_60"),
        (7, 2) => Ok("compute_72"),
        (7, 5) => Ok("compute_75"),
        (7, _) => Ok("compute_70"),
        (8, 6) => Ok("compute_86"),
        (8, 7) => Ok("compute_87"),
        (8, 9) => Ok("compute_89"),
        (8, _) => Ok("compute_80"),
        _ => Ok("compute_90"),
    }
}

/// The name of every kernel in [`SOURCE`], in the order they are written.
pub const ENTRIES: [&str; 23] = [
    "matmul",
    "embed_fwd",
    "embed_bwd",
    "rmsnorm_fwd",
    "rmsnorm_bwd_dx",
    "rmsnorm_bwd_dw",
    "rope_fwd",
    "rope_bwd",
    "attn_fwd",
    "attn_bwd_prep",
    "attn_bwd_dq",
    "attn_bwd_dkv",
    "swiglu_fwd",
    "swiglu_bwd",
    "add",
    "add_inplace",
    "copy_f",
    "zero_f",
    "ce_fwd_bwd",
    "mean_f",
    "sumsq",
    "clip_factor",
    "adamw",
];

/// The CUDA C source of every kernel, to be compiled as one unit.
pub const SOURCE: &str = r#"
#define MAXHD 128

// begin matmul
// c = a' x b' (+ beta c). a' is m x k with a'[r][i] = a[r * a_rs + i * a_cs]; b' is k x n with
// b'[i][j] = b[i * b_rs + j * b_cs]. A matrix stored as it is has strides (width, 1); a
// transposed one has them swapped: one of each pair is 1. Blocks of 16 x 16 threads, TM x TN
// outputs of c each. Two buffers in shared memory, so that the next tile of each operand is
// fetched while the current one is multiplied. A grid with layers in z gives each layer a part
// of k to add into c, which must then hold beta * c already.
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

extern "C" __global__ void matmul(const float* a, const float* b, float* c, int m, int k, int n,
                                  int a_rs, int a_cs, int b_rs, int b_cs, float beta) {
    const int TM = 4;
    const int TN = 4;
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
// end matmul

// out[r] = table[ids[r]], one thread for each of the n x d numbers.
extern "C" __global__ void embed_fwd(const float* table, const int* ids, float* out, int n, int d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)n * d) {
        long long r = i / d;
        int col = (int)(i % d);
        out[i] = table[(long long)ids[r] * d + col];
    }
}

// dtable[ids[r]] += dout[r]. Rows that name the same token add up, so the additions are atomic.
extern "C" __global__ void embed_bwd(const float* dout, const int* ids, float* dtable, int n, int d) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)n * d) {
        long long r = i / d;
        int col = (int)(i % d);
        atomicAdd(&dtable[(long long)ids[r] * d + col], dout[i]);
    }
}

// y = x * (mean(x^2) + eps)^-0.5 * w, one thread for each row; inv keeps the factor of each row.
extern "C" __global__ void rmsnorm_fwd(const float* x, const float* w, float* y, float* inv,
                                       int rows, int d, float eps) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + (long long)r * d;
        float ss = 0.0f;
        for (int j = 0; j < d; j++) {
            ss += xr[j] * xr[j];
        }
        float s = 1.0f / sqrtf(ss / (float)d + eps);
        inv[r] = s;
        float* yr = y + (long long)r * d;
        for (int j = 0; j < d; j++) {
            yr[j] = xr[j] * s * w[j];
        }
    }
}

// dx += the gradient through the norm, one thread for each row. dx is added to because the
// norm sits on a residual branch: the gradient of the branch joins the one that went round it.
extern "C" __global__ void rmsnorm_bwd_dx(const float* x, const float* w, const float* dy,
                                          const float* inv, float* dx, int rows, int d) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) {
        const float* xr = x + (long long)r * d;
        const float* dyr = dy + (long long)r * d;
        float* dxr = dx + (long long)r * d;
        float s = inv[r];
        float dot = 0.0f;
        for (int j = 0; j < d; j++) {
            dot += dyr[j] * w[j] * xr[j];
        }
        float coef = s * s * s * dot / (float)d;
        for (int j = 0; j < d; j++) {
            dxr[j] += s * w[j] * dyr[j] - coef * xr[j];
        }
    }
}

// dw += the sum over rows of dy * x * inv, one thread for each column (no atomics: the order of
// the additions is the same every time).
extern "C" __global__ void rmsnorm_bwd_dw(const float* x, const float* dy, const float* inv,
                                          float* dw, int rows, int d) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < d) {
        float sum = 0.0f;
        for (int r = 0; r < rows; r++) {
            sum += dy[(long long)r * d + j] * x[(long long)r * d + j] * inv[r];
        }
        dw[j] += sum;
    }
}

// Rotates the two halves of every head of every row, in place: x1 c - x2 s and x2 c + x1 s.
// Row r is at position r % t; cs and sn are [positions, head_size / 2].
extern "C" __global__ void rope_fwd(float* x, const float* cs, const float* sn,
                                    int rows, int heads, int hd, int t) {
    int half = hd / 2;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)rows * heads * half) {
        int p = (int)(i % half);
        long long rest = i / half;
        int h = (int)(rest % heads);
        long long r = rest / heads;
        int pos = (int)(r % t);
        float* xp = x + (r * heads + h) * hd;
        float x1 = xp[p];
        float x2 = xp[half + p];
        float c = cs[pos * half + p];
        float s = sn[pos * half + p];
        xp[p] = x1 * c - x2 * s;
        xp[half + p] = x2 * c + x1 * s;
    }
}

// The same rotation backwards, for a gradient: the transpose of the turn is the turn the other way.
extern "C" __global__ void rope_bwd(float* dx, const float* cs, const float* sn,
                                    int rows, int heads, int hd, int t) {
    int half = hd / 2;
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (long long)rows * heads * half) {
        int p = (int)(i % half);
        long long rest = i / half;
        int h = (int)(rest % heads);
        long long r = rest / heads;
        int pos = (int)(r % t);
        float* xp = dx + (r * heads + h) * hd;
        float d1 = xp[p];
        float d2 = xp[half + p];
        float c = cs[pos * half + p];
        float s = sn[pos * half + p];
        xp[p] = d1 * c + d2 * s;
        xp[half + p] = d2 * c - d1 * s;
    }
}

// ---- Causal attention ----
//
// q is [rows, heads * hd], k and v are [rows, kv_heads * hd]; head h reads key/value head
// h / (heads / kv_heads). out has the shape of q, and lse the log of the softmax's sum, one for
// each (row, head), which the backward pass uses to rebuild the weights (the t x t table of
// weights is never kept). The launch is a line of blocks of ATT_B threads along the time for each
// (batch, head) (each (batch, key/value head) for dk and dv), in the y of the grid, and one
// thread for each query (key). A head of 16, 32 or 64 numbers (every kernel has the three
// "tiled" versions below, which are chosen when the block is ATT_B wide) stages the keys and
// values (the queries and gradients) of a tile in shared memory, so that a block reads them once
// and not once for each thread; any other head size, or another block width, runs the "plain"
// versions, which read everything from global memory and are correct and slow. Every thread of a
// block takes part in every barrier, so no thread leaves early in a tiled version; `live` says
// whether a thread has a query (key) at all.
#define ATT_B 64
#define ATT_TILE 1024
// The shared memory of each kernel, in numbers: ONE array in the kernel itself, which the tiled
// version of the head size at hand cuts up (the arrays a template declares would be added up for
// the three head sizes, and a block may declare 48 KB in all). The sizes are those of the head of
// 64, the largest; the key and value gradient's tile bounds (ATT_TILE / 16) are the largest.
#define ATT_SMEM_FWD (ATT_B * 65 + 2 * ATT_TILE)
#define ATT_SMEM_DQ (2 * ATT_B * 65 + 2 * ATT_TILE)
#define ATT_SMEM_DKV (2 * ATT_B * 65 + 2 * ATT_TILE + 2 * (ATT_TILE / 16))

static __device__ void attn_fwd_plain(const float* q, const float* k, const float* v, float* out,
                                      float* lse, int batch, int t, int heads, int kv_heads,
                                      int hd) {
    int tq = blockIdx.x * blockDim.x + threadIdx.x;
    if (tq >= t) {
        return;
    }
    int bh = blockIdx.y;
    int h = bh % heads;
    int b = bh / heads;
    int g = h / (heads / kv_heads);
    long long row = (long long)b * t + tq;
    const float* qp = q + (row * heads + h) * hd;
    float scale = 1.0f / sqrtf((float)hd);
    float acc[MAXHD];
    for (int d = 0; d < hd; d++) {
        acc[d] = 0.0f;
    }
    float m = -3.0e38f;
    float l = 0.0f;
    for (int tk = 0; tk <= tq; tk++) {
        long long krow = (long long)b * t + tk;
        const float* kp = k + (krow * kv_heads + g) * hd;
        const float* vp = v + (krow * kv_heads + g) * hd;
        float s = 0.0f;
        for (int d = 0; d < hd; d++) {
            s += qp[d] * kp[d];
        }
        s *= scale;
        float mn = fmaxf(m, s);
        float alpha = expf(m - mn);
        float p = expf(s - mn);
        l = l * alpha + p;
        for (int d = 0; d < hd; d++) {
            acc[d] = acc[d] * alpha + p * vp[d];
        }
        m = mn;
    }
    float invl = 1.0f / l;
    float* op = out + (row * heads + h) * hd;
    for (int d = 0; d < hd; d++) {
        op[d] = acc[d] * invl;
    }
    lse[row * heads + h] = m + logf(l);
}

template <int HD>
static __device__ void attn_fwd_tiled(float* smem, const float* q, const float* k, const float* v,
                                      float* out, float* lse, int batch, int t, int heads,
                                      int kv_heads) {
    const int TL = ATT_TILE / HD;
    float* qs = smem;
    float* ks = qs + ATT_B * (HD + 1);
    float* vs = ks + ATT_TILE;
    int bh = blockIdx.y;
    int h = bh % heads;
    int b = bh / heads;
    int g = h / (heads / kv_heads);
    int tq = blockIdx.x * ATT_B + threadIdx.x;
    bool live = tq < t;
    long long row = (long long)b * t + tq;
    float scale = 1.0f / sqrtf((float)HD);
    float acc[HD];
    for (int d = 0; d < HD; d++) {
        qs[threadIdx.x * (HD + 1) + d] = live ? q[(row * heads + h) * HD + d] : 0.0f;
        acc[d] = 0.0f;
    }
    float m = -3.0e38f;
    float l = 0.0f;
    int last = blockIdx.x * ATT_B + ATT_B - 1;
    if (last > t - 1) {
        last = t - 1;
    }
    for (int k0 = 0; k0 <= last; k0 += TL) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < ATT_TILE; idx += ATT_B) {
            int tk = k0 + idx / HD;
            float kk = 0.0f;
            float vv = 0.0f;
            if (tk <= last) {
                long long at = (((long long)b * t + tk) * kv_heads + g) * HD + idx % HD;
                kk = k[at];
                vv = v[at];
            }
            ks[idx] = kk;
            vs[idx] = vv;
        }
        __syncthreads();
        if (live) {
            int jn = tq - k0 + 1;
            if (jn > TL) {
                jn = TL;
            }
            const float* qr = qs + threadIdx.x * (HD + 1);
            for (int j = 0; j < jn; j++) {
                const float* kj = ks + j * HD;
                const float* vj = vs + j * HD;
                float s = 0.0f;
                for (int d = 0; d < HD; d++) {
                    s += qr[d] * kj[d];
                }
                s *= scale;
                float mn = fmaxf(m, s);
                float alpha = expf(m - mn);
                float p = expf(s - mn);
                l = l * alpha + p;
                for (int d = 0; d < HD; d++) {
                    acc[d] = acc[d] * alpha + p * vj[d];
                }
                m = mn;
            }
        }
    }
    if (live) {
        float invl = 1.0f / l;
        float* op = out + (row * heads + h) * HD;
        for (int d = 0; d < HD; d++) {
            op[d] = acc[d] * invl;
        }
        lse[row * heads + h] = m + logf(l);
    }
}

extern "C" __global__ void attn_fwd(const float* q, const float* k, const float* v, float* out,
                                    float* lse, int batch, int t, int heads, int kv_heads, int hd) {
    __shared__ float smem[ATT_SMEM_FWD];
    if (blockDim.x == ATT_B && hd == 16) {
        attn_fwd_tiled<16>(smem, q, k, v, out, lse, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 32) {
        attn_fwd_tiled<32>(smem, q, k, v, out, lse, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 64) {
        attn_fwd_tiled<64>(smem, q, k, v, out, lse, batch, t, heads, kv_heads);
    } else {
        attn_fwd_plain(q, k, v, out, lse, batch, t, heads, kv_heads, hd);
    }
}

// dsum[row, head] = the sum over the head's numbers of dout * out; one thread for each.
extern "C" __global__ void attn_bwd_prep(const float* dout, const float* out, float* dsum,
                                         int rows_heads, int hd) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows_heads) {
        float s = 0.0f;
        for (int d = 0; d < hd; d++) {
            s += dout[(long long)i * hd + d] * out[(long long)i * hd + d];
        }
        dsum[i] = s;
    }
}

// dq: the weights are rebuilt from lse, and each key adds ds * k to the gradient of its query,
// ds = p * (dout . v - dsum).
static __device__ void attn_bwd_dq_plain(const float* q, const float* k, const float* v,
                                         const float* dout, const float* lse, const float* dsum,
                                         float* dq, int batch, int t, int heads, int kv_heads,
                                         int hd) {
    int tq = blockIdx.x * blockDim.x + threadIdx.x;
    if (tq >= t) {
        return;
    }
    int bh = blockIdx.y;
    int h = bh % heads;
    int b = bh / heads;
    int g = h / (heads / kv_heads);
    long long row = (long long)b * t + tq;
    const float* qp = q + (row * heads + h) * hd;
    const float* dop = dout + (row * heads + h) * hd;
    float scale = 1.0f / sqrtf((float)hd);
    float lse_i = lse[row * heads + h];
    float dsum_i = dsum[row * heads + h];
    float acc[MAXHD];
    for (int d = 0; d < hd; d++) {
        acc[d] = 0.0f;
    }
    for (int tk = 0; tk <= tq; tk++) {
        long long krow = (long long)b * t + tk;
        const float* kp = k + (krow * kv_heads + g) * hd;
        const float* vp = v + (krow * kv_heads + g) * hd;
        float s = 0.0f;
        float dp = 0.0f;
        for (int d = 0; d < hd; d++) {
            s += qp[d] * kp[d];
            dp += dop[d] * vp[d];
        }
        float p = expf(s * scale - lse_i);
        float ds = p * (dp - dsum_i);
        for (int d = 0; d < hd; d++) {
            acc[d] += ds * kp[d];
        }
    }
    float* dqp = dq + (row * heads + h) * hd;
    for (int d = 0; d < hd; d++) {
        dqp[d] = acc[d] * scale;
    }
}

template <int HD>
static __device__ void attn_bwd_dq_tiled(float* smem, const float* q, const float* k,
                                         const float* v, const float* dout, const float* lse,
                                         const float* dsum, float* dq, int batch, int t, int heads,
                                         int kv_heads) {
    const int TL = ATT_TILE / HD;
    float* qs = smem;
    float* dos = qs + ATT_B * (HD + 1);
    float* ks = dos + ATT_B * (HD + 1);
    float* vs = ks + ATT_TILE;
    int bh = blockIdx.y;
    int h = bh % heads;
    int b = bh / heads;
    int g = h / (heads / kv_heads);
    int tq = blockIdx.x * ATT_B + threadIdx.x;
    bool live = tq < t;
    long long row = (long long)b * t + tq;
    float scale = 1.0f / sqrtf((float)HD);
    float lse_i = live ? lse[row * heads + h] : 0.0f;
    float dsum_i = live ? dsum[row * heads + h] : 0.0f;
    float acc[HD];
    for (int d = 0; d < HD; d++) {
        long long at = (row * heads + h) * HD + d;
        qs[threadIdx.x * (HD + 1) + d] = live ? q[at] : 0.0f;
        dos[threadIdx.x * (HD + 1) + d] = live ? dout[at] : 0.0f;
        acc[d] = 0.0f;
    }
    int last = blockIdx.x * ATT_B + ATT_B - 1;
    if (last > t - 1) {
        last = t - 1;
    }
    for (int k0 = 0; k0 <= last; k0 += TL) {
        __syncthreads();
        for (int idx = threadIdx.x; idx < ATT_TILE; idx += ATT_B) {
            int tk = k0 + idx / HD;
            float kk = 0.0f;
            float vv = 0.0f;
            if (tk <= last) {
                long long at = (((long long)b * t + tk) * kv_heads + g) * HD + idx % HD;
                kk = k[at];
                vv = v[at];
            }
            ks[idx] = kk;
            vs[idx] = vv;
        }
        __syncthreads();
        if (live) {
            int jn = tq - k0 + 1;
            if (jn > TL) {
                jn = TL;
            }
            const float* qr = qs + threadIdx.x * (HD + 1);
            const float* dor = dos + threadIdx.x * (HD + 1);
            for (int j = 0; j < jn; j++) {
                const float* kj = ks + j * HD;
                const float* vj = vs + j * HD;
                float s = 0.0f;
                float dp = 0.0f;
                for (int d = 0; d < HD; d++) {
                    s += qr[d] * kj[d];
                    dp += dor[d] * vj[d];
                }
                float p = expf(s * scale - lse_i);
                float ds = p * (dp - dsum_i);
                for (int d = 0; d < HD; d++) {
                    acc[d] += ds * kj[d];
                }
            }
        }
    }
    if (live) {
        float* dqp = dq + (row * heads + h) * HD;
        for (int d = 0; d < HD; d++) {
            dqp[d] = acc[d] * scale;
        }
    }
}

extern "C" __global__ void attn_bwd_dq(const float* q, const float* k, const float* v,
                                       const float* dout, const float* lse, const float* dsum,
                                       float* dq, int batch, int t, int heads, int kv_heads, int hd) {
    __shared__ float smem[ATT_SMEM_DQ];
    if (blockDim.x == ATT_B && hd == 16) {
        attn_bwd_dq_tiled<16>(smem, q, k, v, dout, lse, dsum, dq, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 32) {
        attn_bwd_dq_tiled<32>(smem, q, k, v, dout, lse, dsum, dq, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 64) {
        attn_bwd_dq_tiled<64>(smem, q, k, v, dout, lse, dsum, dq, batch, t, heads, kv_heads);
    } else {
        attn_bwd_dq_plain(q, k, v, dout, lse, dsum, dq, batch, t, heads, kv_heads, hd);
    }
}

// dk and dv, one thread for each key: the queries from the key on, of every query head that
// shares the key/value head, add to the gradient. There are no atomics, so the order of the
// additions is the same every time.
static __device__ void attn_bwd_dkv_plain(const float* q, const float* k, const float* v,
                                          const float* dout, const float* lse, const float* dsum,
                                          float* dk, float* dv, int batch, int t, int heads,
                                          int kv_heads, int hd) {
    int tk = blockIdx.x * blockDim.x + threadIdx.x;
    if (tk >= t) {
        return;
    }
    int bh = blockIdx.y;
    int g = bh % kv_heads;
    int b = bh / kv_heads;
    int groups = heads / kv_heads;
    long long krow = (long long)b * t + tk;
    const float* kp = k + (krow * kv_heads + g) * hd;
    const float* vp = v + (krow * kv_heads + g) * hd;
    float scale = 1.0f / sqrtf((float)hd);
    float dka[MAXHD];
    float dva[MAXHD];
    for (int d = 0; d < hd; d++) {
        dka[d] = 0.0f;
        dva[d] = 0.0f;
    }
    for (int hh = 0; hh < groups; hh++) {
        int h = g * groups + hh;
        for (int tq = tk; tq < t; tq++) {
            long long row = (long long)b * t + tq;
            const float* qp = q + (row * heads + h) * hd;
            const float* dop = dout + (row * heads + h) * hd;
            float s = 0.0f;
            float dp = 0.0f;
            for (int d = 0; d < hd; d++) {
                s += qp[d] * kp[d];
                dp += dop[d] * vp[d];
            }
            float p = expf(s * scale - lse[row * heads + h]);
            float ds = p * (dp - dsum[row * heads + h]);
            for (int d = 0; d < hd; d++) {
                dka[d] += ds * scale * qp[d];
                dva[d] += p * dop[d];
            }
        }
    }
    float* dkp = dk + (krow * kv_heads + g) * hd;
    float* dvp = dv + (krow * kv_heads + g) * hd;
    for (int d = 0; d < hd; d++) {
        dkp[d] = dka[d];
        dvp[d] = dva[d];
    }
}

template <int HD>
static __device__ void attn_bwd_dkv_tiled(float* smem, const float* q, const float* k,
                                          const float* v, const float* dout, const float* lse,
                                          const float* dsum, float* dk, float* dv, int batch,
                                          int t, int heads, int kv_heads) {
    const int TL = ATT_TILE / HD;
    float* kb = smem;
    float* vb = kb + ATT_B * (HD + 1);
    float* qs = vb + ATT_B * (HD + 1);
    float* dos = qs + ATT_TILE;
    float* ls = dos + ATT_TILE;
    float* dss = ls + TL;
    int bh = blockIdx.y;
    int g = bh % kv_heads;
    int b = bh / kv_heads;
    int groups = heads / kv_heads;
    int first = blockIdx.x * ATT_B;
    int tk = first + threadIdx.x;
    bool live = tk < t;
    long long krow = (long long)b * t + tk;
    float scale = 1.0f / sqrtf((float)HD);
    float dka[HD];
    float dva[HD];
    for (int d = 0; d < HD; d++) {
        long long at = (krow * kv_heads + g) * HD + d;
        kb[threadIdx.x * (HD + 1) + d] = live ? k[at] : 0.0f;
        vb[threadIdx.x * (HD + 1) + d] = live ? v[at] : 0.0f;
        dka[d] = 0.0f;
        dva[d] = 0.0f;
    }
    for (int hh = 0; hh < groups; hh++) {
        int h = g * groups + hh;
        for (int q0 = first - first % TL; q0 < t; q0 += TL) {
            __syncthreads();
            for (int idx = threadIdx.x; idx < ATT_TILE; idx += ATT_B) {
                int tq = q0 + idx / HD;
                float a = 0.0f;
                float c = 0.0f;
                if (tq < t) {
                    long long at = (((long long)b * t + tq) * heads + h) * HD + idx % HD;
                    a = q[at];
                    c = dout[at];
                }
                qs[idx] = a;
                dos[idx] = c;
            }
            for (int j = threadIdx.x; j < TL; j += ATT_B) {
                int tq = q0 + j;
                long long at = ((long long)b * t + tq) * heads + h;
                ls[j] = tq < t ? lse[at] : 0.0f;
                dss[j] = tq < t ? dsum[at] : 0.0f;
            }
            __syncthreads();
            if (live) {
                int j0 = tk - q0;
                if (j0 < 0) {
                    j0 = 0;
                }
                int j1 = t - q0;
                if (j1 > TL) {
                    j1 = TL;
                }
                const float* kr = kb + threadIdx.x * (HD + 1);
                const float* vr = vb + threadIdx.x * (HD + 1);
                for (int j = j0; j < j1; j++) {
                    const float* qj = qs + j * HD;
                    const float* dj = dos + j * HD;
                    float s = 0.0f;
                    float dp = 0.0f;
                    for (int d = 0; d < HD; d++) {
                        s += qj[d] * kr[d];
                        dp += dj[d] * vr[d];
                    }
                    float p = expf(s * scale - ls[j]);
                    float ds = p * (dp - dss[j]);
                    for (int d = 0; d < HD; d++) {
                        dka[d] += ds * scale * qj[d];
                        dva[d] += p * dj[d];
                    }
                }
            }
        }
    }
    if (live) {
        float* dkp = dk + (krow * kv_heads + g) * HD;
        float* dvp = dv + (krow * kv_heads + g) * HD;
        for (int d = 0; d < HD; d++) {
            dkp[d] = dka[d];
            dvp[d] = dva[d];
        }
    }
}

extern "C" __global__ void attn_bwd_dkv(const float* q, const float* k, const float* v,
                                        const float* dout, const float* lse, const float* dsum,
                                        float* dk, float* dv, int batch, int t, int heads,
                                        int kv_heads, int hd) {
    __shared__ float smem[ATT_SMEM_DKV];
    if (blockDim.x == ATT_B && hd == 16) {
        attn_bwd_dkv_tiled<16>(smem, q, k, v, dout, lse, dsum, dk, dv, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 32) {
        attn_bwd_dkv_tiled<32>(smem, q, k, v, dout, lse, dsum, dk, dv, batch, t, heads, kv_heads);
    } else if (blockDim.x == ATT_B && hd == 64) {
        attn_bwd_dkv_tiled<64>(smem, q, k, v, dout, lse, dsum, dk, dv, batch, t, heads, kv_heads);
    } else {
        attn_bwd_dkv_plain(q, k, v, dout, lse, dsum, dk, dv, batch, t, heads, kv_heads, hd);
    }
}

// act = silu(gate) * up, one thread for each number; gate and up are the two products.
extern "C" __global__ void swiglu_fwd(const float* gate, const float* up, float* act, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        act[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

// The gradients of both products from the gradient of act.
extern "C" __global__ void swiglu_bwd(const float* gate, const float* up, const float* dact,
                                      float* dgate, float* dup, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sg = 1.0f / (1.0f + expf(-g));
        float silu = g * sg;
        dup[i] = dact[i] * silu;
        dgate[i] = dact[i] * up[i] * sg * (1.0f + g * (1.0f - sg));
    }
}

// c = a + b.
extern "C" __global__ void add(const float* a, const float* b, float* c, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

// a += b.
extern "C" __global__ void add_inplace(float* a, const float* b, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] += b[i];
    }
}

// dst = src.
extern "C" __global__ void copy_f(const float* src, float* dst, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// a = 0.
extern "C" __global__ void zero_f(float* a, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        a[i] = 0.0f;
    }
}

// The cross-entropy of each row of logits [n, v] against its target, and its gradient
// (softmax - one-hot) / n, one thread for each row. row_loss keeps the loss of each row.
extern "C" __global__ void ce_fwd_bwd(const float* logits, const int* targets, float* dlogits,
                                      float* row_loss, int n, int v) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < n) {
        const float* row = logits + (long long)r * v;
        float* drow = dlogits + (long long)r * v;
        int target = targets[r];
        float mx = row[0];
        for (int j = 1; j < v; j++) {
            mx = fmaxf(mx, row[j]);
        }
        float sum = 0.0f;
        for (int j = 0; j < v; j++) {
            sum += expf(row[j] - mx);
        }
        row_loss[r] = mx + logf(sum) - row[target];
        for (int j = 0; j < v; j++) {
            drow[j] = (expf(row[j] - mx) / sum - (j == target ? 1.0f : 0.0f)) / (float)n;
        }
    }
}

// out[0] = the mean of x[0..n], added up in double in index order, by one thread.
extern "C" __global__ void mean_f(const float* x, float* out, int n) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        double total = 0.0;
        for (int i = 0; i < n; i++) {
            total += (double)x[i];
        }
        out[0] = (float)(total / (double)n);
    }
}

// acc[0] += the sum of squares of g[0..n]. Blocks of 256 threads; each thread steps through the
// array, the block adds its threads up in double, and one atomic addition for each block.
extern "C" __global__ void sumsq(const float* g, long long n, double* acc) {
    __shared__ double part[256];
    int tid = threadIdx.x;
    long long i = (long long)blockIdx.x * 256 + tid;
    long long stride = (long long)gridDim.x * 256;
    double s = 0.0;
    for (; i < n; i += stride) {
        s += (double)g[i] * (double)g[i];
    }
    part[tid] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            part[tid] += part[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(acc, part[0]);
    }
}

// out[0] = the factor that brings a gradient of norm sqrt(acc[0]) down to max_norm (1 if it is
// not above), out[1] = the norm: what clip_global_norm does, with no trip to the host.
extern "C" __global__ void clip_factor(const double* acc, float max_norm, float* out) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        float norm = (float)sqrt(acc[0]);
        out[1] = norm;
        out[0] = norm > max_norm ? max_norm / (norm + 1e-6f) : 1.0f;
    }
}

// AdamW on n numbers, as midman-optim does it: decay, first moment, second moment, step. The
// gradient is multiplied by clip[0] first. step_size is lr / (1 - beta1^t) and bias2_sqrt is
// sqrt(1 - beta2^t), worked out by the caller.
extern "C" __global__ void adamw(float* x, const float* g, float* m, float* v, long long n,
                                 const float* clip, float beta1, float beta2, float eps,
                                 float decay, float step_size, float bias2_sqrt) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float grad = g[i] * clip[0];
        float xi = x[i] * decay;
        float mi = beta1 * m[i] + (1.0f - beta1) * grad;
        float vi = beta2 * v[i] + (1.0f - beta2) * grad * grad;
        xi -= step_size * mi / (sqrtf(vi) / bias2_sqrt + eps);
        x[i] = xi;
        m[i] = mi;
        v[i] = vi;
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_a_kernel_in_the_source_and_every_kernel_is_an_entry() {
        for name in ENTRIES {
            assert!(SOURCE.contains(&format!("extern \"C\" __global__ void {name}(")), "{name}");
        }
        assert_eq!(SOURCE.matches("__global__ void ").count(), ENTRIES.len());
        let mut sorted = ENTRIES.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), ENTRIES.len(), "an entry is named twice");
    }

    #[test]
    fn a_line_of_threads_covers_every_element_rounded_up_and_never_has_no_block() {
        assert_eq!(linear(1).grid, (1, 1, 1));
        assert_eq!(linear(0).grid, (1, 1, 1));
        assert_eq!(linear(256).grid.0, 1);
        assert_eq!(linear(257).grid.0, 2);
        assert_eq!(linear(2048 * 192).grid.0, 1536);
        assert_eq!(linear(5).block, (256, 1, 1));
        assert_eq!(single(), Launch { grid: (1, 1, 1), block: (1, 1, 1) });
    }

    #[test]
    fn the_matrix_product_has_a_64_by_64_tile_for_each_block_with_columns_first() {
        let grid = |m, k, n| matmul(m, k, n, 0.0).0.grid;
        assert_eq!(grid(2048, 192, 192), (3, 32, 1));
        assert_eq!(grid(64, 16, 64), (1, 1, 1));
        assert_eq!(grid(65, 16, 64), (1, 2, 1));
        assert_eq!(grid(64, 16, 65), (2, 1, 1));
        assert_eq!(grid(1, 1, 1), (1, 1, 1));
        assert_eq!(matmul(5, 5, 5, 0.0).0.block, (16, 16, 1));
        // A weight gradient: nine blocks, and a k of 2048 allows eight layers.
        assert_eq!(grid(192, 2048, 192), (3, 3, 8));
        // 24 blocks want four layers to reach 80.
        assert_eq!(grid(192, 2048, 512), (8, 3, 4));
        // Enough blocks already, or k too short.
        assert_eq!(grid(4096, 2048, 192), (3, 64, 1));
        assert_eq!(grid(64, 511, 64), (1, 1, 1));
        assert_eq!(grid(64, 512, 64), (1, 1, 2));
        assert_eq!(grid(64, 100_000, 64), (1, 1, 80));
        // Layers add into c: it is zeroed first for a beta of 0, left as it is for 1, and any
        // other beta is not cut. A product that is not cut is never zeroed.
        let of = |k, beta| {
            let (launch, zero) = matmul(64, k, 64, beta);
            (launch.grid.2, zero)
        };
        assert_eq!(of(512, 0.0), (2, true));
        assert_eq!(of(512, 1.0), (2, false));
        assert_eq!(of(512, 0.5), (1, false));
        assert_eq!(of(16, 0.0), (1, false));
        assert!(SOURCE.contains("int tid = ty * 16 + tx;"));
    }

    #[test]
    fn the_sum_of_squares_uses_blocks_of_the_size_the_kernel_assumes_and_caps_the_grid() {
        assert_eq!(sum_of_squares(10).grid, (1, 1, 1));
        assert_eq!(sum_of_squares(2048).grid, (1, 1, 1));
        assert_eq!(sum_of_squares(2049).grid, (2, 1, 1));
        assert_eq!(sum_of_squares(100_000_000).grid, (1024, 1, 1));
        assert_eq!(sum_of_squares(5).block.0, BLOCK);
        assert!(SOURCE.contains("__shared__ double part[256];"));
        assert_eq!(BLOCK, 256);
    }

    #[test]
    fn the_optimiser_scalars_are_the_ones_the_cpu_optimiser_uses() {
        // Step 1 with the usual betas: bias1 = 1 - 0.9 = 0.1 and bias2 = 1 - 0.95.
        let (step_size, bias2_sqrt) = adamw_scalars(0.9, 0.95, 0.001, 1);
        assert!((step_size - 0.001 / 0.1).abs() < 1e-7, "{step_size}");
        assert!((bias2_sqrt - 0.05f32.sqrt()).abs() < 1e-7, "{bias2_sqrt}");
        // Later steps: the bias terms go to 1 and the step size to lr.
        let (late, late2) = adamw_scalars(0.9, 0.95, 0.001, 1000);
        assert!((late - 0.001).abs() < 1e-8 && (late2 - 1.0).abs() < 1e-6);
        let (s3, b3) = adamw_scalars(0.9, 0.99, 0.1, 3);
        assert!((s3 - 0.1 / (1.0 - 0.9f32.powi(3))).abs() < 1e-6);
        assert!((b3 - (1.0 - 0.99f32.powi(3)).sqrt()).abs() < 1e-6);
    }

    #[test]
    fn only_matrices_and_embeddings_are_decayed() {
        assert!((decay_factor(0.1, 0.1, 2) - 0.99).abs() < 1e-7);
        assert!((decay_factor(0.1, 0.1, 3) - 0.99).abs() < 1e-7);
        assert_eq!(decay_factor(0.1, 0.1, 1), 1.0);
        assert_eq!(decay_factor(0.1, 0.1, 0), 1.0);
        assert_eq!(decay_factor(0.0, 0.1, 2), 1.0);
    }

    #[test]
    fn the_nvrtc_target_follows_the_cards_capability_and_refuses_cards_without_double_atomics() {
        let table = [
            ((6, 0), "compute_60"),
            ((6, 1), "compute_60"),
            ((7, 0), "compute_70"),
            ((7, 2), "compute_72"),
            ((7, 5), "compute_75"),
            ((8, 0), "compute_80"),
            ((8, 6), "compute_86"),
            ((8, 7), "compute_87"),
            ((8, 9), "compute_89"),
            ((9, 0), "compute_90"),
            ((10, 0), "compute_90"),
            ((12, 0), "compute_90"),
            // Not listed: the nearest one below.
            ((7, 1), "compute_70"),
            ((8, 3), "compute_80"),
        ];
        for ((major, minor), want) in table {
            assert_eq!(nvrtc_arch(major, minor).unwrap(), want, "{major}.{minor}");
        }
        for (major, minor) in [(5, 2), (3, 7), (0, 0)] {
            let error = nvrtc_arch(major, minor).unwrap_err();
            assert!(
                error.contains(&format!("{major}.{minor}")) && error.contains("6.0 or newer"),
                "{error}"
            );
        }
    }

    #[test]
    fn the_largest_head_the_kernels_hold_matches_their_array_size() {
        assert!(SOURCE.contains(&format!("#define MAXHD {MAX_HEAD}")));
    }

    #[test]
    fn the_attention_launch_is_a_line_of_blocks_along_the_time_for_each_head() {
        assert_eq!(ATTN_BLOCK, 64);
        assert!(SOURCE.contains(&format!("#define ATT_B {ATTN_BLOCK}")));
        let l = attention(48, 256);
        assert_eq!((l.grid, l.block), ((4, 48, 1), (64, 1, 1)));
        assert_eq!(attention(1, 1).grid, (1, 1, 1));
        assert_eq!(attention(2, 64).grid, (1, 2, 1));
        assert_eq!(attention(2, 65).grid, (2, 2, 1));
        assert_eq!(attention(3, 129).grid, (3, 3, 1));
        // Never an empty grid, and too many heads saturate rather than wrap.
        assert_eq!(attention(0, 0).grid, (1, 1, 1));
        assert_eq!(attention(usize::MAX, 10).grid.1, u32::MAX);
        assert_eq!(MAX_GRID_Y, 65_535);
    }

    #[test]
    fn the_tiled_attention_is_chosen_for_three_head_sizes_by_every_one_of_the_three_kernels() {
        for hd in [16, 32, 64] {
            let dispatch = format!("blockDim.x == ATT_B && hd == {hd}");
            assert_eq!(SOURCE.matches(&dispatch).count(), 3, "{hd}");
        }
        assert_eq!(SOURCE.matches("blockDim.x == ATT_B && hd == ").count(), 9);
        assert!(SOURCE.contains("#define ATT_TILE 1024"));
    }

    /// The text of the attention kernels in the source.
    fn attention_source() -> &'static str {
        let start = SOURCE.find("// ---- Causal attention ----").unwrap();
        let end = SOURCE.find("// act = silu(gate) * up").unwrap();
        &SOURCE[start..end]
    }

    #[test]
    fn a_kernel_declares_its_shared_memory_once_because_the_arrays_of_every_head_size_would_add_up()
    {
        // Drop 50 declared the arrays in the tiled templates, and a kernel with the versions for
        // three head sizes then had 84,352 bytes (the key and value gradient), against the 49,152
        // a block may declare: the driver refused the module (CUDA_ERROR_INVALID_PTX). The three
        // entries have one array each, and nothing else in the attention declares any.
        let text = attention_source();
        assert_eq!(text.matches("__shared__").count(), 3, "{}", text.matches("__shared__").count());
        for (entry, size) in [
            ("attn_fwd", "ATT_SMEM_FWD"),
            ("attn_bwd_dq", "ATT_SMEM_DQ"),
            ("attn_bwd_dkv", "ATT_SMEM_DKV"),
        ] {
            let at = text.find(&format!("extern \"C\" __global__ void {entry}(")).unwrap();
            let body = &text[at..];
            let declared = body.find(&format!("__shared__ float smem[{size}];")).unwrap();
            let next = body[1..].find("extern \"C\"").map_or(body.len(), |n| n + 1);
            assert!(declared < next, "{entry} declares {size} in another kernel");
        }
        for define in [
            "#define ATT_SMEM_FWD (ATT_B * 65 + 2 * ATT_TILE)",
            "#define ATT_SMEM_DQ (2 * ATT_B * 65 + 2 * ATT_TILE)",
            "#define ATT_SMEM_DKV (2 * ATT_B * 65 + 2 * ATT_TILE + 2 * (ATT_TILE / 16))",
        ] {
            assert!(text.contains(define), "{define}");
        }
    }

    #[test]
    fn the_shared_memory_each_tiled_version_cuts_up_fits_its_kernels_array_and_48_kilobytes() {
        // The numbers each version takes from the array (rows of the block's own queries or keys
        // are padded by one number; the tile is 1,024 numbers; the key and value gradient also
        // keeps a tile's lse and dsum), against the kernel's array and what a block may declare.
        let (block, tile) = (64usize, 1024usize);
        let (fwd_size, dq_size, dkv_size) = (
            block * 65 + 2 * tile,
            2 * block * 65 + 2 * tile,
            2 * block * 65 + 2 * tile + 2 * (tile / 16),
        );
        for hd in [16usize, 32, 64] {
            let fwd = block * (hd + 1) + 2 * tile;
            let dq = 2 * block * (hd + 1) + 2 * tile;
            let dkv = 2 * block * (hd + 1) + 2 * tile + 2 * (tile / hd);
            assert!(fwd <= fwd_size && dq <= dq_size && dkv <= dkv_size, "head {hd}");
        }
        // The head of 64 is the one that needs the most, and the sizes are exactly what ptxas
        // reported for the kernels (24,832, 41,472 and 41,984 bytes).
        assert_eq!((fwd_size * 4, dq_size * 4, dkv_size * 4), (24_832, 41_472, 41_984));
        for bytes in [fwd_size * 4, dq_size * 4, dkv_size * 4] {
            assert!(bytes <= 48 * 1024, "{bytes}");
        }
    }
}
