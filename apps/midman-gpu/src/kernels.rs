// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "kernels.rs"
// ============================================================================
//! The CUDA kernels: `c = a x b` for row-major `f32` matrices, `a` is `m x k`, `b` is `k x n`.
//!
//! Three kernels, from the one anyone would write to the one that shows what the card can do:
//! `naive` (one output for each thread, every operand read from global memory), `tiled` (the
//! same through 32 x 32 tiles in shared memory) and `regtile` (64 x 64 tiles of the output for
//! each block, 4 x 4 outputs for each thread, so every value read from shared memory is used
//! four times). The source is plain CUDA C that also compiles as C++ with a few macros, which
//! is how `tests/kernels_host.rs` runs every kernel on the CPU, thread by thread, and compares
//! it with a reference before any GPU time is spent.

/// A kernel: its source, its entry point and how a launch is shaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernel {
    /// The name in reports.
    pub name: &'static str,
    /// The entry point (`extern "C" __global__`) in [`Kernel::source`].
    pub entry: &'static str,
    /// CUDA C source of the whole kernel.
    pub source: &'static str,
    /// Threads in a block: x then y.
    pub block: (u32, u32),
    /// Columns of the output one block computes.
    pub tile_n: u32,
    /// Rows of the output one block computes.
    pub tile_m: u32,
}

impl Kernel {
    /// The grid for an `m x n` output: blocks in x (columns) and y (rows), rounded up.
    pub fn grid(&self, m: usize, n: usize) -> (u32, u32) {
        let blocks = |total: usize, tile: u32| {
            u32::try_from(total.div_ceil(tile as usize)).unwrap_or(u32::MAX)
        };
        (blocks(n, self.tile_n), blocks(m, self.tile_m))
    }
}

/// One output for each thread; everything read from global memory.
pub const NAIVE: &str = r#"
extern "C" __global__ void matmul_naive(const float* a, const float* b, float* c, int m, int k, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < m && col < n) {
        float sum = 0.0f;
        for (int i = 0; i < k; i++) {
            sum += a[row * k + i] * b[i * n + col];
        }
        c[row * n + col] = sum;
    }
}
"#;

/// One output for each thread, through 32 x 32 tiles in shared memory.
pub const TILED: &str = r#"
#define TILE 32
extern "C" __global__ void matmul_tiled(const float* a, const float* b, float* c, int m, int k, int n) {
    __shared__ float as[TILE][TILE];
    __shared__ float bs[TILE][TILE];
    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float sum = 0.0f;
    for (int t = 0; t < (k + TILE - 1) / TILE; t++) {
        int ac = t * TILE + threadIdx.x;
        int br = t * TILE + threadIdx.y;
        as[threadIdx.y][threadIdx.x] = (row < m && ac < k) ? a[row * k + ac] : 0.0f;
        bs[threadIdx.y][threadIdx.x] = (br < k && col < n) ? b[br * n + col] : 0.0f;
        __syncthreads();
        for (int i = 0; i < TILE; i++) {
            sum += as[threadIdx.y][i] * bs[i][threadIdx.x];
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        c[row * n + col] = sum;
    }
}
"#;

/// 64 x 64 output tiles for each block of 16 x 16 threads, 4 x 4 outputs for each thread.
pub const REGTILE: &str = r#"
#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4
extern "C" __global__ void matmul_regtile(const float* a, const float* b, float* c, int m, int k, int n) {
    __shared__ float as[BK][BM];
    __shared__ float bs[BK][BN];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int row_base = blockIdx.y * BM;
    int col_base = blockIdx.x * BN;
    float acc[TM][TN];
    for (int x = 0; x < TM; x++) {
        for (int y = 0; y < TN; y++) {
            acc[x][y] = 0.0f;
        }
    }
    for (int t = 0; t < k; t += BK) {
        for (int l = 0; l < 4; l++) {
            int idx = tid + l * 256;
            int ar = idx / BK;
            int ac = idx % BK;
            int gr = row_base + ar;
            int gc = t + ac;
            as[ac][ar] = (gr < m && gc < k) ? a[gr * k + gc] : 0.0f;
        }
        for (int l = 0; l < 4; l++) {
            int idx = tid + l * 256;
            int br = idx / BN;
            int bc = idx % BN;
            int gr = t + br;
            int gc = col_base + bc;
            bs[br][bc] = (gr < k && gc < n) ? b[gr * n + gc] : 0.0f;
        }
        __syncthreads();
        for (int i = 0; i < BK; i++) {
            float ra[TM];
            float rb[TN];
            for (int x = 0; x < TM; x++) {
                ra[x] = as[i][ty * TM + x];
            }
            for (int y = 0; y < TN; y++) {
                rb[y] = bs[i][tx * TN + y];
            }
            for (int x = 0; x < TM; x++) {
                for (int y = 0; y < TN; y++) {
                    acc[x][y] += ra[x] * rb[y];
                }
            }
        }
        __syncthreads();
    }
    for (int x = 0; x < TM; x++) {
        for (int y = 0; y < TN; y++) {
            int r = row_base + ty * TM + x;
            int cc = col_base + tx * TN + y;
            if (r < m && cc < n) {
                c[r * n + cc] = acc[x][y];
            }
        }
    }
}
"#;

/// Every kernel, the simplest first.
pub const KERNELS: [Kernel; 3] = [
    Kernel {
        name: "naive",
        entry: "matmul_naive",
        source: NAIVE,
        block: (16, 16),
        tile_n: 16,
        tile_m: 16,
    },
    Kernel {
        name: "tiled",
        entry: "matmul_tiled",
        source: TILED,
        block: (32, 32),
        tile_n: 32,
        tile_m: 32,
    },
    Kernel {
        name: "regtile",
        entry: "matmul_regtile",
        source: REGTILE,
        block: (16, 16),
        tile_n: 64,
        tile_m: 64,
    },
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_grid_covers_the_output_rounded_up_with_columns_first() {
        let tiled = KERNELS[1];
        assert_eq!(tiled.grid(64, 64), (2, 2));
        assert_eq!(tiled.grid(65, 64), (2, 3));
        assert_eq!(tiled.grid(64, 65), (3, 2));
        assert_eq!(tiled.grid(1, 1), (1, 1));
        // Rows 2048 and columns 192 for the 64 x 64 tiles: 3 blocks across, 32 down.
        assert_eq!(KERNELS[2].grid(2048, 192), (3, 32));
        assert_eq!(KERNELS[0].grid(2048, 4096), (256, 128));
    }

    #[test]
    fn each_kernel_is_cuda_source_with_its_own_entry_point_and_a_block_the_card_allows() {
        let mut names = Vec::new();
        for k in KERNELS {
            assert!(
                k.source.contains(&format!("extern \"C\" __global__ void {}(", k.entry)),
                "{}",
                k.name
            );
            assert!(k.entry.ends_with(k.name), "{}", k.name);
            assert!(k.block.0 * k.block.1 <= 1024, "{}", k.name);
            // A block of threads fills a tile of the output exactly, or each thread does a share.
            assert!(k.tile_m >= k.block.1 && k.tile_n >= k.block.0, "{}", k.name);
            assert!(!names.contains(&k.name));
            names.push(k.name);
        }
        // Shared memory stays under the 48 KiB every card gives a block.
        assert!(KERNELS[1].source.contains("as[TILE][TILE]") && 2 * 32 * 32 * 4 <= 48 * 1024);
        assert!(KERNELS[2].source.contains("as[BK][BM]") && (16 * 64 + 16 * 64) * 4 <= 48 * 1024);
    }
}
