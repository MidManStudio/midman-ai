// ============================================================================
// NOTICE: Full documentation, design decisions, and fix history for this file
// live in docs/midman-gpu.md, section "kernels.rs"
// ============================================================================
//! The matrix-product kernels the probe times: `c = a x b` for `f32` matrices, each operand
//! stored by rows or by columns, as the training step needs them.
//!
//! There is one source, the training step's `matmul` in [`crate::ops::SOURCE`], and the probe
//! also builds it with larger thread tiles:
//!
//! - `train`: as the step runs it, 4 x 4 outputs for each thread;
//! - `pipe84`, `pipe88`: 8 x 4 and 8 x 8 outputs (rows by columns), which may suit the wider
//!   matrices of a larger model.
//!
//! The source is plain CUDA C that also compiles as C++ with a few macros, which is how
//! `tests/kernels_host.rs` runs each of them on the CPU, thread by thread, and compares it with a
//! reference before any GPU time is spent.

use crate::ops;

/// The entry point (`extern "C" __global__`) of every variant.
pub const ENTRY: &str = "matmul";

/// Threads in a block of every variant: x then y.
pub const BLOCK: (u32, u32) = (16, 16);

/// One way of building the matrix product. Every one takes
/// `(a, b, c, m, k, n, a_rs, a_cs, b_rs, b_cs, beta)`: element `(i, t)` of the `m x k` left
/// operand is `a[i * a_rs + t * a_cs]`, element `(t, j)` of the `k x n` right one is
/// `b[t * b_rs + j * b_cs]`, and `c` is `m x n` by rows. One of each operand's two strides is 1,
/// as [`strides`] gives them: the kernel reads along that side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Kernel {
    /// The name in reports.
    pub name: &'static str,
    /// Columns of the output one block computes.
    pub tile_n: u32,
    /// Rows of the output one block computes.
    pub tile_m: u32,
}

impl Kernel {
    /// The CUDA C of this variant: the `matmul` of the training source, with its helpers and
    /// this thread tile.
    pub fn source(&self) -> String {
        let (_, rest) = ops::SOURCE.split_once("// begin matmul\n").unwrap_or_default();
        let (body, _) = rest.split_once("// end matmul").unwrap_or_default();
        body.replace("const int TM = 4;", &format!("const int TM = {};", self.tile_m / 16))
            .replace("const int TN = 4;", &format!("const int TN = {};", self.tile_n / 16))
    }

    /// The grid for an `m x k` by `k x n` product ([`ops::product_grid`]). With more than one
    /// layer in z the kernel only adds into `c`, which must be zeroed before.
    pub fn grid(&self, m: usize, k: usize, n: usize) -> (u32, u32, u32) {
        ops::product_grid(m, k, n, self.tile_m, self.tile_n)
    }
}

/// Every variant, the training step's own first.
pub const KERNELS: [Kernel; 3] = [
    Kernel { name: "train", tile_n: 64, tile_m: 64 },
    Kernel { name: "pipe84", tile_n: 64, tile_m: 128 },
    Kernel { name: "pipe88", tile_n: 128, tile_m: 128 },
];

/// `[a_rs, a_cs, b_rs, b_cs]` for an `m x k` by `k x n` product: `a_t` says the left operand is
/// stored `k x m`, `b_t` that the right one is stored `n x k`.
pub fn strides(m: usize, k: usize, n: usize, a_t: bool, b_t: bool) -> [usize; 4] {
    let [a_rs, a_cs] = if a_t { [1, m] } else { [k, 1] };
    let [b_rs, b_cs] = if b_t { [1, k] } else { [n, 1] };
    [a_rs, a_cs, b_rs, b_cs]
}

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

    #[test]
    fn strides_say_how_each_operand_is_stored() {
        assert_eq!(strides(2, 3, 5, false, false), [3, 1, 5, 1]);
        assert_eq!(strides(2, 3, 5, true, false), [1, 2, 5, 1]);
        assert_eq!(strides(2, 3, 5, false, true), [3, 1, 1, 3]);
        assert_eq!(strides(2, 3, 5, true, true), [1, 2, 1, 3]);
    }

    #[test]
    fn the_first_variant_is_launched_and_written_as_the_training_step_has_it() {
        let train = KERNELS[0];
        assert_eq!(train.name, "train");
        assert!(ops::SOURCE.contains(&train.source()));
        for (m, k, n) in [(2048, 192, 192), (192, 2048, 512), (64, 512, 64)] {
            let (launch, _) = ops::matmul(m, k, n, 0.0);
            assert_eq!(train.grid(m, k, n), launch.grid);
            assert_eq!((launch.block.0, launch.block.1), BLOCK);
        }
        // Larger tiles give fewer blocks, so they are cut further.
        assert_eq!(KERNELS[1].grid(192, 2048, 192), (3, 2, 8));
        assert_eq!(KERNELS[2].grid(192, 2048, 192), (2, 2, 8));
        assert_eq!(KERNELS[2].grid(2048, 192, 4096), (32, 16, 1));
    }

    #[test]
    fn each_variant_is_the_one_kernel_with_its_own_thread_tile() {
        let entry = format!("extern \"C\" __global__ void {ENTRY}(");
        let mut names = Vec::new();
        for k in KERNELS {
            let source = k.source();
            assert_eq!(source.matches(&entry).count(), 1, "{}", k.name);
            assert_eq!(source.matches("__global__").count(), 1, "{}", k.name);
            assert_eq!((k.tile_m % 16, k.tile_n % 16), (0, 0), "{}", k.name);
            assert!(source.contains(&format!("const int TM = {};", k.tile_m / 16)), "{}", k.name);
            assert!(source.contains(&format!("const int TN = {};", k.tile_n / 16)), "{}", k.name);
            // Both buffers fit the 48 KiB a block may declare.
            assert!(2 * 16 * (k.tile_m + k.tile_n) * 4 <= 48 * 1024, "{}", k.name);
            assert_eq!(source.matches("__shared__").count(), 2, "{}", k.name);
            assert!(!names.contains(&k.name));
            names.push(k.name);
        }
        assert_eq!(names, ["train", "pipe84", "pipe88"]);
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
