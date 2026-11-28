//! Raw slice kernels: matrix multiply and transpose.
//!
//! All matrices are row-major. The matmul uses a register-blocked micro-kernel
//! (an `MR x NR` tile of the output is accumulated in local arrays that LLVM keeps
//! in SIMD registers) and splits the output rows across threads with rayon. The
//! slices are plain `&[f32]` / `&mut [f32]`, which are `Send`/`Sync`, so this works
//! even though the autograd graph that calls it uses single-threaded `Rc`.

use rayon::prelude::*;

/// Rows of the output tile computed by one micro-kernel call.
const MR: usize = 4;
/// Columns of the output tile (two AVX2 vectors, one AVX-512 vector, four NEON vectors).
const NR: usize = 16;
/// Block of the shared dimension processed per pass (keeps a `KC x n` panel of B hot).
const KC: usize = 256;
/// Below this many multiply-adds, threading costs more than it saves.
const PAR_THRESHOLD: usize = 1 << 15;

/// Fused multiply-add when the target has it; plain `a * b + c` otherwise (calling
/// `mul_add` without hardware FMA falls back to a slow libm routine).
#[inline(always)]
pub fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_feature = "fma", target_arch = "aarch64"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_feature = "fma", target_arch = "aarch64")))]
    {
        a * b + c
    }
}

/// Dot product with several independent accumulators so it vectorises.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    const LANES: usize = 8;
    let mut acc = [0.0f32; LANES];
    let chunks = a.len() / LANES * LANES;
    for (ca, cb) in a[..chunks].chunks_exact(LANES).zip(b[..chunks].chunks_exact(LANES)) {
        for i in 0..LANES {
            acc[i] = fmadd(ca[i], cb[i], acc[i]);
        }
    }
    let mut sum = acc.iter().sum::<f32>();
    for i in chunks..a.len() {
        sum = fmadd(a[i], b[i], sum);
    }
    sum
}

/// `y += alpha * x`
#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = fmadd(alpha, xi, *yi);
    }
}

/// `c[m×n] = a[m×k] · b[k×n]` (overwrites `c`).
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "matmul: a has wrong length");
    gemm::<false>(a, b, c, m, k, n);
}

/// `c[m×n] = a[m×k] · b[n×k]^T`
///
/// `b` is transposed up front so the hot loop reads it contiguously. In a linear layer
/// `b` is a weight matrix, so this copy is small compared to the multiply.
pub fn matmul_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(b.len(), n * k, "matmul_nt: b has wrong length");
    let mut bt = vec![0.0; k * n];
    transpose(b, &mut bt, n, k);
    matmul(a, &bt, c, m, k, n);
}

/// `c[m×n] = a[k×m]^T · b[k×n]`
///
/// The micro-kernel reads `a` in its stored layout (for each `p`, the `MR` values it
/// needs are contiguous in row `p`), so no transpose is needed. This is the weight
/// gradient `x^T · dy`, where `k` (batch × sequence) is large.
pub fn matmul_tn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, m: usize, n: usize) {
    assert_eq!(a.len(), k * m, "matmul_tn: a has wrong length");
    gemm::<true>(a, b, c, m, k, n);
}

/// Shared driver. `TRANS_A` selects whether element `(i, p)` of A lives at
/// `a[i * k + p]` (false) or `a[p * m + i]` (true).
///
/// Loops over blocks of `KC` along the shared dimension so the `KC x n` panel of B
/// being multiplied stays in cache while every row block uses it; within a block, the
/// output rows are split across threads in groups of `MR`.
fn gemm<const TRANS_A: bool>(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(b.len(), k * n, "matmul: b has wrong length");
    assert_eq!(c.len(), m * n, "matmul: c has wrong length");
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let shape = Shape { m, k, n };
    for k0 in (0..k).step_by(KC) {
        let kc = KC.min(k - k0);
        // The first k-block overwrites c, later ones accumulate into it.
        let accumulate = k0 > 0;
        let block = |(blk, c_blk): (usize, &mut [f32])| {
            row_block::<TRANS_A>(a, b, c_blk, blk * MR, k0..k0 + kc, accumulate, shape)
        };
        if m * kc * n < PAR_THRESHOLD {
            c.chunks_mut(MR * n).enumerate().for_each(block);
        } else {
            c.par_chunks_mut(MR * n).enumerate().for_each(block);
        }
    }
}

#[derive(Clone, Copy)]
struct Shape {
    m: usize,
    k: usize,
    n: usize,
}

/// Element `(i, p)` of A.
#[inline(always)]
fn a_at<const TRANS_A: bool>(a: &[f32], i: usize, p: usize, s: Shape) -> f32 {
    if TRANS_A {
        a[p * s.m + i]
    } else {
        a[i * s.k + p]
    }
}

/// Computes up to `MR` output rows starting at row `i0`, over the k-range `ks`.
fn row_block<const TRANS_A: bool>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    i0: usize,
    ks: std::ops::Range<usize>,
    accumulate: bool,
    s: Shape,
) {
    let rows = c.len() / s.n;
    let mut j0 = 0;
    if rows == MR {
        let n_main = s.n - s.n % NR;
        for j in (0..n_main).step_by(NR) {
            micro_kernel::<TRANS_A>(a, b, c, i0, j, ks.clone(), accumulate, s);
        }
        j0 = n_main;
    }
    // Ragged edge: leftover columns, or a final group of fewer than MR rows.
    if j0 < s.n {
        for r in 0..rows {
            let c_row = &mut c[r * s.n + j0..(r + 1) * s.n];
            if !accumulate {
                c_row.fill(0.0);
            }
            for p in ks.clone() {
                axpy(a_at::<TRANS_A>(a, i0 + r, p, s), &b[p * s.n + j0..(p + 1) * s.n], c_row);
            }
        }
    }
}

/// The hot loop: an `MR x NR` output tile accumulated entirely in registers.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn micro_kernel<const TRANS_A: bool>(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    i0: usize,
    j: usize,
    ks: std::ops::Range<usize>,
    accumulate: bool,
    s: Shape,
) {
    let n = s.n;
    let mut acc = [[0.0f32; NR]; MR];
    if accumulate {
        for (r, acc_row) in acc.iter_mut().enumerate() {
            acc_row.copy_from_slice(&c[r * n + j..r * n + j + NR]);
        }
    }
    // Row-major A: slice each of the MR rows once so the loop below indexes without
    // re-checking bounds against the whole matrix.
    let a_rows: [&[f32]; MR] = if TRANS_A {
        [&[]; MR]
    } else {
        std::array::from_fn(|r| &a[(i0 + r) * s.k + ks.start..(i0 + r) * s.k + ks.end])
    };
    for (pi, p) in ks.enumerate() {
        let b_tile: &[f32; NR] = b[p * n + j..p * n + j + NR].try_into().unwrap();
        let a_vals: [f32; MR] = if TRANS_A {
            a[p * s.m + i0..p * s.m + i0 + MR].try_into().unwrap()
        } else {
            std::array::from_fn(|r| a_rows[r][pi])
        };
        for r in 0..MR {
            for x in 0..NR {
                acc[r][x] = fmadd(a_vals[r], b_tile[x], acc[r][x]);
            }
        }
    }
    for (r, acc_row) in acc.iter().enumerate() {
        c[r * n + j..r * n + j + NR].copy_from_slice(acc_row);
    }
}

/// `out[n×m] = input[m×n]^T`, done in cache-sized blocks.
pub fn transpose(input: &[f32], out: &mut [f32], m: usize, n: usize) {
    assert_eq!(input.len(), m * n);
    assert_eq!(out.len(), m * n);
    const BLOCK: usize = 32;
    for i0 in (0..m).step_by(BLOCK) {
        for j0 in (0..n).step_by(BLOCK) {
            for i in i0..(i0 + BLOCK).min(m) {
                for j in j0..(j0 + BLOCK).min(n) {
                    out[j * m + i] = input[i * n + j];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_and_axpy() {
        let a: Vec<f32> = (0..19).map(|x| x as f32).collect();
        let b: Vec<f32> = (0..19).map(|x| (x % 3) as f32).collect();
        let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
        assert_eq!(dot(&a, &b), expected);
        let mut y = vec![1.0; 19];
        axpy(2.0, &a, &mut y);
        assert_eq!(y[5], 11.0);
    }

    #[test]
    fn matmul_identity_and_zero_k() {
        let a = [1.0, 2.0, 3.0, 4.0];
        let eye = [1.0, 0.0, 0.0, 1.0];
        let mut c = [0.0; 4];
        matmul(&a, &eye, &mut c, 2, 2, 2);
        assert_eq!(c, a);
        let mut c = [7.0; 4];
        matmul(&[], &[], &mut c, 2, 0, 2);
        assert_eq!(c, [0.0; 4]);
    }
}
