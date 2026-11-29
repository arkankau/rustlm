//! row-major matmul kernels, MR x NR tiles kept in registers, rows split over rayon threads

use rayon::prelude::*;

const MR: usize = 4;
const NR: usize = 16;
// k block size so a KC x n panel of b stays in cache
const KC: usize = 256;
const PAR_THRESHOLD: usize = 1 << 15;
// matmul_nt with at most this many rows in a skips the transpose
const NT_DOT_ROWS: usize = 16;
const DOTS_PER_TASK: usize = 256;

/// a * b + c, fused only if the cpu has fma (otherwise mul_add is a slow libm call)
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

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    const LANES: usize = 8;
    let mut acc = [0.0f32; LANES];
    let chunks = a.len() / LANES * LANES;
    for (ca, cb) in a[..chunks]
        .chunks_exact(LANES)
        .zip(b[..chunks].chunks_exact(LANES))
    {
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

/// y += alpha * x
#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    debug_assert_eq!(x.len(), y.len());
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi = fmadd(alpha, xi, *yi);
    }
}

/// c[m, n] = a[m, k] @ b[k, n]
pub fn matmul(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "matmul: a has wrong length");
    gemm::<false>(a, b, c, m, k, n);
}

/// c[m, n] = a[m, k] @ b[n, k]^T
pub fn matmul_nt(a: &[f32], b: &[f32], c: &mut [f32], m: usize, k: usize, n: usize) {
    assert_eq!(a.len(), m * k, "matmul_nt: a has wrong length");
    assert_eq!(b.len(), n * k, "matmul_nt: b has wrong length");
    assert_eq!(c.len(), m * n, "matmul_nt: c has wrong length");
    // with few rows (like one token at a time) a dot with each row of b is cheaper
    // than transposing all of b
    if m <= NT_DOT_ROWS {
        c.par_chunks_mut(DOTS_PER_TASK)
            .enumerate()
            .for_each(|(task, out)| {
                for (x, o) in out.iter_mut().enumerate() {
                    let idx = task * DOTS_PER_TASK + x;
                    let (i, j) = (idx / n, idx % n);
                    *o = dot(&a[i * k..(i + 1) * k], &b[j * k..(j + 1) * k]);
                }
            });
        return;
    }
    let mut bt = vec![0.0; k * n];
    transpose(b, &mut bt, n, k);
    matmul(a, &bt, c, m, k, n);
}

/// c[m, n] = a[k, m]^T @ b[k, n], reads a in place without transposing
pub fn matmul_tn(a: &[f32], b: &[f32], c: &mut [f32], k: usize, m: usize, n: usize) {
    assert_eq!(a.len(), k * m, "matmul_tn: a has wrong length");
    gemm::<true>(a, b, c, m, k, n);
}

// with TRANS_A, a(i, p) is at a[p * m + i] instead of a[i * k + p]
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

#[inline(always)]
fn a_at<const TRANS_A: bool>(a: &[f32], i: usize, p: usize, s: Shape) -> f32 {
    if TRANS_A {
        a[p * s.m + i]
    } else {
        a[i * s.k + p]
    }
}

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
    // leftover columns, or a last group with fewer than MR rows
    if j0 < s.n {
        for r in 0..rows {
            let c_row = &mut c[r * s.n + j0..(r + 1) * s.n];
            if !accumulate {
                c_row.fill(0.0);
            }
            for p in ks.clone() {
                axpy(
                    a_at::<TRANS_A>(a, i0 + r, p, s),
                    &b[p * s.n + j0..(p + 1) * s.n],
                    c_row,
                );
            }
        }
    }
}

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

/// out[n, m] = input[m, n]^T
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
