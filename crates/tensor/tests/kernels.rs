use rand::{rngs::StdRng, SeedableRng};
use tensor::{
    kernels::{axpy, dot, matmul, matmul_nt},
    Tensor,
};

#[test]
fn test_dot_and_axpy() {
    // 19 isn't a multiple of the 8 lanes, so the tail loop runs too
    let a: Vec<f32> = (0..19).map(|x| x as f32).collect();
    let b: Vec<f32> = (0..19).map(|x| (x % 3) as f32).collect();
    let expected: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
    assert_eq!(dot(&a, &b), expected);

    let mut y = vec![1.0; 19];
    axpy(2.0, &a, &mut y);
    assert_eq!(y[5], 11.0);
}

#[test]
fn test_matmul_identity_and_zero_k() {
    let a = [1.0, 2.0, 3.0, 4.0];
    let eye = [1.0, 0.0, 0.0, 1.0];
    let mut c = [0.0; 4];
    matmul(&a, &eye, &mut c, 2, 2, 2);
    assert_eq!(c, a);

    // k = 0 should zero the output
    let mut c = [7.0; 4];
    matmul(&[], &[], &mut c, 2, 0, 2);
    assert_eq!(c, [0.0; 4]);
}

fn naive(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    (0..m * n)
        .map(|idx| {
            (0..k)
                .map(|p| a[idx / n * k + p] * b[p * n + idx % n])
                .sum()
        })
        .collect()
}

// fewer rows than the 4-row tile take the matrix-vector path (decoding one token)
#[test]
fn test_matvec_paths() {
    let mut rng = StdRng::seed_from_u64(0);
    // the big ones go over the parallel threshold, 50 and 300 aren't multiples of 16
    for (k, n) in [(5, 7), (64, 50), (768, 300), (256, 2304)] {
        for m in 1..4 {
            let a = Tensor::randn(&[m, k], 1.0, &mut rng);
            let b = Tensor::randn(&[k, n], 1.0, &mut rng);
            let want = naive(a.data(), b.data(), m, k, n);
            let mut c = vec![f32::NAN; m * n];
            matmul(a.data(), b.data(), &mut c, m, k, n);
            assert_close(&c, &want, &format!("matmul {m}x{k}x{n}"));

            let bt = b.transpose();
            let mut c = vec![f32::NAN; m * n];
            matmul_nt(a.data(), bt.data(), &mut c, m, k, n);
            assert_close(&c, &want, &format!("matmul_nt {m}x{k}x{n}"));
        }
    }
    // k = 0 still zeroes the output on this path
    let mut c = [7.0; 3];
    matmul_nt(&[], &[], &mut c, 1, 0, 3);
    assert_eq!(c, [0.0; 3]);
}

fn assert_close(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1e-3 + 1e-4 * w.abs(),
            "{what} [{i}]: {g} vs {w}"
        );
    }
}
