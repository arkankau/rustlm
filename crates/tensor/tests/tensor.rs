use rand::{rngs::StdRng, SeedableRng};
use tensor::Tensor;

fn naive_matmul(a: &Tensor, b: &Tensor) -> Tensor {
    let (m, k) = a.dims2();
    let (_, n) = b.dims2();
    Tensor::from_fn(&[m, n], |idx| {
        let (i, j) = (idx / n, idx % n);
        (0..k).map(|p| a.at(&[i, p]) * b.at(&[p, j])).sum()
    })
}

#[test]
fn test_new_and_index() {
    let t = Tensor::new((0..6).map(|x| x as f32).collect(), &[2, 3]);
    assert_eq!(t.shape(), &[2, 3]);
    assert_eq!(t.at(&[1, 2]), 5.0);
    assert_eq!(t.leading_dims(), 2);
    assert_eq!(t.last_dim(), 3);
    assert_eq!(Tensor::scalar(3.0).item(), 3.0);
}

#[test]
#[should_panic(expected = "needs 6")]
fn test_new_bad_shape() {
    let _ = Tensor::new(vec![1.0; 5], &[2, 3]);
}

#[test]
fn test_transpose() {
    let mut rng = StdRng::seed_from_u64(0);
    let t = Tensor::randn(&[7, 13], 1.0, &mut rng);
    let tt = t.transpose();
    assert_eq!(tt.shape(), &[13, 7]);
    assert_eq!(tt.at(&[4, 2]), t.at(&[2, 4]));
    assert_eq!(tt.transpose(), t);
}

#[test]
fn test_matmul_vs_naive() {
    let mut rng = StdRng::seed_from_u64(1);
    // sizes that don't line up with the 4x16 tiles
    let sizes = [
        (1, 1, 1),
        (3, 5, 7),
        (4, 16, 16),
        (9, 33, 47),
        (64, 128, 96),
        (130, 70, 200),
    ];
    for (m, k, n) in sizes {
        let a = Tensor::randn(&[m, k], 1.0, &mut rng);
        let b = Tensor::randn(&[k, n], 1.0, &mut rng);
        let expected = naive_matmul(&a, &b);
        assert!(
            a.matmul(&b).allclose(&expected, 1e-4, 1e-4),
            "matmul {m}x{k}x{n}"
        );
        assert!(
            a.matmul_nt(&b.transpose()).allclose(&expected, 1e-4, 1e-4),
            "matmul_nt {m}x{k}x{n}"
        );
        assert!(
            a.transpose().matmul_tn(&b).allclose(&expected, 1e-4, 1e-4),
            "matmul_tn {m}x{k}x{n}"
        );
    }
}

#[test]
fn test_matmul_leading_dims() {
    let mut rng = StdRng::seed_from_u64(2);
    let a = Tensor::randn(&[2, 3, 4], 1.0, &mut rng);
    let b = Tensor::randn(&[4, 5], 1.0, &mut rng);
    let out = a.matmul(&b);
    assert_eq!(out.shape(), &[2, 3, 5]);
    let flat = a.clone().reshape(&[6, 4]).matmul(&b);
    assert_eq!(out.data(), flat.data());
}

#[test]
fn test_add_row_and_sum_rows() {
    let x = Tensor::new(vec![1., 2., 3., 4., 5., 6.], &[2, 3]);
    let b = Tensor::new(vec![10., 20., 30.], &[3]);
    assert_eq!(x.add_row(&b).data(), &[11., 22., 33., 14., 25., 36.]);
    assert_eq!(x.sum_rows().data(), &[5., 7., 9.]);
}

#[test]
fn test_randn_moments() {
    let mut rng = StdRng::seed_from_u64(3);
    let t = Tensor::randn(&[100_000], 2.0, &mut rng);
    let mean = t.mean();
    let std = t.map(|x| (x - mean) * (x - mean)).mean().sqrt();
    assert!(mean.abs() < 0.03, "mean {mean}");
    assert!((std - 2.0).abs() < 0.03, "std {std}");
}
