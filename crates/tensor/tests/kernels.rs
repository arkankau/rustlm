use tensor::kernels::{axpy, dot, matmul};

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
