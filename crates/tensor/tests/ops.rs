use tensor::Tensor;

fn t(v: &[f32]) -> Tensor {
    Tensor::new(v.to_vec(), &[v.len()])
}

#[test]
fn test_elementwise_ops() {
    let a = t(&[1., 2., 3.]);
    let b = t(&[4., 5., 6.]);
    assert_eq!((&a + &b).data(), &[5., 7., 9.]);
    assert_eq!((&b - &a).data(), &[3., 3., 3.]);
    assert_eq!((&a * &b).data(), &[4., 10., 18.]);
    assert_eq!((&b / &a).data(), &[4., 2.5, 2.]);

    // owned and borrowed mixes
    assert_eq!((a.clone() + b.clone()).data(), &[5., 7., 9.]);
    assert_eq!((a.clone() * &b).data(), &[4., 10., 18.]);
    assert_eq!((&a - b.clone()).data(), &[-3., -3., -3.]);
}

#[test]
fn test_scalar_and_assign_ops() {
    let a = t(&[1., 2., 3.]);
    assert_eq!((&a * 2.0).data(), &[2., 4., 6.]);
    assert_eq!((2.0 * &a).data(), &[2., 4., 6.]);
    assert_eq!((1.0 + a.clone()).data(), &[2., 3., 4.]);
    assert_eq!((-&a).data(), &[-1., -2., -3.]);

    let mut c = a.clone();
    c += &a;
    c *= 3.0;
    c -= 1.0;
    assert_eq!(c.data(), &[5., 11., 17.]);
}

#[test]
#[should_panic(expected = "shape mismatch")]
fn test_shape_mismatch_panics() {
    let _ = &t(&[1., 2.]) + &t(&[1., 2., 3.]);
}
