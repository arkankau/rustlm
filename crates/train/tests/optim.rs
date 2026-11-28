use tensor::Tensor;
use train::{
    optim::{clip_grad_norm, cosine_lr, AdamW},
    Var,
};

#[test]
fn test_adamw_quadratic() {
    let w = Var::param(Tensor::new(vec![0.0, 10.0, -4.0], &[3]));
    let target = Var::constant(Tensor::full(&[3], 3.0));
    let mut opt = AdamW::new(vec![w.clone()], 0.0);
    for _ in 0..500 {
        let diff = &w - &target;
        (&diff * &diff).sum().backward();
        opt.step(0.1);
        opt.zero_grad();
    }
    for &x in w.value().data() {
        assert!((x - 3.0).abs() < 1e-2, "{x}");
    }
}

#[test]
fn test_first_adam_step() {
    // with bias correction the first update is lr * sign(g)
    let w = Var::param(Tensor::new(vec![1.0, 1.0], &[2]));
    *w.grad_mut() = Some(Tensor::new(vec![0.5, -20.0], &[2]));
    let mut opt = AdamW::new(vec![w.clone()], 0.0);
    opt.step(0.01);
    let v = w.value();
    assert!((v.data()[0] - 0.99).abs() < 1e-6, "{v:?}");
    assert!((v.data()[1] - 1.01).abs() < 1e-6, "{v:?}");
}

#[test]
fn test_weight_decay_skips_vectors() {
    let matrix = Var::param(Tensor::ones(&[2, 2]));
    let vector = Var::param(Tensor::ones(&[2]));
    *matrix.grad_mut() = Some(Tensor::zeros(&[2, 2]));
    *vector.grad_mut() = Some(Tensor::zeros(&[2]));
    let mut opt = AdamW::new(vec![matrix.clone(), vector.clone()], 0.5);
    opt.step(0.1);
    assert!((matrix.value().data()[0] - 0.95).abs() < 1e-6);
    assert_eq!(vector.value().data()[0], 1.0);
}

#[test]
fn test_clip_grad_norm() {
    let a = Var::param(Tensor::zeros(&[2]));
    *a.grad_mut() = Some(Tensor::new(vec![3.0, 4.0], &[2]));
    assert_eq!(clip_grad_norm(std::slice::from_ref(&a), 1.0), 5.0);
    let g = a.grad().clone().unwrap();
    assert!((g.sum_sq().sqrt() - 1.0).abs() < 1e-5);
}

#[test]
fn test_cosine_lr() {
    assert!((cosine_lr(0, 10, 100, 1.0, 0.1) - 0.1).abs() < 1e-6);
    assert_eq!(cosine_lr(9, 10, 100, 1.0, 0.1), 1.0);
    assert!((cosine_lr(10, 10, 100, 1.0, 0.1) - 1.0).abs() < 1e-6);
    assert!((cosine_lr(55, 10, 100, 1.0, 0.1) - 0.55).abs() < 1e-6);
    assert_eq!(cosine_lr(100, 10, 100, 1.0, 0.1), 0.1);
}
