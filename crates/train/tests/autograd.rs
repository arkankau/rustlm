use rand::{rngs::StdRng, SeedableRng};
use tensor::Tensor;
use train::{autograd::is_grad_enabled, no_grad, Var};

fn randn(shape: &[usize], seed: u64) -> Tensor {
    Tensor::randn(shape, 1.0, &mut StdRng::seed_from_u64(seed))
}

// finite difference check on every element of every param
fn grad_check(params: &[Var], loss: impl Fn() -> Var) {
    for p in params {
        p.zero_grad();
    }
    loss().backward();
    let eps = 1e-2;
    let loss_no_grad = || {
        let _g = no_grad();
        loss().item() as f64
    };
    for (pi, p) in params.iter().enumerate() {
        let analytic = p.grad().clone().expect("param got no gradient");
        for i in 0..analytic.numel() {
            let orig = p.value().data()[i];
            p.value_mut().data_mut()[i] = orig + eps;
            let plus = loss_no_grad();
            p.value_mut().data_mut()[i] = orig - eps;
            let minus = loss_no_grad();
            p.value_mut().data_mut()[i] = orig;
            let numeric = ((plus - minus) / (2.0 * eps as f64)) as f32;
            let got = analytic.data()[i];
            assert!(
                (numeric - got).abs() <= 3e-3 + 2e-2 * numeric.abs(),
                "param {pi} elem {i}: analytic {got} vs numeric {numeric}"
            );
        }
    }
}

#[test]
fn test_chain_rule() {
    // f = sum(a * b + a), so df/da = b + 1 and df/db = a
    let a = Var::param(Tensor::new(vec![1.0, 2.0, 3.0], &[3]));
    let b = Var::param(Tensor::new(vec![4.0, 5.0, 6.0], &[3]));
    let f = (&(&a * &b) + &a).sum();
    assert_eq!(f.item(), 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0 + 6.0);
    f.backward();
    assert_eq!(a.grad().as_ref().unwrap().data(), &[5.0, 6.0, 7.0]);
    assert_eq!(b.grad().as_ref().unwrap().data(), &[1.0, 2.0, 3.0]);
}

#[test]
fn test_shared_node_grads() {
    // f = sum(x * x + x), so df/dx = 2x + 1
    let x = Var::param(Tensor::new(vec![3.0, -1.0], &[2]));
    let f = (&x * &x + &x).sum();
    f.backward();
    assert_eq!(x.grad().as_ref().unwrap().data(), &[7.0, -1.0]);

    // a second backward adds onto the old grad
    (&x * 2.0).sum().backward();
    assert_eq!(x.grad().as_ref().unwrap().data(), &[9.0, 1.0]);
}

#[test]
fn test_no_grad() {
    let w = Var::param(randn(&[3, 2], 0));
    let x = Var::constant(randn(&[4, 3], 1));
    let y = x.linear(&w, None).sum();
    assert!(y.requires_grad());
    // param -> linear -> sum
    assert_eq!(y.graph_len(), 3);

    let c = Var::constant(randn(&[3], 2));
    assert!(!(&c * 2.0).requires_grad());
    {
        let _guard = no_grad();
        let y2 = x.linear(&w, None).sum();
        assert!(!y2.requires_grad());
        assert!(!is_grad_enabled());
    }
    assert!(is_grad_enabled());
}

#[test]
fn test_graph_freed() {
    let w = Var::param(randn(&[4, 4], 3));
    let b = Var::param(randn(&[4], 4));
    let x = Var::constant(randn(&[2, 4], 5));
    let loss = x.linear(&w, Some(&b)).gelu().linear(&w, Some(&b)).sum();
    assert!(w.strong_count() > 1);
    loss.backward();
    drop(loss);

    // no cycles, so dropping the loss frees the whole graph
    assert_eq!(w.strong_count(), 1);
    assert_eq!(b.strong_count(), 1);
    assert!(w.grad().is_some());
}

#[test]
fn test_grad_elementwise() {
    let a = Var::param(randn(&[2, 3], 6));
    let b = Var::param(randn(&[2, 3], 7));
    grad_check(&[a.clone(), b.clone()], || {
        ((&a - &b) * &a * 0.5 + &b).gelu().mean()
    });
}

#[test]
fn test_grad_linear_matmul_nt() {
    let x = Var::param(randn(&[2, 3, 4], 8));
    let w = Var::param(randn(&[4, 5], 9));
    let b = Var::param(randn(&[5], 10));
    let e = Var::param(randn(&[6, 5], 11));
    let r = Var::constant(randn(&[2, 3, 6], 12));
    grad_check(&[x.clone(), w.clone(), b.clone(), e.clone()], || {
        (x.linear(&w, Some(&b)).matmul_nt(&e) * &r).sum()
    });
}

#[test]
fn test_grad_layer_norm() {
    let x = Var::param(randn(&[3, 6], 13));
    let w = Var::param(randn(&[6], 14));
    let b = Var::param(randn(&[6], 15));
    let r = Var::constant(randn(&[3, 6], 16));
    grad_check(&[x.clone(), w.clone(), b.clone()], || {
        (x.layer_norm(&w, &b, 1e-5) * &r).sum()
    });
}

#[test]
fn test_grad_attention() {
    let qkv = Var::param(randn(&[2, 4, 12], 17));
    let r = Var::constant(randn(&[2, 4, 4], 18));
    grad_check(std::slice::from_ref(&qkv), || {
        (qkv.causal_attention(2) * &r).sum()
    });
}

#[test]
fn test_grad_embedding_cross_entropy() {
    let table = Var::param(randn(&[5, 4], 19));
    let w = Var::param(randn(&[4, 5], 20));
    let ids = [1, 3, 3, 0, 4, 1];
    let targets = [2, 2, 0, 4, 1, 3];
    grad_check(&[table.clone(), w.clone()], || {
        Var::embedding(&table, &ids, &[2, 3])
            .linear(&w, None)
            .cross_entropy(&targets)
    });
}

#[test]
fn test_grad_reshape() {
    let x = Var::param(randn(&[2, 6], 21));
    let r = Var::constant(randn(&[3, 4], 22));
    grad_check(std::slice::from_ref(&x), || (x.reshape(&[3, 4]) * &r).sum());
}
