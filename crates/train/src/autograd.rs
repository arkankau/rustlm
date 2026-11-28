//! Reverse-mode autodiff. A [`Var`] is an `Rc` handle to a graph node; edges point only
//! from outputs to inputs, so there are no reference cycles.

use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use tensor::{nn as F, Tensor};

type BackwardFn = Box<dyn Fn(&Tensor, &[Var]) -> Vec<Option<Tensor>>>;

struct Node {
    value: RefCell<Tensor>,
    grad: RefCell<Option<Tensor>>,
    requires_grad: bool,
    parents: Vec<Var>,
    backward: Option<BackwardFn>,
    op: &'static str,
}

/// A tensor that remembers how it was computed.
#[derive(Clone)]
#[must_use = "ops on a Var return a new Var rather than modifying their inputs"]
pub struct Var(Rc<Node>);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// Disables graph recording until dropped (like `torch.no_grad()`).
#[must_use = "gradient recording is re-enabled as soon as the guard is dropped"]
#[derive(Debug)]
pub struct NoGradGuard {
    prev: bool,
}

pub fn no_grad() -> NoGradGuard {
    NoGradGuard { prev: GRAD_ENABLED.with(|g| g.replace(false)) }
}

impl Drop for NoGradGuard {
    fn drop(&mut self) {
        GRAD_ENABLED.with(|g| g.set(self.prev));
    }
}

pub fn is_grad_enabled() -> bool {
    GRAD_ENABLED.with(|g| g.get())
}

impl Var {
    fn leaf(value: Tensor, requires_grad: bool, op: &'static str) -> Self {
        Self(Rc::new(Node {
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad,
            parents: Vec::new(),
            backward: None,
            op,
        }))
    }

    /// A trainable leaf.
    pub fn param(value: Tensor) -> Self {
        Self::leaf(value, true, "param")
    }

    pub fn constant(value: Tensor) -> Self {
        Self::leaf(value, false, "const")
    }

    /// Records an op's result; it's a plain constant if no input needs gradients.
    fn from_op(
        op: &'static str,
        value: Tensor,
        parents: Vec<Self>,
        backward: impl Fn(&Tensor, &[Self]) -> Vec<Option<Tensor>> + 'static,
    ) -> Self {
        if !is_grad_enabled() || !parents.iter().any(Self::requires_grad) {
            return Self::leaf(value, false, op);
        }
        Self(Rc::new(Node {
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad: true,
            parents,
            backward: Some(Box::new(backward)),
            op,
        }))
    }

    pub fn value(&self) -> Ref<'_, Tensor> {
        self.0.value.borrow()
    }

    /// For optimizer updates. Don't mutate between building a graph and `backward`.
    pub fn value_mut(&self) -> RefMut<'_, Tensor> {
        self.0.value.borrow_mut()
    }

    pub fn grad(&self) -> Ref<'_, Option<Tensor>> {
        self.0.grad.borrow()
    }

    pub fn grad_mut(&self) -> RefMut<'_, Option<Tensor>> {
        self.0.grad.borrow_mut()
    }

    pub fn zero_grad(&self) {
        *self.0.grad.borrow_mut() = None;
    }

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad
    }

    pub fn shape(&self) -> Vec<usize> {
        self.value().shape().to_vec()
    }

    pub fn item(&self) -> f32 {
        self.value().item()
    }

    pub fn op(&self) -> &'static str {
        self.0.op
    }

    pub fn strong_count(&self) -> usize {
        Rc::strong_count(&self.0)
    }

    fn id(&self) -> *const Node {
        Rc::as_ptr(&self.0)
    }

    fn accumulate_grad(&self, g: Tensor) {
        let mut slot = self.0.grad.borrow_mut();
        match slot.as_mut() {
            Some(existing) => *existing += &g,
            None => *slot = Some(g),
        }
    }

    /// Nodes requiring grad, inputs before outputs (iterative DFS).
    fn topo_order(&self) -> Vec<Self> {
        let mut order = Vec::new();
        let mut visited = HashSet::new();
        let mut stack = vec![(self.clone(), false)];
        while let Some((var, children_done)) = stack.pop() {
            if children_done {
                order.push(var);
                continue;
            }
            if !visited.insert(var.id()) {
                continue;
            }
            stack.push((var.clone(), true));
            for p in &var.0.parents {
                if p.requires_grad() && !visited.contains(&p.id()) {
                    stack.push((p.clone(), false));
                }
            }
        }
        order
    }

    pub fn graph_len(&self) -> usize {
        self.topo_order().len()
    }

    /// Accumulates `d self / d leaf` into every leaf's `grad`. `self` must be a scalar.
    pub fn backward(&self) {
        assert_eq!(self.value().numel(), 1, "backward() needs a scalar, got shape {:?}", self.shape());
        assert!(self.requires_grad(), "backward() on a value that does not require grad");
        let order = self.topo_order();
        self.accumulate_grad(Tensor::ones(self.value().shape()));
        for node in order.iter().rev() {
            let Some(backward) = node.0.backward.as_ref() else {
                continue; // leaf: keep its gradient
            };
            let Some(grad) = node.0.grad.borrow_mut().take() else {
                continue; // no gradient reached this node
            };
            let parent_grads = backward(&grad, &node.0.parents);
            debug_assert_eq!(parent_grads.len(), node.0.parents.len(), "op {}", node.op());
            for (parent, g) in node.0.parents.iter().zip(parent_grads) {
                if let Some(g) = g.filter(|_| parent.requires_grad()) {
                    debug_assert_eq!(
                        g.shape(),
                        parent.value().shape(),
                        "op {} produced a gradient of the wrong shape",
                        node.op()
                    );
                    parent.accumulate_grad(g);
                }
            }
        }
    }
}

impl fmt::Debug for Var {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Var(op={}, requires_grad={}, {:?})", self.op(), self.requires_grad(), self.value())
    }
}

fn grad_if(parents: &[Var], i: usize, f: impl FnOnce() -> Tensor) -> Option<Tensor> {
    parents[i].requires_grad().then(f)
}

impl Var {
    pub fn add(&self, other: &Self) -> Self {
        let value = &*self.value() + &*other.value();
        Self::from_op("add", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g.clone()), grad_if(p, 1, || g.clone())]
        })
    }

    pub fn sub(&self, other: &Self) -> Self {
        let value = &*self.value() - &*other.value();
        Self::from_op("sub", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g.clone()), grad_if(p, 1, || -g)]
        })
    }

    pub fn mul(&self, other: &Self) -> Self {
        let value = &*self.value() * &*other.value();
        Self::from_op("mul", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g * &*p[1].value()), grad_if(p, 1, || g * &*p[0].value())]
        })
    }

    pub fn scale(&self, s: f32) -> Self {
        let value = &*self.value() * s;
        Self::from_op("scale", value, vec![self.clone()], move |g, _| vec![Some(g * s)])
    }

    pub fn sum(&self) -> Self {
        let value = Tensor::scalar(self.value().sum());
        Self::from_op("sum", value, vec![self.clone()], |g, p| vec![Some(Tensor::full(p[0].value().shape(), g.item()))])
    }

    pub fn mean(&self) -> Self {
        let n = self.value().numel() as f32;
        self.sum().scale(1.0 / n)
    }

    pub fn reshape(&self, shape: &[usize]) -> Self {
        let value = self.value().clone().reshape(shape);
        Self::from_op("reshape", value, vec![self.clone()], |g, p| vec![Some(g.clone().reshape(p[0].value().shape()))])
    }

    /// `self [..., in] @ weight [in, out] + bias [out]`.
    pub fn linear(&self, weight: &Self, bias: Option<&Self>) -> Self {
        let mut value = self.value().matmul(&weight.value());
        let mut parents = vec![self.clone(), weight.clone()];
        if let Some(b) = bias {
            value = value.add_row(&b.value());
            parents.push(b.clone());
        }
        Self::from_op("linear", value, parents, |g, p| {
            let mut grads = vec![
                grad_if(p, 0, || g.matmul_nt(&p[1].value())), // dx = g @ W^T
                grad_if(p, 1, || p[0].value().matmul_tn(g)),  // dW = x^T @ g
            ];
            if p.len() == 3 {
                grads.push(grad_if(p, 2, || g.sum_rows())); // db = sum over rows of g
            }
            grads
        })
    }

    /// `self [..., k] @ other [n, k]^T`.
    pub fn matmul_nt(&self, other: &Self) -> Self {
        let value = self.value().matmul_nt(&other.value());
        Self::from_op("matmul_nt", value, vec![self.clone(), other.clone()], |g, p| {
            vec![
                grad_if(p, 0, || g.matmul(&p[1].value())),    // dx = g @ W
                grad_if(p, 1, || g.matmul_tn(&p[0].value())), // dW = g^T @ x
            ]
        })
    }

    pub fn layer_norm(&self, weight: &Self, bias: &Self, eps: f32) -> Self {
        let (value, cache) = F::layer_norm(&self.value(), &weight.value(), &bias.value(), eps);
        Self::from_op("layer_norm", value, vec![self.clone(), weight.clone(), bias.clone()], move |g, p| {
            let (dx, dw, db) = F::layer_norm_backward(g, &p[0].value(), &p[1].value(), &cache);
            vec![Some(dx), Some(dw), Some(db)]
        })
    }

    pub fn gelu(&self) -> Self {
        let value = F::gelu(&self.value());
        Self::from_op("gelu", value, vec![self.clone()], |g, p| vec![Some(F::gelu_backward(g, &p[0].value()))])
    }

    /// `[B, T, 3C]` fused QKV -> `[B, T, C]`.
    pub fn causal_attention(&self, n_head: usize) -> Self {
        let (value, att) = F::causal_attention(&self.value(), n_head);
        Self::from_op("attention", value, vec![self.clone()], move |g, p| {
            vec![Some(F::causal_attention_backward(g, &p[0].value(), &att, n_head))]
        })
    }

    /// Rows of `table [vocab, C]` -> `[shape..., C]`.
    pub fn embedding(table: &Self, ids: &[usize], shape: &[usize]) -> Self {
        assert_eq!(ids.len(), shape.iter().product::<usize>(), "embedding: ids don't match shape {shape:?}");
        let rows = F::embedding(&table.value(), ids);
        let c = rows.last_dim();
        let mut out_shape = shape.to_vec();
        out_shape.push(c);
        let ids = ids.to_vec();
        Self::from_op("embedding", rows.reshape(&out_shape), vec![table.clone()], move |g, p| {
            let vocab = p[0].value().shape()[0];
            vec![Some(F::embedding_backward(g, &ids, vocab))]
        })
    }

    /// Mean cross-entropy of logits `[..., V]`, one target per row.
    pub fn cross_entropy(&self, targets: &[usize]) -> Self {
        let (loss, probs) = F::cross_entropy(&self.value(), targets);
        let targets = targets.to_vec();
        Self::from_op("cross_entropy", Tensor::scalar(loss), vec![self.clone()], move |g, _| {
            vec![Some(F::cross_entropy_backward(&probs, &targets, g.item()))]
        })
    }
}

/// `a op b` for every owned/borrowed combination. Calls are fully qualified because
/// `self.add(..)` would resolve to `Add::add` itself and recurse forever.
macro_rules! impl_var_op {
    ($Op:ident, $op:ident, $method:ident) => {
        impl std::ops::$Op<&Var> for &Var {
            type Output = Var;
            fn $op(self, rhs: &Var) -> Var {
                Var::$method(self, rhs)
            }
        }
        impl std::ops::$Op<Var> for Var {
            type Output = Var;
            fn $op(self, rhs: Var) -> Var {
                Var::$method(&self, &rhs)
            }
        }
        impl std::ops::$Op<&Var> for Var {
            type Output = Var;
            fn $op(self, rhs: &Var) -> Var {
                Var::$method(&self, rhs)
            }
        }
        impl std::ops::$Op<Var> for &Var {
            type Output = Var;
            fn $op(self, rhs: Var) -> Var {
                Var::$method(self, &rhs)
            }
        }
    };
}

impl_var_op!(Add, add, add);
impl_var_op!(Sub, sub, sub);
impl_var_op!(Mul, mul, mul);

impl std::ops::Mul<f32> for &Var {
    type Output = Var;
    fn mul(self, rhs: f32) -> Var {
        Var::scale(self, rhs)
    }
}

impl std::ops::Mul<f32> for Var {
    type Output = Self;
    fn mul(self, rhs: f32) -> Self {
        self.scale(rhs)
    }
}

impl std::ops::Neg for &Var {
    type Output = Var;
    fn neg(self) -> Var {
        self.scale(-1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn randn(shape: &[usize], seed: u64) -> Tensor {
        Tensor::randn(shape, 1.0, &mut StdRng::seed_from_u64(seed))
    }

    /// Finite-difference check of every element of every param.
    fn grad_check(params: &[Var], loss: impl Fn() -> Var) {
        for p in params {
            p.zero_grad();
        }
        loss().backward();
        let eps = 1e-2;
        for (pi, p) in params.iter().enumerate() {
            let analytic = p.grad().clone().expect("param got no gradient");
            for i in 0..analytic.numel() {
                let orig = p.value().data()[i];
                p.value_mut().data_mut()[i] = orig + eps;
                let plus = {
                    let _g = no_grad();
                    loss().item()
                } as f64;
                p.value_mut().data_mut()[i] = orig - eps;
                let minus = {
                    let _g = no_grad();
                    loss().item()
                } as f64;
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
    fn simple_chain_rule() {
        // df/da = b + 1, df/db = a
        let a = Var::param(Tensor::new(vec![1.0, 2.0, 3.0], &[3]));
        let b = Var::param(Tensor::new(vec![4.0, 5.0, 6.0], &[3]));
        let f = (&(&a * &b) + &a).sum();
        assert_eq!(f.item(), 1.0 * 4.0 + 2.0 * 5.0 + 3.0 * 6.0 + 6.0);
        f.backward();
        assert_eq!(a.grad().as_ref().unwrap().data(), &[5.0, 6.0, 7.0]);
        assert_eq!(b.grad().as_ref().unwrap().data(), &[1.0, 2.0, 3.0]);
    }

    #[test]
    fn gradients_accumulate_through_shared_nodes() {
        // df/dx = 2x + 1
        let x = Var::param(Tensor::new(vec![3.0, -1.0], &[2]));
        let f = (&x * &x + &x).sum();
        f.backward();
        assert_eq!(x.grad().as_ref().unwrap().data(), &[7.0, -1.0]);
        (&x * 2.0).sum().backward();
        assert_eq!(x.grad().as_ref().unwrap().data(), &[9.0, 1.0]);
    }

    #[test]
    fn constants_and_no_grad_build_no_graph() {
        let w = Var::param(randn(&[3, 2], 0));
        let x = Var::constant(randn(&[4, 3], 1));
        let y = x.linear(&w, None).sum();
        assert!(y.requires_grad());
        assert_eq!(y.graph_len(), 3, "param -> linear -> sum");

        let c = Var::constant(randn(&[3], 2));
        assert!(!(&c * 2.0).requires_grad());
        {
            let _guard = no_grad();
            let y2 = x.linear(&w, None).sum();
            assert!(!y2.requires_grad());
            assert!(!is_grad_enabled());
        }
        assert!(is_grad_enabled(), "guard restores grad mode");
    }

    #[test]
    fn graph_is_freed_after_loss_is_dropped() {
        let w = Var::param(randn(&[4, 4], 3));
        let b = Var::param(randn(&[4], 4));
        let x = Var::constant(randn(&[2, 4], 5));
        let loss = x.linear(&w, Some(&b)).gelu().linear(&w, Some(&b)).sum();
        assert!(w.strong_count() > 1, "graph holds the weight");
        loss.backward();
        drop(loss);
        assert_eq!(w.strong_count(), 1, "no reference cycles keep the graph alive");
        assert_eq!(b.strong_count(), 1);
        assert!(w.grad().is_some(), "leaf gradients survive");
    }

    #[test]
    fn grad_check_elementwise_ops() {
        let a = Var::param(randn(&[2, 3], 6));
        let b = Var::param(randn(&[2, 3], 7));
        grad_check(&[a.clone(), b.clone()], || ((&a - &b) * &a * 0.5 + &b).gelu().mean());
    }

    #[test]
    fn grad_check_linear_and_matmul_nt() {
        let x = Var::param(randn(&[2, 3, 4], 8));
        let w = Var::param(randn(&[4, 5], 9));
        let b = Var::param(randn(&[5], 10));
        let e = Var::param(randn(&[6, 5], 11));
        let r = Var::constant(randn(&[2, 3, 6], 12));
        grad_check(&[x.clone(), w.clone(), b.clone(), e.clone()], || (x.linear(&w, Some(&b)).matmul_nt(&e) * &r).sum());
    }

    #[test]
    fn grad_check_layer_norm() {
        let x = Var::param(randn(&[3, 6], 13));
        let w = Var::param(randn(&[6], 14));
        let b = Var::param(randn(&[6], 15));
        let r = Var::constant(randn(&[3, 6], 16));
        grad_check(&[x.clone(), w.clone(), b.clone()], || (x.layer_norm(&w, &b, 1e-5) * &r).sum());
    }

    #[test]
    fn grad_check_attention() {
        let qkv = Var::param(randn(&[2, 4, 12], 17));
        let r = Var::constant(randn(&[2, 4, 4], 18));
        grad_check(std::slice::from_ref(&qkv), || (qkv.causal_attention(2) * &r).sum());
    }

    #[test]
    fn grad_check_embedding_and_cross_entropy() {
        let table = Var::param(randn(&[5, 4], 19));
        let w = Var::param(randn(&[4, 5], 20));
        let ids = [1, 3, 3, 0, 4, 1];
        let targets = [2, 2, 0, 4, 1, 3];
        grad_check(&[table.clone(), w.clone()], || {
            Var::embedding(&table, &ids, &[2, 3]).linear(&w, None).cross_entropy(&targets)
        });
    }

    #[test]
    fn reshape_roundtrips_gradient() {
        let x = Var::param(randn(&[2, 6], 21));
        let r = Var::constant(randn(&[3, 4], 22));
        grad_check(std::slice::from_ref(&x), || (x.reshape(&[3, 4]) * &r).sum());
    }
}
