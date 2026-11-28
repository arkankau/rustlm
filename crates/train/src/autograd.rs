//! Reverse-mode automatic differentiation on top of [`tensor::Tensor`].
//!
//! # Design
//!
//! A [`Var`] is a cheap handle (`Rc<Node>`) to a node in a dynamically built
//! computation graph. Each node owns its value, its (lazily allocated) gradient, the
//! `Var`s it was computed from, and a closure that maps the node's output gradient
//! to gradients for those inputs.
//!
//! * **Shared ownership (`Rc`)**: a value can feed many later ops (e.g. the residual
//!   stream, or a weight used at every position), so several nodes hold the same
//!   input. Cloning a `Var` just bumps a reference count.
//! * **Interior mutability (`RefCell`)**: gradients are accumulated into nodes that are
//!   shared and therefore only reachable through `&`. Parameter values are also
//!   updated in place by the optimizer through `&Var`.
//! * **No reference cycles**: edges only point from an output to its inputs, never
//!   back, so the graph is a DAG of `Rc`s. Dropping the loss frees the whole graph
//!   (except parameters, which the model still owns). A test checks this.
//! * **Threads**: `Rc`/`RefCell` are deliberately single-threaded; the graph is built
//!   and walked on one thread. All the heavy lifting happens inside `tensor` kernels
//!   on plain slices, and those are parallelised with rayon.

use std::cell::{Cell, Ref, RefCell, RefMut};
use std::collections::HashSet;
use std::fmt;
use std::rc::Rc;

use tensor::{nn as F, Tensor};

/// Maps a node's output gradient to one optional gradient per input.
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
pub struct Var(Rc<Node>);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// While alive, new ops do not record a graph (like `torch.no_grad()`). Restores the
/// previous mode when dropped, so guards nest correctly.
#[must_use = "gradient recording is re-enabled as soon as the guard is dropped"]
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
    fn leaf(value: Tensor, requires_grad: bool, op: &'static str) -> Var {
        Var(Rc::new(Node {
            value: RefCell::new(value),
            grad: RefCell::new(None),
            requires_grad,
            parents: Vec::new(),
            backward: None,
            op,
        }))
    }

    /// A trainable leaf: gradients flow into it and accumulate in [`Var::grad`].
    pub fn param(value: Tensor) -> Var {
        Var::leaf(value, true, "param")
    }

    /// A leaf that never receives gradients (inputs, targets, ...).
    pub fn constant(value: Tensor) -> Var {
        Var::leaf(value, false, "const")
    }

    /// Records the result of an op. If gradients are disabled, or no input needs
    /// them, the result is a plain constant and the inputs are not kept alive.
    fn from_op(
        op: &'static str,
        value: Tensor,
        parents: Vec<Var>,
        backward: impl Fn(&Tensor, &[Var]) -> Vec<Option<Tensor>> + 'static,
    ) -> Var {
        if !is_grad_enabled() || !parents.iter().any(Var::requires_grad) {
            return Var::leaf(value, false, op);
        }
        Var(Rc::new(Node {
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

    /// Mutable access to the value, e.g. for optimizer updates. Do not mutate a value
    /// between building a graph and calling `backward` on it.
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

    /// Name of the op that produced this value.
    pub fn op(&self) -> &'static str {
        self.0.op
    }

    /// Number of live handles to this node (used to check the graph is freed).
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

    /// Every node that requires grad and that this one depends on, in topological
    /// order (inputs before outputs). Iterative DFS so deep graphs can't overflow
    /// the stack.
    fn topo_order(&self) -> Vec<Var> {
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

    /// Number of nodes in the graph behind this value.
    pub fn graph_len(&self) -> usize {
        self.topo_order().len()
    }

    /// Backpropagates from this scalar, accumulating `d self / d leaf` into every
    /// leaf's `grad`. Gradients of intermediate nodes are freed as soon as they have
    /// been propagated.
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

/// `Some(f())` if the i-th input wants a gradient, else `None` (skips the work).
fn grad_if(parents: &[Var], i: usize, f: impl FnOnce() -> Tensor) -> Option<Tensor> {
    parents[i].requires_grad().then(f)
}

// ------------------------------------------------------------------- ops

impl Var {
    pub fn add(&self, other: &Var) -> Var {
        let value = &*self.value() + &*other.value();
        Var::from_op("add", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g.clone()), grad_if(p, 1, || g.clone())]
        })
    }

    pub fn sub(&self, other: &Var) -> Var {
        let value = &*self.value() - &*other.value();
        Var::from_op("sub", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g.clone()), grad_if(p, 1, || -g)]
        })
    }

    /// Elementwise product.
    pub fn mul(&self, other: &Var) -> Var {
        let value = &*self.value() * &*other.value();
        Var::from_op("mul", value, vec![self.clone(), other.clone()], |g, p| {
            vec![grad_if(p, 0, || g * &*p[1].value()), grad_if(p, 1, || g * &*p[0].value())]
        })
    }

    pub fn scale(&self, s: f32) -> Var {
        let value = &*self.value() * s;
        Var::from_op("scale", value, vec![self.clone()], move |g, _| vec![Some(g * s)])
    }

    /// Sum of all elements -> scalar.
    pub fn sum(&self) -> Var {
        let value = Tensor::scalar(self.value().sum());
        Var::from_op("sum", value, vec![self.clone()], |g, p| vec![Some(Tensor::full(p[0].value().shape(), g.item()))])
    }

    /// Mean of all elements -> scalar.
    pub fn mean(&self) -> Var {
        let n = self.value().numel() as f32;
        self.sum().scale(1.0 / n)
    }

    pub fn reshape(&self, shape: &[usize]) -> Var {
        let value = self.value().clone().reshape(shape);
        Var::from_op("reshape", value, vec![self.clone()], |g, p| vec![Some(g.clone().reshape(p[0].value().shape()))])
    }

    /// Affine map `self @ weight + bias` with `self: [..., in]`, `weight: [in, out]`,
    /// `bias: [out]`. (GPT-2's `Conv1D` stores weights as `[in, out]`, so we do too.)
    pub fn linear(&self, weight: &Var, bias: Option<&Var>) -> Var {
        let mut value = self.value().matmul(&weight.value());
        let mut parents = vec![self.clone(), weight.clone()];
        if let Some(b) = bias {
            value = value.add_row(&b.value());
            parents.push(b.clone());
        }
        Var::from_op("linear", value, parents, |g, p| {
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

    /// `self @ other^T` with `self: [..., k]`, `other: [n, k]`. Used for the LM head,
    /// whose weight is tied to the `[vocab, C]` token embedding.
    pub fn matmul_nt(&self, other: &Var) -> Var {
        let value = self.value().matmul_nt(&other.value());
        Var::from_op("matmul_nt", value, vec![self.clone(), other.clone()], |g, p| {
            vec![
                grad_if(p, 0, || g.matmul(&p[1].value())),    // dx = g @ W
                grad_if(p, 1, || g.matmul_tn(&p[0].value())), // dW = g^T @ x
            ]
        })
    }

    pub fn layer_norm(&self, weight: &Var, bias: &Var, eps: f32) -> Var {
        let (value, cache) = F::layer_norm(&self.value(), &weight.value(), &bias.value(), eps);
        Var::from_op("layer_norm", value, vec![self.clone(), weight.clone(), bias.clone()], move |g, p| {
            let (dx, dw, db) = F::layer_norm_backward(g, &p[0].value(), &p[1].value(), &cache);
            vec![Some(dx), Some(dw), Some(db)]
        })
    }

    pub fn gelu(&self) -> Var {
        let value = F::gelu(&self.value());
        Var::from_op("gelu", value, vec![self.clone()], |g, p| vec![Some(F::gelu_backward(g, &p[0].value()))])
    }

    /// Causal multi-head self-attention on a fused `[B, T, 3C]` QKV tensor -> `[B, T, C]`.
    pub fn causal_attention(&self, n_head: usize) -> Var {
        let (value, att) = F::causal_attention(&self.value(), n_head);
        Var::from_op("attention", value, vec![self.clone()], move |g, p| {
            vec![Some(F::causal_attention_backward(g, &p[0].value(), &att, n_head))]
        })
    }

    /// Looks up rows of a `[vocab, C]` table; the result is shaped `[shape..., C]`.
    pub fn embedding(table: &Var, ids: &[usize], shape: &[usize]) -> Var {
        assert_eq!(ids.len(), shape.iter().product::<usize>(), "embedding: ids don't match shape {shape:?}");
        let rows = F::embedding(&table.value(), ids);
        let c = rows.last_dim();
        let mut out_shape = shape.to_vec();
        out_shape.push(c);
        let ids = ids.to_vec();
        Var::from_op("embedding", rows.reshape(&out_shape), vec![table.clone()], move |g, p| {
            let vocab = p[0].value().shape()[0];
            vec![Some(F::embedding_backward(g, &ids, vocab))]
        })
    }

    /// Mean cross-entropy of `self` (logits `[..., V]`) against one target per row.
    pub fn cross_entropy(&self, targets: &[usize]) -> Var {
        let (loss, probs) = F::cross_entropy(&self.value(), targets);
        let targets = targets.to_vec();
        Var::from_op("cross_entropy", Tensor::scalar(loss), vec![self.clone()], move |g, _| {
            vec![Some(F::cross_entropy_backward(&probs, &targets, g.item()))]
        })
    }
}

// ------------------------------------------------- operator overloading

/// Generates `a op b` for every owned/borrowed combination of `Var`s, delegating to
/// the named method.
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
    type Output = Var;
    fn mul(self, rhs: f32) -> Var {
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

    /// Finite-difference check of d(loss)/d(param) for every element of every param.
    /// `loss` rebuilds the graph from scratch on each call.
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
        // f(a, b) = sum((a * b) + a)  => df/da = b + 1, df/db = a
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
        // x used three times: f = sum(x*x + x) => df/dx = 2x + 1
        let x = Var::param(Tensor::new(vec![3.0, -1.0], &[2]));
        let f = (&x * &x + &x).sum();
        f.backward();
        assert_eq!(x.grad().as_ref().unwrap().data(), &[7.0, -1.0]);
        // A second backward without zero_grad accumulates, like PyTorch.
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
