//! reverse-mode autodiff, edges only point from outputs to inputs so there are no rc cycles

use std::{
    cell::{Cell, Ref, RefCell, RefMut},
    collections::HashSet,
    fmt,
    rc::Rc,
};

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

/// rc handle to a graph node, cloning it is cheap
#[derive(Clone)]
#[must_use = "ops on a Var return a new Var"]
pub struct Var(Rc<Node>);

thread_local! {
    static GRAD_ENABLED: Cell<bool> = const { Cell::new(true) };
}

/// turns off graph recording until it's dropped
#[must_use = "grad recording comes back on when the guard is dropped"]
#[derive(Debug)]
pub struct NoGradGuard {
    prev: bool,
}

pub fn no_grad() -> NoGradGuard {
    NoGradGuard {
        prev: GRAD_ENABLED.with(|g| g.replace(false)),
    }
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

    pub fn param(value: Tensor) -> Self {
        Self::leaf(value, true, "param")
    }

    pub fn constant(value: Tensor) -> Self {
        Self::leaf(value, false, "const")
    }

    // result is a plain constant if no input needs a grad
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

    /// for optimizer updates, don't use between building a graph and backward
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

    // nodes that need grads, inputs before outputs, iterative dfs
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

    /// adds d self / d leaf into every leaf's grad, self has to be a scalar
    pub fn backward(&self) {
        assert_eq!(
            self.value().numel(),
            1,
            "backward() needs a scalar, got shape {:?}",
            self.shape()
        );
        assert!(
            self.requires_grad(),
            "backward() on a value that doesn't need grad"
        );
        let order = self.topo_order();
        self.accumulate_grad(Tensor::ones(self.value().shape()));
        for node in order.iter().rev() {
            // leaves keep their grad
            let Some(backward) = node.0.backward.as_ref() else {
                continue;
            };
            // nothing flowed back to this node
            let Some(grad) = node.0.grad.borrow_mut().take() else {
                continue;
            };
            let parent_grads = backward(&grad, &node.0.parents);
            debug_assert_eq!(parent_grads.len(), node.0.parents.len(), "op {}", node.op());
            for (parent, g) in node.0.parents.iter().zip(parent_grads) {
                if let Some(g) = g.filter(|_| parent.requires_grad()) {
                    debug_assert_eq!(
                        g.shape(),
                        parent.value().shape(),
                        "op {} made a grad with the wrong shape",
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
        write!(
            f,
            "Var(op={}, requires_grad={}, {:?})",
            self.op(),
            self.requires_grad(),
            self.value()
        )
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
            vec![
                grad_if(p, 0, || g * &*p[1].value()),
                grad_if(p, 1, || g * &*p[0].value()),
            ]
        })
    }

    pub fn scale(&self, s: f32) -> Self {
        let value = &*self.value() * s;
        Self::from_op("scale", value, vec![self.clone()], move |g, _| {
            vec![Some(g * s)]
        })
    }

    pub fn sum(&self) -> Self {
        let value = Tensor::scalar(self.value().sum());
        Self::from_op("sum", value, vec![self.clone()], |g, p| {
            vec![Some(Tensor::full(p[0].value().shape(), g.item()))]
        })
    }

    pub fn mean(&self) -> Self {
        let n = self.value().numel() as f32;
        self.sum().scale(1.0 / n)
    }

    pub fn reshape(&self, shape: &[usize]) -> Self {
        let value = self.value().clone().reshape(shape);
        Self::from_op("reshape", value, vec![self.clone()], |g, p| {
            vec![Some(g.clone().reshape(p[0].value().shape()))]
        })
    }

    /// self [..., in] @ weight [in, out] + bias [out]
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
                grads.push(grad_if(p, 2, || g.sum_rows())); // db = row sums of g
            }
            grads
        })
    }

    /// self [..., k] @ other [n, k]^T
    pub fn matmul_nt(&self, other: &Self) -> Self {
        let value = self.value().matmul_nt(&other.value());
        Self::from_op(
            "matmul_nt",
            value,
            vec![self.clone(), other.clone()],
            |g, p| {
                vec![
                    grad_if(p, 0, || g.matmul(&p[1].value())),    // dx = g @ W
                    grad_if(p, 1, || g.matmul_tn(&p[0].value())), // dW = g^T @ x
                ]
            },
        )
    }

    pub fn layer_norm(&self, weight: &Self, bias: &Self, eps: f32) -> Self {
        let (value, cache) = F::layer_norm(&self.value(), &weight.value(), &bias.value(), eps);
        Self::from_op(
            "layer_norm",
            value,
            vec![self.clone(), weight.clone(), bias.clone()],
            move |g, p| {
                let (dx, dw, db) = F::layer_norm_backward(g, &p[0].value(), &p[1].value(), &cache);
                vec![Some(dx), Some(dw), Some(db)]
            },
        )
    }

    pub fn gelu(&self) -> Self {
        let value = F::gelu(&self.value());
        Self::from_op("gelu", value, vec![self.clone()], |g, p| {
            vec![Some(F::gelu_backward(g, &p[0].value()))]
        })
    }

    /// fused qkv [B, T, 3C] -> [B, T, C]
    pub fn causal_attention(&self, n_head: usize) -> Self {
        let (value, att) = F::causal_attention(&self.value(), n_head);
        Self::from_op("attention", value, vec![self.clone()], move |g, p| {
            vec![Some(F::causal_attention_backward(
                g,
                &p[0].value(),
                &att,
                n_head,
            ))]
        })
    }

    /// rows of table [vocab, C] -> [shape..., C]
    pub fn embedding(table: &Self, ids: &[usize], shape: &[usize]) -> Self {
        assert_eq!(
            ids.len(),
            shape.iter().product::<usize>(),
            "embedding: ids don't match shape {shape:?}"
        );
        let rows = F::embedding(&table.value(), ids);
        let c = rows.last_dim();
        let mut out_shape = shape.to_vec();
        out_shape.push(c);
        let ids = ids.to_vec();
        Self::from_op(
            "embedding",
            rows.reshape(&out_shape),
            vec![table.clone()],
            move |g, p| {
                let vocab = p[0].value().shape()[0];
                vec![Some(F::embedding_backward(g, &ids, vocab))]
            },
        )
    }

    /// mean cross entropy of logits [..., V], one target per row
    pub fn cross_entropy(&self, targets: &[usize]) -> Self {
        let (loss, probs) = F::cross_entropy(&self.value(), targets);
        let targets = targets.to_vec();
        Self::from_op(
            "cross_entropy",
            Tensor::scalar(loss),
            vec![self.clone()],
            move |g, _| vec![Some(F::cross_entropy_backward(&probs, &targets, g.item()))],
        )
    }
}

// every owned/borrowed combo of var op var. calls are fully qualified since
// self.add(..) here would resolve to Add::add and recurse forever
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
