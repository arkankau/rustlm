//! AdamW, gradient clipping and the learning-rate schedule.

use std::fmt;

use crate::autograd::Var;

/// Matches `torch.optim.AdamW`. Weight decay applies to matrices only, not biases or gains.
pub struct AdamW {
    params: Vec<Var>,
    decay: Vec<bool>,
    m: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    step: u32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
}

impl fmt::Debug for AdamW {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdamW")
            .field("params", &self.params.len())
            .field("step", &self.step)
            .field("beta1", &self.beta1)
            .field("beta2", &self.beta2)
            .field("eps", &self.eps)
            .field("weight_decay", &self.weight_decay)
            .finish()
    }
}

impl AdamW {
    pub fn new(params: Vec<Var>, weight_decay: f32) -> Self {
        let decay = params.iter().map(|p| p.value().ndim() >= 2).collect();
        let zeros = |p: &Var| vec![0.0; p.value().numel()];
        Self {
            m: params.iter().map(zeros).collect(),
            v: params.iter().map(zeros).collect(),
            decay,
            params,
            step: 0,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay,
        }
    }

    pub fn steps_taken(&self) -> u32 {
        self.step
    }

    pub fn step(&mut self, lr: f32) {
        self.step += 1;
        let (b1, b2) = (self.beta1, self.beta2);
        let bias1 = 1.0 - b1.powi(self.step as i32);
        let bias2_sqrt = (1.0 - b2.powi(self.step as i32)).sqrt();
        for (i, p) in self.params.iter().enumerate() {
            let grad = p.grad();
            let Some(g) = grad.as_ref() else { continue };
            let mut value = p.value_mut();
            let decay = if self.decay[i] { 1.0 - lr * self.weight_decay } else { 1.0 };
            let (m, v) = (&mut self.m[i], &mut self.v[i]);
            for (((w, &g), m), v) in value.data_mut().iter_mut().zip(g.data()).zip(m.iter_mut()).zip(v.iter_mut()) {
                *m = b1 * *m + (1.0 - b1) * g;
                *v = b2 * *v + (1.0 - b2) * g * g;
                let denom = v.sqrt() / bias2_sqrt + self.eps;
                *w = *w * decay - lr * (*m / bias1) / denom;
            }
        }
    }

    pub fn zero_grad(&self) {
        self.params.iter().for_each(Var::zero_grad);
    }
}

/// Scales gradients so their global L2 norm is at most `max_norm`; returns the norm before.
pub fn clip_grad_norm(params: &[Var], max_norm: f32) -> f32 {
    let total: f64 = params.iter().filter_map(|p| p.grad().as_ref().map(|g| g.sum_sq())).sum();
    let norm = total.sqrt() as f32;
    if norm > max_norm {
        let scale = max_norm / (norm + 1e-6);
        for p in params {
            if let Some(g) = p.grad_mut().as_mut() {
                *g *= scale;
            }
        }
    }
    norm
}

/// Linear warmup, then cosine decay to `min_lr` at `total_steps`.
pub fn cosine_lr(step: usize, warmup: usize, total_steps: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * (step + 1) as f32 / warmup as f32;
    }
    if step >= total_steps {
        return min_lr;
    }
    let progress = (step - warmup) as f32 / (total_steps - warmup).max(1) as f32;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * progress).cos())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensor::Tensor;

    #[test]
    fn adamw_minimises_a_quadratic() {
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
    fn first_adam_step_has_magnitude_lr() {
        // With bias correction the first update is lr * sign(g).
        let w = Var::param(Tensor::new(vec![1.0, 1.0], &[2]));
        *w.grad_mut() = Some(Tensor::new(vec![0.5, -20.0], &[2]));
        let mut opt = AdamW::new(vec![w.clone()], 0.0);
        opt.step(0.01);
        let v = w.value();
        assert!((v.data()[0] - 0.99).abs() < 1e-6 && (v.data()[1] - 1.01).abs() < 1e-6, "{v:?}");
    }

    #[test]
    fn weight_decay_skips_vectors() {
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
    fn clipping_bounds_the_norm() {
        let a = Var::param(Tensor::zeros(&[2]));
        *a.grad_mut() = Some(Tensor::new(vec![3.0, 4.0], &[2]));
        assert_eq!(clip_grad_norm(std::slice::from_ref(&a), 1.0), 5.0);
        let g = a.grad().clone().unwrap();
        assert!((g.sum_sq().sqrt() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn schedule_shape() {
        assert!((cosine_lr(0, 10, 100, 1.0, 0.1) - 0.1).abs() < 1e-6);
        assert_eq!(cosine_lr(9, 10, 100, 1.0, 0.1), 1.0);
        assert!((cosine_lr(10, 10, 100, 1.0, 0.1) - 1.0).abs() < 1e-6);
        assert!((cosine_lr(55, 10, 100, 1.0, 0.1) - 0.55).abs() < 1e-6);
        assert_eq!(cosine_lr(100, 10, 100, 1.0, 0.1), 0.1);
    }
}
