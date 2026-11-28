//! Layers built from autograd [`Var`]s. Parameter names match GPT-2's checkpoint.

use std::fmt::Debug;

use rand::Rng;
use tensor::Tensor;

use crate::autograd::Var;

/// Maps activations to activations and owns trainable parameters.
pub trait Layer: Debug {
    fn forward(&self, x: &Var) -> Var;

    /// Appends `(prefix.name, param)` for every trainable parameter.
    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>);

    /// Parameters named relative to this layer.
    fn params(&self) -> Vec<(String, Var)> {
        let mut out = Vec::new();
        self.collect_params("", &mut out);
        out
    }
}

pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// `y = x @ weight + bias`.
#[derive(Debug)]
pub struct Linear {
    /// `[in, out]` (GPT-2's `Conv1D` layout).
    pub weight: Var,
    pub bias: Option<Var>,
}

impl Linear {
    pub fn new(n_in: usize, n_out: usize, bias: bool, std: f32, rng: &mut impl Rng) -> Self {
        Self {
            weight: Var::param(Tensor::randn(&[n_in, n_out], std, rng)),
            bias: bias.then(|| Var::param(Tensor::zeros(&[n_out]))),
        }
    }
}

impl Layer for Linear {
    fn forward(&self, x: &Var) -> Var {
        x.linear(&self.weight, self.bias.as_ref())
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        out.push((join(prefix, "weight"), self.weight.clone()));
        if let Some(b) = &self.bias {
            out.push((join(prefix, "bias"), b.clone()));
        }
    }
}

#[derive(Debug)]
pub struct LayerNorm {
    pub weight: Var,
    pub bias: Var,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        Self { weight: Var::param(Tensor::ones(&[dim])), bias: Var::param(Tensor::zeros(&[dim])), eps }
    }
}

impl Layer for LayerNorm {
    fn forward(&self, x: &Var) -> Var {
        x.layer_norm(&self.weight, &self.bias, self.eps)
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        out.push((join(prefix, "weight"), self.weight.clone()));
        out.push((join(prefix, "bias"), self.bias.clone()));
    }
}

/// Embedding table. Not a [`Layer`]: its input is integer ids.
#[derive(Debug)]
pub struct Embedding {
    pub weight: Var,
}

impl Embedding {
    pub fn new(n: usize, dim: usize, std: f32, rng: &mut impl Rng) -> Self {
        Self { weight: Var::param(Tensor::randn(&[n, dim], std, rng)) }
    }

    /// `ids` (row-major `shape`) -> `[shape..., C]`.
    pub fn forward(&self, ids: &[usize], shape: &[usize]) -> Var {
        Var::embedding(&self.weight, ids, shape)
    }
}

#[derive(Debug)]
pub struct CausalSelfAttention {
    /// `C -> 3C`, producing `[q | k | v]`.
    pub c_attn: Linear,
    pub c_proj: Linear,
    pub n_head: usize,
}

impl Layer for CausalSelfAttention {
    fn forward(&self, x: &Var) -> Var {
        let qkv = self.c_attn.forward(x); // [B, T, 3C]
        let y = qkv.causal_attention(self.n_head); // [B, T, C]
        self.c_proj.forward(&y)
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.c_attn.collect_params(&join(prefix, "c_attn"), out);
        self.c_proj.collect_params(&join(prefix, "c_proj"), out);
    }
}

/// `C -> 4C -> GELU -> C`.
#[derive(Debug)]
pub struct Mlp {
    pub c_fc: Linear,
    pub c_proj: Linear,
}

impl Layer for Mlp {
    fn forward(&self, x: &Var) -> Var {
        self.c_proj.forward(&self.c_fc.forward(x).gelu())
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.c_fc.collect_params(&join(prefix, "c_fc"), out);
        self.c_proj.collect_params(&join(prefix, "c_proj"), out);
    }
}

/// Pre-LayerNorm transformer block.
#[derive(Debug)]
pub struct Block {
    pub ln_1: LayerNorm,
    pub attn: CausalSelfAttention,
    pub ln_2: LayerNorm,
    pub mlp: Mlp,
}

impl Block {
    /// GPT-2 init: N(0, 0.02), residual projections scaled by `1/sqrt(2 * n_layer)`.
    pub fn new(n_embd: usize, n_head: usize, n_layer: usize, eps: f32, rng: &mut impl Rng) -> Self {
        let std = 0.02;
        let proj_std = std / (2.0 * n_layer as f32).sqrt();
        Self {
            ln_1: LayerNorm::new(n_embd, eps),
            attn: CausalSelfAttention {
                c_attn: Linear::new(n_embd, 3 * n_embd, true, std, rng),
                c_proj: Linear::new(n_embd, n_embd, true, proj_std, rng),
                n_head,
            },
            ln_2: LayerNorm::new(n_embd, eps),
            mlp: Mlp {
                c_fc: Linear::new(n_embd, 4 * n_embd, true, std, rng),
                c_proj: Linear::new(4 * n_embd, n_embd, true, proj_std, rng),
            },
        }
    }
}

impl Layer for Block {
    fn forward(&self, x: &Var) -> Var {
        let x = x + self.attn.forward(&self.ln_1.forward(x));
        &x + self.mlp.forward(&self.ln_2.forward(&x))
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        self.ln_1.collect_params(&join(prefix, "ln_1"), out);
        self.attn.collect_params(&join(prefix, "attn"), out);
        self.ln_2.collect_params(&join(prefix, "ln_2"), out);
        self.mlp.collect_params(&join(prefix, "mlp"), out);
    }
}

/// Named layers applied in order, like PyTorch's `nn.Sequential`. Holds `Box<dyn Layer>`
/// so it accepts any `Layer`, including types defined outside this crate.
#[derive(Debug, Default)]
pub struct Sequential {
    layers: Vec<(String, Box<dyn Layer>)>,
}

impl Sequential {
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends `layer`, saving its parameters under `name`.
    pub fn push(&mut self, name: impl Into<String>, layer: impl Layer + 'static) {
        self.layers.push((name.into(), Box::new(layer)));
    }

    pub fn len(&self) -> usize {
        self.layers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &dyn Layer)> {
        self.layers.iter().map(|(name, layer)| (name.as_str(), layer.as_ref()))
    }
}

impl Layer for Sequential {
    fn forward(&self, x: &Var) -> Var {
        self.layers.iter().fold(x.clone(), |x, (_, layer)| layer.forward(&x))
    }

    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>) {
        for (name, layer) in &self.layers {
            layer.collect_params(&join(prefix, name), out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn default_params_method_names_relative_to_the_layer() {
        let block = Block::new(8, 2, 1, 1e-5, &mut StdRng::seed_from_u64(0));
        let names: Vec<String> = block.params().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 12);
        assert_eq!(names[0], "ln_1.weight");
        assert!(names.contains(&"attn.c_attn.bias".to_string()));
        assert!(names.contains(&"mlp.c_proj.weight".to_string()));
        assert!(format!("{block:?}").starts_with("Block { ln_1: LayerNorm {"));
    }

    /// A layer type defined outside the library.
    #[derive(Debug)]
    struct Scale(f32);

    impl Layer for Scale {
        fn forward(&self, x: &Var) -> Var {
            x * self.0
        }

        fn collect_params(&self, _prefix: &str, _out: &mut Vec<(String, Var)>) {}
    }

    #[test]
    fn sequential_holds_any_layer() {
        let mut rng = StdRng::seed_from_u64(1);
        let linear = Linear::new(3, 2, true, 0.5, &mut rng);
        let x = Var::constant(Tensor::randn(&[4, 3], 1.0, &mut rng));
        let expected = linear.forward(&x).value().clone() * 2.0;

        let mut stack = Sequential::new();
        stack.push("proj", linear);
        stack.push("double", Scale(2.0));
        assert_eq!(stack.len(), 2);
        assert_eq!(stack.forward(&x).value().data(), expected.data());

        let names: Vec<String> = stack.params().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["proj.weight", "proj.bias"], "names come from the stack");
        let layer_names: Vec<&str> = stack.iter().map(|(n, _)| n).collect();
        assert_eq!(layer_names, ["proj", "double"]);
    }
}
