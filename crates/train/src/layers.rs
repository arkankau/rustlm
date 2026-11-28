//! Neural-network layers built from autograd [`Var`]s.
//!
//! Parameter names follow Hugging Face's GPT-2 checkpoint exactly (`h.0.attn.c_attn.weight`,
//! `ln_f.bias`, ...), so a trained model saves to a file the GPT-2 loader can read.

use rand::Rng;
use tensor::Tensor;

use crate::autograd::Var;

/// Anything that maps activations to activations and owns trainable parameters.
///
/// Object safe, so a model can hold a heterogeneous `Vec<Box<dyn Layer>>`.
pub trait Layer {
    fn forward(&self, x: &Var) -> Var;

    /// Appends `(name, param)` for every trainable parameter, with names prefixed by
    /// `prefix` (dot-separated, like PyTorch's `state_dict`).
    fn collect_params(&self, prefix: &str, out: &mut Vec<(String, Var)>);
}

/// `"h.0" + "attn"` -> `"h.0.attn"`.
pub fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Fully connected layer. `weight` is `[in, out]` (GPT-2 `Conv1D` layout).
pub struct Linear {
    pub weight: Var,
    pub bias: Option<Var>,
}

impl Linear {
    pub fn new(n_in: usize, n_out: usize, bias: bool, std: f32, rng: &mut impl Rng) -> Self {
        Linear {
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

pub struct LayerNorm {
    pub weight: Var,
    pub bias: Var,
    pub eps: f32,
}

impl LayerNorm {
    pub fn new(dim: usize, eps: f32) -> Self {
        LayerNorm { weight: Var::param(Tensor::ones(&[dim])), bias: Var::param(Tensor::zeros(&[dim])), eps }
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

/// Token or position embedding table `[n, C]`. Not a [`Layer`]: its input is integer ids.
pub struct Embedding {
    pub weight: Var,
}

impl Embedding {
    pub fn new(n: usize, dim: usize, std: f32, rng: &mut impl Rng) -> Self {
        Embedding { weight: Var::param(Tensor::randn(&[n, dim], std, rng)) }
    }

    /// `ids` (row-major `shape`) -> `[shape..., C]`.
    pub fn forward(&self, ids: &[usize], shape: &[usize]) -> Var {
        Var::embedding(&self.weight, ids, shape)
    }
}

/// Multi-head causal self-attention: fused QKV projection, attention, output projection.
pub struct CausalSelfAttention {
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

/// Position-wise feed-forward network: `C -> 4C -> GELU -> C`.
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

/// Pre-LayerNorm transformer block: `x + attn(ln_1(x))`, then `x + mlp(ln_2(x))`.
pub struct Block {
    pub ln_1: LayerNorm,
    pub attn: CausalSelfAttention,
    pub ln_2: LayerNorm,
    pub mlp: Mlp,
}

impl Block {
    /// GPT-2 initialisation: weights ~ N(0, 0.02), with the two residual projections
    /// scaled down by `1/sqrt(2 * n_layer)` so the residual stream doesn't grow with depth.
    pub fn new(n_embd: usize, n_head: usize, n_layer: usize, eps: f32, rng: &mut impl Rng) -> Self {
        let std = 0.02;
        let proj_std = std / (2.0 * n_layer as f32).sqrt();
        Block {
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
