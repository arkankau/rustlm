//! gpt-2's forward pass on plain tensors: no autograd graph to build, and a kv cache so
//! each new token costs one row of work instead of rerunning the whole context

use std::path::Path;

use tensor::{nn, safetensors::SafeTensors, Tensor};

use crate::{
    config::Config,
    error::LoadError,
    kv_cache::{KvCache, LayerCache},
};

/// which positions to compute logits for: generating only needs the last one, which skips
/// most of the lm head (the biggest matmul in gpt-2 small)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    Last,
    All,
}

/// y = x @ W + b with W stored [in, out], gpt-2's Conv1D layout
#[derive(Clone, Debug)]
pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Linear {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        let mut y = x.matmul(&self.weight);
        let n = y.last_dim();
        for row in y.data_mut().chunks_exact_mut(n) {
            row.iter_mut()
                .zip(self.bias.data())
                .for_each(|(a, &b)| *a += b);
        }
        y
    }
}

#[derive(Clone, Debug)]
pub struct LayerNorm {
    pub weight: Tensor,
    pub bias: Tensor,
    pub eps: f32,
}

impl LayerNorm {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        // the per-row stats are only needed for backward
        nn::layer_norm(x, &self.weight, &self.bias, self.eps).0
    }
}

/// pre-layernorm transformer block
#[derive(Clone, Debug)]
pub struct Block {
    pub ln_1: LayerNorm,
    /// C -> 3C, gives [q | k | v]
    pub c_attn: Linear,
    pub attn_proj: Linear,
    pub ln_2: LayerNorm,
    /// C -> 4C
    pub c_fc: Linear,
    /// 4C -> C
    pub mlp_proj: Linear,
}

#[derive(Clone, Debug)]
pub struct Gpt {
    pub config: Config,
    /// token embedding [V, C], also the lm head (tied weights)
    pub wte: Tensor,
    /// position embedding [n_positions, C]
    pub wpe: Tensor,
    pub blocks: Vec<Block>,
    pub ln_f: LayerNorm,
}

/// pulls named tensors out of a safetensors file, checking each shape
struct Loader<'a> {
    st: &'a mut SafeTensors,
    path: &'a Path,
    c: usize,
    eps: f32,
}

impl Loader<'_> {
    fn tensor(&mut self, name: &str, shape: &[usize]) -> Result<Tensor, LoadError> {
        let t = self
            .st
            .take(name)
            .map_err(|e| LoadError::invalid(self.path, e.to_string()))?;
        if t.shape() != shape {
            return Err(LoadError::invalid(
                self.path,
                format!(
                    "{name} has shape {:?} but the config wants {shape:?}",
                    t.shape()
                ),
            ));
        }
        Ok(t)
    }

    fn linear(&mut self, prefix: &str, n_in: usize, n_out: usize) -> Result<Linear, LoadError> {
        Ok(Linear {
            weight: self.tensor(&format!("{prefix}.weight"), &[n_in, n_out])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[n_out])?,
        })
    }

    fn layer_norm(&mut self, prefix: &str) -> Result<LayerNorm, LoadError> {
        Ok(LayerNorm {
            weight: self.tensor(&format!("{prefix}.weight"), &[self.c])?,
            bias: self.tensor(&format!("{prefix}.bias"), &[self.c])?,
            eps: self.eps,
        })
    }
}

impl Block {
    /// x [n, C] holds the n newest positions, the first of which is at `offset`
    fn forward(&self, x: Tensor, cache: &mut LayerCache, n_head: usize, offset: usize) -> Tensor {
        let qkv = self.c_attn.forward(&self.ln_1.forward(&x));
        let q = cache.push(&qkv);
        let attn = nn::attention_cached(&q, &cache.keys, &cache.values, n_head, offset);
        let x = x + self.attn_proj.forward(&attn);
        let h = nn::gelu(&self.c_fc.forward(&self.ln_2.forward(&x)));
        x + self.mlp_proj.forward(&h)
    }
}

impl Gpt {
    /// takes every tensor by its gpt-2 name; extra tensors in the file (gpt-2 also stores
    /// its attention masks as `h.{i}.attn.bias`) are ignored. `path` is only for messages
    pub fn from_safetensors(
        config: Config,
        st: &mut SafeTensors,
        path: &Path,
    ) -> Result<Self, LoadError> {
        config.validate().map_err(|e| LoadError::invalid(path, e))?;
        let c = config.n_embd;
        let mut load = Loader {
            st,
            path,
            c,
            eps: config.layer_norm_epsilon,
        };
        let wte = load.tensor("wte.weight", &[config.vocab_size, c])?;
        let wpe = load.tensor("wpe.weight", &[config.n_positions, c])?;
        let blocks = (0..config.n_layer)
            .map(|i| {
                let p = format!("h.{i}");
                Ok(Block {
                    ln_1: load.layer_norm(&format!("{p}.ln_1"))?,
                    c_attn: load.linear(&format!("{p}.attn.c_attn"), c, 3 * c)?,
                    attn_proj: load.linear(&format!("{p}.attn.c_proj"), c, c)?,
                    ln_2: load.layer_norm(&format!("{p}.ln_2"))?,
                    c_fc: load.linear(&format!("{p}.mlp.c_fc"), c, 4 * c)?,
                    mlp_proj: load.linear(&format!("{p}.mlp.c_proj"), 4 * c, c)?,
                })
            })
            .collect::<Result<Vec<_>, LoadError>>()?;
        let ln_f = load.layer_norm("ln_f")?;
        Ok(Self {
            config,
            wte,
            wpe,
            blocks,
            ln_f,
        })
    }

    pub fn new_cache(&self) -> KvCache {
        KvCache::new(&self.config)
    }

    pub fn num_params(&self) -> usize {
        let linear = |l: &Linear| l.weight.numel() + l.bias.numel();
        let ln = |l: &LayerNorm| l.weight.numel() + l.bias.numel();
        let blocks: usize = self
            .blocks
            .iter()
            .map(|b| {
                ln(&b.ln_1)
                    + linear(&b.c_attn)
                    + linear(&b.attn_proj)
                    + ln(&b.ln_2)
                    + linear(&b.c_fc)
                    + linear(&b.mlp_proj)
            })
            .sum();
        self.wte.numel() + self.wpe.numel() + blocks + ln(&self.ln_f)
    }

    /// runs the new tokens `ids` through the model, continuing from what `cache` holds,
    /// and appends their keys/values to it. returns logits [ids.len(), V], or [1, V] for
    /// the last position only
    pub fn forward(&self, ids: &[usize], cache: &mut KvCache, logits: Logits) -> Tensor {
        assert!(!ids.is_empty(), "forward: no tokens");
        assert!(
            ids.len() <= cache.remaining(),
            "forward: {} new tokens don't fit, {} of {} positions are cached",
            ids.len(),
            cache.len(),
            cache.capacity()
        );
        let offset = cache.len();
        let positions: Vec<usize> = (offset..offset + ids.len()).collect();
        let mut x = nn::embedding(&self.wte, ids) + nn::embedding(&self.wpe, &positions);
        for (block, layer_cache) in self.blocks.iter().zip(&mut cache.layers) {
            x = block.forward(x, layer_cache, self.config.n_head, offset);
        }
        cache.advance(ids.len());
        let x = match logits {
            Logits::All => x,
            Logits::Last => {
                let c = self.config.n_embd;
                Tensor::new(x.data()[x.numel() - c..].to_vec(), &[1, c])
            }
        };
        self.ln_f.forward(&x).matmul_nt(&self.wte)
    }
}
