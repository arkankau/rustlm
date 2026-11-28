//! The GPT model: GPT-2's architecture at whatever size the config asks for.

use std::collections::BTreeMap;
use std::io;

use rand::Rng;
use serde::{Deserialize, Serialize};
use tensor::{nn as F, safetensors::SafeTensors, Tensor};

use crate::autograd::{no_grad, Var};
use crate::layers::{Block, Embedding, Layer, LayerNorm};

/// Model hyperparameters. Field names match Hugging Face's GPT-2 `config.json`, so
/// the same struct deserialises both our checkpoints and the real GPT-2 config.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GptConfig {
    pub vocab_size: usize,
    /// Maximum context length (a.k.a. block size).
    pub n_positions: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f32,
}

fn default_eps() -> f32 {
    1e-5
}

impl GptConfig {
    pub fn validate(&self) -> Result<(), String> {
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(format!("n_embd ({}) must be divisible by n_head ({})", self.n_embd, self.n_head));
        }
        if self.vocab_size == 0 || self.n_positions == 0 || self.n_layer == 0 {
            return Err("vocab_size, n_positions and n_layer must be positive".into());
        }
        Ok(())
    }
}

pub struct Gpt {
    pub config: GptConfig,
    pub wte: Embedding,
    pub wpe: Embedding,
    /// The transformer blocks followed by the final layer norm, each with its
    /// checkpoint name (`h.0`, `h.1`, ..., `ln_f`).
    pub layers: Vec<(String, Box<dyn Layer>)>,
}

impl Gpt {
    /// A freshly initialised model.
    pub fn new(config: GptConfig, rng: &mut impl Rng) -> Self {
        config.validate().expect("invalid GptConfig");
        let wte = Embedding::new(config.vocab_size, config.n_embd, 0.02, rng);
        let wpe = Embedding::new(config.n_positions, config.n_embd, 0.02, rng);
        let mut layers: Vec<(String, Box<dyn Layer>)> = Vec::new();
        for i in 0..config.n_layer {
            let block = Block::new(config.n_embd, config.n_head, config.n_layer, config.layer_norm_epsilon, rng);
            layers.push((format!("h.{i}"), Box::new(block)));
        }
        layers.push(("ln_f".into(), Box::new(LayerNorm::new(config.n_embd, config.layer_norm_epsilon))));
        Gpt { config, wte, wpe, layers }
    }

    /// Logits `[batch, seq, vocab]` for row-major token ids `[batch, seq]`.
    pub fn forward(&self, ids: &[usize], batch: usize, seq: usize) -> Var {
        assert!(
            seq <= self.config.n_positions,
            "sequence length {seq} exceeds context size {}",
            self.config.n_positions
        );
        let positions: Vec<usize> = (0..batch).flat_map(|_| 0..seq).collect();
        let mut x = self.wte.forward(ids, &[batch, seq]) + self.wpe.forward(&positions, &[batch, seq]);
        for (_, layer) in &self.layers {
            x = layer.forward(&x);
        }
        // LM head shares its weight with the token embedding (weight tying).
        x.matmul_nt(&self.wte.weight)
    }

    /// Mean next-token cross-entropy.
    pub fn loss(&self, ids: &[usize], targets: &[usize], batch: usize, seq: usize) -> Var {
        self.forward(ids, batch, seq).cross_entropy(targets)
    }

    /// Every trainable parameter with its GPT-2 checkpoint name.
    pub fn named_params(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("wte.weight".to_string(), self.wte.weight.clone()),
            ("wpe.weight".to_string(), self.wpe.weight.clone()),
        ];
        for (name, layer) in &self.layers {
            layer.collect_params(name, &mut out);
        }
        out
    }

    pub fn params(&self) -> Vec<Var> {
        self.named_params().into_iter().map(|(_, p)| p).collect()
    }

    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.value().numel()).sum()
    }

    /// Snapshot of all weights, e.g. for saving.
    pub fn state_dict(&self) -> Vec<(String, Tensor)> {
        self.named_params().into_iter().map(|(n, p)| (n, p.value().clone())).collect()
    }

    /// Overwrites every parameter from a safetensors file with matching names/shapes.
    /// Extra tensors in the file (e.g. GPT-2's `attn.bias` mask buffers) are ignored.
    pub fn load_state(&self, st: &mut SafeTensors) -> io::Result<()> {
        for (name, param) in self.named_params() {
            let t = st.take(&name)?;
            if t.shape() != param.value().shape() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("{name}: checkpoint shape {:?} but model expects {:?}", t.shape(), param.shape()),
                ));
            }
            *param.value_mut() = t;
        }
        Ok(())
    }

    /// Autoregressively samples `max_new` tokens after `prompt`.
    ///
    /// `temperature` < 1 sharpens the distribution; `top_k` restricts sampling to the
    /// k most likely tokens. A temperature of 0 means greedy decoding.
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut impl Rng,
    ) -> Vec<usize> {
        let _guard = no_grad();
        let mut tokens = prompt.to_vec();
        for _ in 0..max_new {
            let start = tokens.len().saturating_sub(self.config.n_positions);
            let context = &tokens[start..];
            let logits = self.forward(context, 1, context.len());
            let logits = logits.value();
            let last = &logits.data()[(context.len() - 1) * self.config.vocab_size..];
            tokens.push(sample_logits(last, temperature, top_k, rng));
        }
        tokens
    }

    /// Metadata stored in the checkpoint header alongside the weights.
    pub fn metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("format".to_string(), "pt".to_string())])
    }
}

/// Picks a token id from one row of logits.
pub fn sample_logits(logits: &[f32], temperature: f32, top_k: Option<usize>, rng: &mut impl Rng) -> usize {
    if temperature <= 0.0 {
        return Tensor::new(logits.to_vec(), &[logits.len()]).argmax();
    }
    let mut scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();
    if let Some(k) = top_k.filter(|&k| k > 0 && k < scaled.len()) {
        let mut sorted = scaled.clone();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let threshold = sorted[k - 1];
        scaled.iter_mut().filter(|l| **l < threshold).for_each(|l| *l = f32::NEG_INFINITY);
    }
    F::softmax_inplace(&mut scaled);
    let r: f32 = rng.gen();
    let mut cumulative = 0.0;
    for (i, &p) in scaled.iter().enumerate() {
        cumulative += p;
        if r < cumulative {
            return i;
        }
    }
    // Rounding can leave the total a hair under 1; fall back to the last valid token.
    scaled.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn tiny_config() -> GptConfig {
        GptConfig { vocab_size: 11, n_positions: 8, n_embd: 16, n_layer: 2, n_head: 4, layer_norm_epsilon: 1e-5 }
    }

    #[test]
    fn param_names_match_gpt2_checkpoint() {
        let model = Gpt::new(tiny_config(), &mut StdRng::seed_from_u64(0));
        let names: Vec<String> = model.named_params().into_iter().map(|(n, _)| n).collect();
        assert_eq!(names.len(), 2 + 2 * 12 + 2);
        for expected in [
            "wte.weight",
            "wpe.weight",
            "h.0.ln_1.weight",
            "h.0.attn.c_attn.weight",
            "h.0.attn.c_attn.bias",
            "h.0.attn.c_proj.weight",
            "h.1.mlp.c_fc.weight",
            "h.1.mlp.c_proj.bias",
            "h.1.ln_2.bias",
            "ln_f.weight",
        ] {
            assert!(names.iter().any(|n| n == expected), "missing {expected}");
        }
        let shapes: BTreeMap<_, _> = model.named_params().into_iter().map(|(n, p)| (n, p.shape())).collect();
        assert_eq!(shapes["h.0.attn.c_attn.weight"], vec![16, 48], "Conv1D layout is [in, out]");
        assert_eq!(shapes["h.0.mlp.c_proj.weight"], vec![64, 16]);
    }

    #[test]
    fn initial_loss_is_near_uniform() {
        let cfg = tiny_config();
        let model = Gpt::new(cfg.clone(), &mut StdRng::seed_from_u64(1));
        let mut rng = StdRng::seed_from_u64(2);
        let ids: Vec<usize> = (0..2 * 8).map(|_| rng.gen_range(0..cfg.vocab_size)).collect();
        let targets: Vec<usize> = (0..2 * 8).map(|_| rng.gen_range(0..cfg.vocab_size)).collect();
        let loss = model.loss(&ids, &targets, 2, 8).item();
        let uniform = (cfg.vocab_size as f32).ln();
        assert!((loss - uniform).abs() < 0.1, "loss {loss} vs ln(V) {uniform}");
    }

    #[test]
    fn model_is_causal() {
        let model = Gpt::new(tiny_config(), &mut StdRng::seed_from_u64(3));
        let a = model.forward(&[1, 2, 3, 4, 5], 1, 5).value().clone();
        let b = model.forward(&[1, 2, 3, 9, 9], 1, 5).value().clone();
        let v = 11;
        assert_eq!(&a.data()[..3 * v], &b.data()[..3 * v], "future tokens must not leak into the past");
        assert_ne!(&a.data()[3 * v..], &b.data()[3 * v..]);
    }

    #[test]
    fn sampling_respects_top_k_and_greedy() {
        let mut rng = StdRng::seed_from_u64(4);
        let logits = [0.0, 5.0, 4.9, -3.0];
        assert_eq!(sample_logits(&logits, 0.0, None, &mut rng), 1);
        for _ in 0..200 {
            let t = sample_logits(&logits, 1.0, Some(2), &mut rng);
            assert!(t == 1 || t == 2);
        }
    }
}
