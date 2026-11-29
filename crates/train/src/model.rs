//! gpt-2 architecture at any size

use std::{collections::BTreeMap, io};

use rand::Rng;
use serde::{Deserialize, Serialize};
use tensor::{nn as F, safetensors::SafeTensors, Tensor};

use crate::{
    autograd::{no_grad, Var},
    layers::{Block, Embedding, Layer, LayerNorm, Sequential},
};

/// same field names as hugging face's gpt-2 config.json, so it can read that too
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GptConfig {
    pub vocab_size: usize,
    /// context length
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
            return Err(format!(
                "n_embd ({}) must be divisible by n_head ({})",
                self.n_embd, self.n_head
            ));
        }
        if self.vocab_size == 0 || self.n_positions == 0 || self.n_layer == 0 {
            return Err("vocab_size, n_positions and n_layer must be positive".into());
        }
        Ok(())
    }
}

#[derive(Debug)]
pub struct Gpt {
    pub config: GptConfig,
    /// also used as the lm head (tied weights)
    pub wte: Embedding,
    pub wpe: Embedding,
    /// blocks h.0 to h.{n_layer - 1}, then ln_f
    pub layers: Sequential,
}

impl Gpt {
    pub fn new(config: GptConfig, rng: &mut impl Rng) -> Self {
        config.validate().expect("invalid GptConfig");
        let wte = Embedding::new(config.vocab_size, config.n_embd, 0.02, rng);
        let wpe = Embedding::new(config.n_positions, config.n_embd, 0.02, rng);
        let mut layers = Sequential::new();
        for i in 0..config.n_layer {
            layers.push(
                format!("h.{i}"),
                Block::new(
                    config.n_embd,
                    config.n_head,
                    config.n_layer,
                    config.layer_norm_epsilon,
                    rng,
                ),
            );
        }
        layers.push(
            "ln_f",
            LayerNorm::new(config.n_embd, config.layer_norm_epsilon),
        );
        Self {
            config,
            wte,
            wpe,
            layers,
        }
    }

    /// ids [batch, seq] -> logits [batch, seq, vocab]
    pub fn forward(&self, ids: &[usize], batch: usize, seq: usize) -> Var {
        self.hidden(ids, batch, seq).matmul_nt(&self.wte.weight)
    }

    /// logits [vocab] for the token after `ids`, the lm head only runs on the last position
    pub fn next_logits(&self, ids: &[usize]) -> Tensor {
        assert!(!ids.is_empty(), "next_logits needs at least one token");
        let _guard = no_grad();
        let h = self.hidden(ids, 1, ids.len());
        let c = self.config.n_embd;
        let last = Tensor::new(h.value().data()[(ids.len() - 1) * c..].to_vec(), &[1, c]);
        last.matmul_nt(&self.wte.weight.value())
            .reshape(&[self.config.vocab_size])
    }

    // ids [batch, seq] -> [batch, seq, C] after ln_f
    fn hidden(&self, ids: &[usize], batch: usize, seq: usize) -> Var {
        assert!(
            seq <= self.config.n_positions,
            "sequence length {seq} exceeds context size {}",
            self.config.n_positions
        );
        let positions: Vec<usize> = (0..batch).flat_map(|_| 0..seq).collect();
        let x = self.wte.forward(ids, &[batch, seq]) + self.wpe.forward(&positions, &[batch, seq]);
        self.layers.forward(&x)
    }

    pub fn loss(&self, ids: &[usize], targets: &[usize], batch: usize, seq: usize) -> Var {
        self.forward(ids, batch, seq).cross_entropy(targets)
    }

    pub fn named_params(&self) -> Vec<(String, Var)> {
        let mut out = vec![
            ("wte.weight".to_string(), self.wte.weight.clone()),
            ("wpe.weight".to_string(), self.wpe.weight.clone()),
        ];
        self.layers.collect_params("", &mut out);
        out
    }

    pub fn params(&self) -> Vec<Var> {
        self.named_params().into_iter().map(|(_, p)| p).collect()
    }

    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.value().numel()).sum()
    }

    pub fn state_dict(&self) -> Vec<(String, Tensor)> {
        self.named_params()
            .into_iter()
            .map(|(n, p)| (n, p.value().clone()))
            .collect()
    }

    /// loads each param by name, extra tensors in the file are ignored
    pub fn load_state(&self, st: &mut SafeTensors) -> io::Result<()> {
        for (name, param) in self.named_params() {
            let t = st.take(&name)?;
            if t.shape() != param.value().shape() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "{name}: checkpoint has shape {:?} but the model wants {:?}",
                        t.shape(),
                        param.shape()
                    ),
                ));
            }
            *param.value_mut() = t;
        }
        Ok(())
    }

    /// temperature 0 means greedy
    pub fn generate(
        &self,
        prompt: &[usize],
        max_new: usize,
        temperature: f32,
        top_k: Option<usize>,
        rng: &mut impl Rng,
    ) -> Vec<usize> {
        let mut tokens = prompt.to_vec();
        for _ in 0..max_new {
            let start = tokens.len().saturating_sub(self.config.n_positions);
            let logits = self.next_logits(&tokens[start..]);
            tokens.push(sample_logits(logits.data(), temperature, top_k, rng));
        }
        tokens
    }

    pub fn metadata(&self) -> BTreeMap<String, String> {
        BTreeMap::from([("format".to_string(), "pt".to_string())])
    }
}

pub fn sample_logits(
    logits: &[f32],
    temperature: f32,
    top_k: Option<usize>,
    rng: &mut impl Rng,
) -> usize {
    if temperature <= 0.0 {
        return Tensor::new(logits.to_vec(), &[logits.len()]).argmax();
    }
    let mut scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();
    if let Some(k) = top_k.filter(|&k| k > 0 && k < scaled.len()) {
        let mut sorted = scaled.clone();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let threshold = sorted[k - 1];
        scaled
            .iter_mut()
            .filter(|l| **l < threshold)
            .for_each(|l| *l = f32::NEG_INFINITY);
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
    // float rounding can leave the total just under 1
    scaled.iter().rposition(|&p| p > 0.0).unwrap_or(0)
}
