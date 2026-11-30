//! config.json, from a checkpoint written by `train` or from hugging face's gpt-2 folder

use serde::Deserialize;

/// the keys inference needs; hugging face's other keys (dropout, task params, ...) are ignored
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    /// context length
    pub n_positions: usize,
    pub n_embd: usize,
    pub n_layer: usize,
    pub n_head: usize,
    #[serde(default = "default_eps")]
    pub layer_norm_epsilon: f32,
    /// "char" in checkpoints from `train`, absent in gpt-2's (which means byte-level bpe)
    #[serde(default)]
    pub tokenizer: Option<String>,
    #[serde(default)]
    pub activation_function: Option<String>,
}

fn default_eps() -> f32 {
    1e-5
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 || self.n_positions == 0 || self.n_layer == 0 || self.n_head == 0 {
            return Err("vocab_size, n_positions, n_layer and n_head must be positive".into());
        }
        if !self.n_embd.is_multiple_of(self.n_head) {
            return Err(format!(
                "n_embd ({}) must be divisible by n_head ({})",
                self.n_embd, self.n_head
            ));
        }
        // the forward pass only implements gpt-2's tanh gelu
        match self.activation_function.as_deref() {
            None | Some("gelu_new") => Ok(()),
            Some(other) => Err(format!(
                "activation_function {other:?} is not supported, only \"gelu_new\""
            )),
        }
    }

    pub fn head_size(&self) -> usize {
        self.n_embd / self.n_head
    }
}
