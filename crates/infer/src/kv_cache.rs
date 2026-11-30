//! keys and values of every position seen so far, so a new token only computes its own

use tensor::Tensor;

use crate::config::Config;

/// one per sequence being generated; the model itself stays immutable and shareable
#[derive(Clone, Debug)]
pub struct KvCache {
    pub(crate) layers: Vec<LayerCache>,
    len: usize,
    capacity: usize,
}

/// rows are positions, laid out [len, C] like the k and v thirds of c_attn's output
#[derive(Clone, Debug)]
pub(crate) struct LayerCache {
    pub(crate) keys: Vec<f32>,
    pub(crate) values: Vec<f32>,
}

impl KvCache {
    /// reserves room for a full context up front, so decoding never reallocates
    pub fn new(config: &Config) -> Self {
        let size = config.n_positions * config.n_embd;
        Self {
            layers: (0..config.n_layer)
                .map(|_| LayerCache {
                    keys: Vec::with_capacity(size),
                    values: Vec::with_capacity(size),
                })
                .collect(),
            len: 0,
            capacity: config.n_positions,
        }
    }

    /// positions cached so far
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// the model's context length
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn remaining(&self) -> usize {
        self.capacity - self.len
    }

    /// forgets everything but keeps the memory
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            layer.keys.clear();
            layer.values.clear();
        }
        self.len = 0;
    }

    /// called by the model once every layer has appended `n` rows
    pub(crate) fn advance(&mut self, n: usize) {
        self.len += n;
        debug_assert!(self.len <= self.capacity);
    }
}

impl LayerCache {
    /// splits c_attn's output [n, 3C] = [q | k | v]: appends the k and v rows to the
    /// cache and returns q [n, C]
    pub(crate) fn push(&mut self, qkv: &Tensor) -> Tensor {
        let c = qkv.last_dim() / 3;
        let n = qkv.leading_dims();
        let mut q = Vec::with_capacity(n * c);
        for row in qkv.data().chunks_exact(3 * c) {
            q.extend_from_slice(&row[..c]);
            self.keys.extend_from_slice(&row[c..2 * c]);
            self.values.extend_from_slice(&row[2 * c..]);
        }
        Tensor::new(q, &[n, c])
    }
}
