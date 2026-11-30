//! picks the next token from a row of logits

use rand::Rng;
use tensor::nn::softmax_inplace;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampler {
    /// divides the logits; 0 means always take the most likely token
    pub temperature: f32,
    /// only the k most likely tokens can be picked
    pub top_k: Option<usize>,
    /// only the most likely tokens whose probabilities add up to p can be picked
    /// (nucleus sampling)
    pub top_p: Option<f32>,
}

impl Default for Sampler {
    fn default() -> Self {
        Self {
            temperature: 0.8,
            top_k: Some(40),
            top_p: None,
        }
    }
}

impl Sampler {
    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_k: None,
            top_p: None,
        }
    }

    pub fn sample(&self, logits: &[f32], rng: &mut impl Rng) -> usize {
        assert!(!logits.is_empty(), "sample: no logits");
        if self.temperature <= 0.0 {
            return argmax(logits);
        }
        // candidate token ids, most likely first. with top-k only k of them get sorted,
        // which matters with gpt-2's 50257 tokens
        let mut ids: Vec<usize> = (0..logits.len()).collect();
        let by_logit = |a: &usize, b: &usize| logits[*b].total_cmp(&logits[*a]);
        if let Some(k) = self.top_k.filter(|&k| k > 0 && k < ids.len()) {
            ids.select_nth_unstable_by(k - 1, by_logit);
            ids.truncate(k);
        }
        ids.sort_unstable_by(by_logit);

        let mut probs: Vec<f32> = ids.iter().map(|&i| logits[i] / self.temperature).collect();
        softmax_inplace(&mut probs);
        if let Some(p) = self.top_p.filter(|&p| p > 0.0 && p < 1.0) {
            // smallest prefix reaching p; the token that crosses p is kept
            let mut total = 0.0;
            let keep = probs
                .iter()
                .position(|&q| {
                    total += q;
                    total >= p
                })
                .map_or(probs.len(), |i| i + 1);
            probs.truncate(keep);
            let sum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|q| *q /= sum);
        }

        let r: f32 = rng.gen();
        let mut cumulative = 0.0;
        for (&id, &q) in ids.iter().zip(&probs) {
            cumulative += q;
            if r < cumulative {
                return id;
            }
        }
        // float rounding can leave the total just under 1
        ids[probs.len() - 1]
    }
}

/// first index of the largest logit
pub fn argmax(logits: &[f32]) -> usize {
    let mut best = 0;
    for (i, &l) in logits.iter().enumerate() {
        if l > logits[best] {
            best = i;
        }
    }
    best
}
