//! text generation as an iterator: each `next()` runs the model once and yields a token

use rand::Rng;

use crate::{
    kv_cache::KvCache,
    model::{Gpt, Logits},
    sampling::Sampler,
};

/// endless stream of new tokens continuing a prompt. use `.take(n)` to bound it; it borrows
/// the model, so many generators (one per thread, say) can share one `Gpt`
///
/// ```ignore
/// let text: Vec<usize> = Generator::new(&model, &prompt, Sampler::default(), rng)
///     .take(100)
///     .take_while(|&t| Some(t) != eos)
///     .collect();
/// ```
#[derive(Debug)]
pub struct Generator<'a, R> {
    model: &'a Gpt,
    cache: KvCache,
    /// prompt plus everything generated so far
    tokens: Vec<usize>,
    /// tokens[..fed] have been run through the model (their keys/values may or may not
    /// still be cached, see `next`)
    fed: usize,
    sampler: Sampler,
    rng: R,
    use_cache: bool,
}

impl<'a, R: Rng> Generator<'a, R> {
    pub fn new(model: &'a Gpt, prompt: &[usize], sampler: Sampler, rng: R) -> Self {
        assert!(
            !prompt.is_empty(),
            "Generator: the prompt must have at least one token"
        );
        Self {
            model,
            cache: model.new_cache(),
            tokens: prompt.to_vec(),
            fed: 0,
            sampler,
            rng,
            use_cache: true,
        }
    }

    /// reruns the whole context for every token, like the training crate's `generate`.
    /// same output (within the context length), only for measuring what the cache saves
    pub fn without_cache(mut self) -> Self {
        self.use_cache = false;
        self
    }

    /// prompt plus generated tokens
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// adds tokens the model didn't pick (the user's turn in a chat, say). the next
    /// `next()` runs them through the model before sampling
    pub fn push(&mut self, tokens: &[usize]) {
        self.tokens.extend_from_slice(tokens);
    }

    /// positions currently in the kv cache
    pub fn context_len(&self) -> usize {
        self.cache.len()
    }

    fn next_logits(&mut self) -> Vec<f32> {
        let n_positions = self.model.config.n_positions;
        if !self.use_cache {
            self.cache.clear();
            let start = self.tokens.len().saturating_sub(n_positions);
            self.fed = self.tokens.len();
            return self
                .model
                .forward(&self.tokens[start..], &mut self.cache, Logits::Last)
                .into_data();
        }
        let new = self.tokens.len() - self.fed;
        if new > self.cache.remaining() {
            // the context is full. positions are baked into the cached keys, so they can't
            // just slide: start over from the most recent half of the window. rerunning
            // half a window every half window keeps the average cost per token low
            self.cache.clear();
            self.fed = self
                .tokens
                .len()
                .saturating_sub(n_positions / 2)
                .min(self.tokens.len() - 1);
        }
        let logits = self
            .model
            .forward(&self.tokens[self.fed..], &mut self.cache, Logits::Last);
        self.fed = self.tokens.len();
        logits.into_data()
    }
}

impl<R: Rng> Iterator for Generator<'_, R> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        let logits = self.next_logits();
        let token = self.sampler.sample(&logits, &mut self.rng);
        self.tokens.push(token);
        Some(token)
    }
}
