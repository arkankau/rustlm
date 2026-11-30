//! how well a model predicts a text. loss per token can't compare a char model with gpt-2
//! (one of its tokens covers ~4 characters), so the headline number is bits per character

use tensor::nn;

use crate::{
    model::{Gpt, Logits},
    tokenizer::{Tokenizer, UnknownChar},
};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Score {
    /// total cross entropy, in nats
    pub nats: f64,
    /// tokens predicted
    pub tokens: usize,
    /// characters those tokens spell
    pub chars: usize,
}

impl Score {
    /// mean loss, comparable with `train`'s validation loss for the same tokenizer
    pub fn nats_per_token(&self) -> f64 {
        self.nats / self.tokens as f64
    }

    pub fn bits_per_char(&self) -> f64 {
        self.nats / std::f64::consts::LN_2 / self.chars as f64
    }
}

/// the part of `text` that `train` holds out for validation: the last `fraction` of its
/// characters (`train::data::Dataset::new` splits the same way for its char tokens)
pub fn validation_split(text: &str, fraction: f64) -> &str {
    let n_chars = text.chars().count();
    let n_train = ((1.0 - fraction) * n_chars as f64) as usize;
    let start = text
        .char_indices()
        .nth(n_train)
        .map_or(text.len(), |(i, _)| i);
    &text[start..]
}

/// scores `text` in back-to-back windows of the full context length; each token is
/// predicted from the tokens before it in its window. `on_window(done, total)` reports
/// progress. stops after `max_windows` if given
pub fn evaluate(
    model: &Gpt,
    tokenizer: &Tokenizer,
    text: &str,
    max_windows: Option<usize>,
    mut on_window: impl FnMut(usize, usize),
) -> Result<Score, UnknownChar> {
    let ids = tokenizer.encode(text)?;
    let window = model.config.n_positions;
    // window i predicts targets ids[start + 1 ..= start + window] from ids[start..]
    let starts: Vec<usize> = (0..ids.len().saturating_sub(1)).step_by(window).collect();
    let total = max_windows.map_or(starts.len(), |m| m.min(starts.len()));
    let mut score = Score::default();
    for (done, &start) in starts.iter().take(total).enumerate() {
        let end = (start + window).min(ids.len() - 1);
        let (inputs, targets) = (&ids[start..end], &ids[start + 1..=end]);
        let mut cache = model.new_cache();
        let logits = model.forward(inputs, &mut cache, Logits::All);
        let (mean, _) = nn::cross_entropy(&logits, targets);
        score.nats += mean as f64 * targets.len() as f64;
        score.tokens += targets.len();
        score.chars += tokenizer.decode(targets).chars().count();
        on_window(done + 1, total);
    }
    Ok(score)
}
