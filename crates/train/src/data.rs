//! Character-level tokenizer and the train/val batch sampler.

use std::collections::HashMap;
use std::fmt;

use rand::Rng;
use serde::{Deserialize, Serialize};

/// Maps each distinct character of the training text to an id (sorted by codepoint,
/// so the vocabulary is deterministic).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "TokenizerFile", into = "TokenizerFile")]
pub struct CharTokenizer {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
}

/// On-disk form (`tokenizer.json`): `{"type": "char", "vocab": ["\n", " ", "!", ...]}`.
#[derive(Serialize, Deserialize)]
struct TokenizerFile {
    #[serde(rename = "type")]
    kind: String,
    vocab: Vec<String>,
}

impl From<TokenizerFile> for CharTokenizer {
    fn from(f: TokenizerFile) -> Self {
        CharTokenizer::from_vocab(f.vocab.iter().filter_map(|s| s.chars().next()).collect())
    }
}

impl From<CharTokenizer> for TokenizerFile {
    fn from(t: CharTokenizer) -> Self {
        TokenizerFile { kind: "char".into(), vocab: t.vocab.iter().map(|c| c.to_string()).collect() }
    }
}

/// A prompt contained a character the model has never seen.
#[derive(Debug, Clone, PartialEq)]
pub struct UnknownChar(pub char);

impl fmt::Display for UnknownChar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "character {:?} is not in the vocabulary", self.0)
    }
}

impl std::error::Error for UnknownChar {}

impl CharTokenizer {
    pub fn from_text(text: &str) -> Self {
        let mut vocab: Vec<char> = text.chars().collect();
        vocab.sort_unstable();
        vocab.dedup();
        CharTokenizer::from_vocab(vocab)
    }

    pub fn from_vocab(vocab: Vec<char>) -> Self {
        let index = vocab.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        CharTokenizer { vocab, index }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownChar> {
        text.chars().map(|c| self.index.get(&c).copied().ok_or(UnknownChar(c))).collect()
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.vocab[i]).collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Val,
}

/// A tokenised corpus split into a training prefix and a validation suffix.
pub struct Dataset {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
}

impl Dataset {
    /// The last `val_fraction` of the tokens become the validation set.
    pub fn new(tokens: Vec<usize>, val_fraction: f64) -> Self {
        let n_train = ((1.0 - val_fraction) * tokens.len() as f64) as usize;
        let mut train = tokens;
        let val = train.split_off(n_train);
        Dataset { train, val }
    }

    pub fn split(&self, split: Split) -> &[usize] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
        }
    }

    /// `batch` random windows of `seq + 1` tokens: inputs are the first `seq`, targets
    /// the same window shifted by one. Both are row-major `[batch, seq]`.
    pub fn batch(&self, split: Split, batch: usize, seq: usize, rng: &mut impl Rng) -> (Vec<usize>, Vec<usize>) {
        let data = self.split(split);
        assert!(data.len() > seq + 1, "{split:?} split has {} tokens, need more than {}", data.len(), seq + 1);
        let mut x = Vec::with_capacity(batch * seq);
        let mut y = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            let start = rng.gen_range(0..data.len() - seq);
            x.extend_from_slice(&data[start..start + seq]);
            y.extend_from_slice(&data[start + 1..start + seq + 1]);
        }
        (x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn tokenizer_roundtrip_and_json() {
        let tok = CharTokenizer::from_text("hello world\n");
        assert_eq!(tok.vocab_size(), 9);
        let ids = tok.encode("hold").unwrap();
        assert_eq!(tok.decode(&ids), "hold");
        assert_eq!(tok.encode("hz"), Err(UnknownChar('z')));
        let json = serde_json::to_string(&tok).unwrap();
        assert!(json.contains(r#""type":"char""#));
        let back: CharTokenizer = serde_json::from_str(&json).unwrap();
        assert_eq!(back, tok);
    }

    #[test]
    fn batches_are_shifted_windows() {
        let ds = Dataset::new((0..100).collect(), 0.1);
        assert_eq!(ds.train.len(), 90);
        assert_eq!(ds.val, (90..100).collect::<Vec<_>>());
        let (x, y) = ds.batch(Split::Train, 4, 8, &mut StdRng::seed_from_u64(0));
        assert_eq!(x.len(), 32);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(xi + 1, *yi, "target is the next token");
        }
        assert!(x.iter().all(|&t| t < 90), "train batches never touch validation data");
    }
}
