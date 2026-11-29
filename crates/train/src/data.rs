//! char tokenizer and batch sampling

use std::{collections::HashMap, fmt};

use rand::Rng;
use serde::{Deserialize, Serialize};

/// one id per distinct char, sorted by codepoint
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(from = "TokenizerFile", into = "TokenizerFile")]
pub struct CharTokenizer {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
}

// tokenizer.json is {"type": "char", "vocab": [...]}
#[derive(Serialize, Deserialize)]
struct TokenizerFile {
    #[serde(rename = "type")]
    kind: String,
    vocab: Vec<String>,
}

impl From<TokenizerFile> for CharTokenizer {
    fn from(f: TokenizerFile) -> Self {
        Self::from_vocab(f.vocab.iter().filter_map(|s| s.chars().next()).collect())
    }
}

impl From<CharTokenizer> for TokenizerFile {
    fn from(t: CharTokenizer) -> Self {
        Self {
            kind: "char".into(),
            vocab: t.vocab.iter().map(|c| c.to_string()).collect(),
        }
    }
}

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
        Self::from_vocab(vocab)
    }

    pub fn from_vocab(vocab: Vec<char>) -> Self {
        let index = vocab.iter().enumerate().map(|(i, &c)| (c, i)).collect();
        Self { vocab, index }
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownChar> {
        text.chars()
            .map(|c| self.index.get(&c).copied().ok_or(UnknownChar(c)))
            .collect()
    }

    /// skips chars that aren't in the vocab
    pub fn encode_lossy(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|c| self.index.get(&c).copied())
            .collect()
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

/// first part of the tokens for training, the rest for validation
pub struct Dataset {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
}

impl fmt::Debug for Dataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dataset")
            .field("train_tokens", &self.train.len())
            .field("val_tokens", &self.val.len())
            .finish()
    }
}

impl Dataset {
    pub fn new(tokens: Vec<usize>, val_fraction: f64) -> Self {
        let n_train = ((1.0 - val_fraction) * tokens.len() as f64) as usize;
        let mut train = tokens;
        let val = train.split_off(n_train);
        Self { train, val }
    }

    pub fn split(&self, split: Split) -> &[usize] {
        match split {
            Split::Train => &self.train,
            Split::Val => &self.val,
        }
    }

    /// random [batch, seq] inputs, targets are the inputs shifted by one
    pub fn batch(
        &self,
        split: Split,
        batch: usize,
        seq: usize,
        rng: &mut impl Rng,
    ) -> (Vec<usize>, Vec<usize>) {
        let data = self.split(split);
        assert!(
            data.len() > seq + 1,
            "{split:?} split has {} tokens, need more than {}",
            data.len(),
            seq + 1
        );
        let mut x = Vec::with_capacity(batch * seq);
        let mut y = Vec::with_capacity(batch * seq);
        for _ in 0..batch {
            let start = rng.gen_range(0..data.len() - seq);
            x.extend_from_slice(&data[start..start + seq]);
            y.extend_from_slice(&data[start + 1..start + seq + 1]);
        }
        (x, y)
    }

    /// never ends, each item is one batch() call
    pub fn batches<'a, R: Rng>(
        &'a self,
        split: Split,
        batch: usize,
        seq: usize,
        rng: &'a mut R,
    ) -> Batches<'a, R> {
        Batches {
            data: self,
            split,
            batch,
            seq,
            rng,
        }
    }
}

#[derive(Debug)]
pub struct Batches<'a, R> {
    data: &'a Dataset,
    split: Split,
    batch: usize,
    seq: usize,
    rng: &'a mut R,
}

impl<R: Rng> Iterator for Batches<'_, R> {
    type Item = (Vec<usize>, Vec<usize>);

    fn next(&mut self) -> Option<Self::Item> {
        Some(
            self.data
                .batch(self.split, self.batch, self.seq, &mut *self.rng),
        )
    }
}
