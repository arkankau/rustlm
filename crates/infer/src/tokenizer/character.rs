//! the character tokenizer `train` writes: tokenizer.json is {"type": "char", "vocab": [...]}
//! and a token's id is its index in `vocab`

use std::collections::HashMap;

use serde::Deserialize;

#[derive(Clone, Debug)]
pub struct CharTokenizer {
    vocab: Vec<char>,
    index: HashMap<char, usize>,
}

#[derive(Deserialize)]
struct TokenizerFile {
    #[serde(rename = "type")]
    kind: String,
    vocab: Vec<String>,
}

/// a character the model has never seen, so it has no token
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownChar(pub char);

impl std::fmt::Display for UnknownChar {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "character {:?} is not in the model's vocabulary", self.0)
    }
}

impl std::error::Error for UnknownChar {}

impl CharTokenizer {
    pub fn from_json(json: &str) -> Result<Self, String> {
        let file: TokenizerFile = serde_json::from_str(json).map_err(|e| e.to_string())?;
        if file.kind != "char" {
            return Err(format!(
                "expected a \"char\" tokenizer, found {:?}",
                file.kind
            ));
        }
        let vocab = file
            .vocab
            .iter()
            .map(|s| {
                let mut chars = s.chars();
                match (chars.next(), chars.next()) {
                    (Some(c), None) => Ok(c),
                    _ => Err(format!("vocab entry {s:?} is not a single character")),
                }
            })
            .collect::<Result<Vec<char>, String>>()?;
        Ok(Self::from_vocab(vocab))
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

    pub fn decode(&self, ids: &[usize]) -> String {
        ids.iter().map(|&i| self.vocab[i]).collect()
    }
}
