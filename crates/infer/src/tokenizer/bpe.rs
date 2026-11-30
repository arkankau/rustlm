//! gpt-2's byte-level bpe, from its `vocab.json` and `merges.txt`
//!
//! text is utf-8 bytes, every byte is a token, and `merges.txt` lists which adjacent
//! pair to fuse next, most frequent (in openai's training data) first. encoding a word
//! repeatedly fuses its best-ranked pair until no listed pair is left.
//!
//! the files store tokens as text, with each byte drawn as a printable character (see
//! `byte_chars`). since every fused pair is itself in the vocabulary, this works on
//! token ids instead: a merge is (left id, right id) -> fused id, no strings involved.

use std::collections::HashMap;

use super::pretokenize::pretokenize;

pub const END_OF_TEXT: &str = "<|endoftext|>";

#[derive(Clone, Debug)]
pub struct Bpe {
    /// id -> the bytes it stands for
    token_bytes: Vec<Vec<u8>>,
    /// id of the token for each single byte
    byte_tokens: Vec<usize>,
    /// (left, right) -> (rank, fused id); lower rank merges first
    merges: HashMap<(usize, usize), (usize, usize)>,
    end_of_text: Option<usize>,
}

/// how gpt-2's files spell each byte: printable latin-1 bytes stand for themselves, and
/// the other 68 (control chars, space, ...) are shifted to U+0100 and up, so that every
/// token is printable text in a json file. a space becomes 'Ġ', a newline 'Ċ'
pub fn byte_chars() -> [char; 256] {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    let mut table = ['\0'; 256];
    let mut shifted = 0;
    for b in 0..=255u8 {
        table[b as usize] = if printable(b) {
            char::from(b)
        } else {
            shifted += 1;
            char::from_u32(255 + shifted).unwrap()
        };
    }
    table
}

impl Bpe {
    /// `vocab` maps token text to id (the contents of vocab.json), `merges` is the text of
    /// merges.txt. errors name the offending token or line
    pub fn new(vocab: &HashMap<String, usize>, merges: &str) -> Result<Self, String> {
        let chars = byte_chars();
        let char_to_byte: HashMap<char, u8> = chars
            .iter()
            .enumerate()
            .map(|(b, &c)| (c, b as u8))
            .collect();

        let n = vocab.len();
        let mut token_bytes: Vec<Option<Vec<u8>>> = vec![None; n];
        let mut end_of_text = None;
        for (text, &id) in vocab {
            let slot = token_bytes
                .get_mut(id)
                .ok_or_else(|| format!("token {text:?} has id {id}, past the vocab size {n}"))?;
            let bytes = if text == END_OF_TEXT {
                end_of_text = Some(id);
                text.as_bytes().to_vec()
            } else {
                text.chars()
                    .map(|c| {
                        char_to_byte
                            .get(&c)
                            .copied()
                            .ok_or_else(|| format!("token {text:?} has non-byte char {c:?}"))
                    })
                    .collect::<Result<_, _>>()?
            };
            if slot.replace(bytes).is_some() {
                return Err(format!("two tokens have id {id}"));
            }
        }
        // every id is used exactly once since there are n tokens and n slots
        let token_bytes: Vec<Vec<u8>> = token_bytes.into_iter().map(Option::unwrap).collect();

        let id_of = |text: &str| {
            vocab
                .get(text)
                .copied()
                .ok_or_else(|| format!("{text:?} is not in the vocabulary"))
        };
        let mut byte_tokens = vec![0; 256];
        for (b, &c) in chars.iter().enumerate() {
            byte_tokens[b] = id_of(&c.to_string())?;
        }

        let mut merge_map = HashMap::new();
        let lines = merges
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with("#version"));
        for (rank, line) in lines.enumerate() {
            let (left, right) = line
                .split_once(' ')
                .ok_or_else(|| format!("merge {line:?} isn't two tokens"))?;
            let fused = id_of(&format!("{left}{right}"))?;
            merge_map.insert((id_of(left)?, id_of(right)?), (rank, fused));
        }

        Ok(Self {
            token_bytes,
            byte_tokens,
            merges: merge_map,
            end_of_text,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    pub fn end_of_text(&self) -> Option<usize> {
        self.end_of_text
    }

    /// the literal text `<|endoftext|>` becomes its special token (as in hugging face's
    /// tokenizer), everything else is split into words and each word merged separately
    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        // words repeat a lot in real text, so remember each one's tokens
        let mut seen: HashMap<&str, Vec<usize>> = HashMap::new();
        let mut encode_chunk = |chunk, out: &mut Vec<usize>| {
            for word in pretokenize(chunk) {
                let ids = seen.entry(word).or_insert_with(|| self.encode_word(word));
                out.extend_from_slice(ids);
            }
        };
        match self.end_of_text {
            Some(eot) => {
                for (i, chunk) in text.split(END_OF_TEXT).enumerate() {
                    if i > 0 {
                        out.push(eot);
                    }
                    encode_chunk(chunk, &mut out);
                }
            }
            None => encode_chunk(text, &mut out),
        }
        out
    }

    /// bpe on one pre-tokenized word
    pub fn encode_word(&self, word: &str) -> Vec<usize> {
        let mut parts: Vec<usize> = word.bytes().map(|b| self.byte_tokens[b as usize]).collect();
        loop {
            // the adjacent pair that merges first (lowest rank)
            let best = parts
                .windows(2)
                .filter_map(|w| {
                    self.merges
                        .get(&(w[0], w[1]))
                        .map(|&(rank, fused)| (rank, fused, (w[0], w[1])))
                })
                .min();
            let Some((_, fused, pair)) = best else {
                return parts;
            };
            // fuse every occurrence of that pair, left to right, like openai's encoder.py
            let mut merged = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && (parts[i], parts[i + 1]) == pair {
                    merged.push(fused);
                    i += 2;
                } else {
                    merged.push(parts[i]);
                    i += 1;
                }
            }
            parts = merged;
        }
    }

    /// the raw bytes; a token can end partway through a multi-byte character, so these
    /// aren't always valid utf-8 on their own (see `StreamDecoder`)
    pub fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&id| {
                self.token_bytes.get(id).unwrap_or_else(|| {
                    panic!("token id {id} is past the vocab size {}", self.vocab_size())
                })
            })
            .copied()
            .collect()
    }
}
