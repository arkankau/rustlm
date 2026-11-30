//! text <-> token ids for both kinds of model this crate runs

mod bpe;
mod character;
mod pretokenize;

pub use bpe::{byte_chars, Bpe, END_OF_TEXT};
pub use character::{CharTokenizer, UnknownChar};
pub use pretokenize::{pretokenize, Pieces};

/// an enum rather than a trait object: there are exactly two kinds, both known here, and
/// the loader picks one from config.json (training's `Sequential` is the opposite case: it
/// takes any `Layer`, including ones defined outside the crate, so it boxes `dyn Layer`)
#[derive(Clone, Debug)]
pub enum Tokenizer {
    /// one token per character, for models trained by `train`
    Char(CharTokenizer),
    /// gpt-2's byte-level bpe
    Bpe(Bpe),
}

impl Tokenizer {
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Char(_) => "char",
            Self::Bpe(_) => "bpe",
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Char(t) => t.vocab_size(),
            Self::Bpe(t) => t.vocab_size(),
        }
    }

    /// bpe can encode any text; the char tokenizer fails on characters it never saw
    pub fn encode(&self, text: &str) -> Result<Vec<usize>, UnknownChar> {
        match self {
            Self::Char(t) => t.encode(text),
            Self::Bpe(t) => Ok(t.encode(text)),
        }
    }

    pub fn decode_bytes(&self, ids: &[usize]) -> Vec<u8> {
        match self {
            Self::Char(t) => t.decode(ids).into_bytes(),
            Self::Bpe(t) => t.decode_bytes(ids),
        }
    }

    /// invalid utf-8 (only possible if a sequence of bpe tokens is cut mid-character)
    /// becomes U+FFFD
    pub fn decode(&self, ids: &[usize]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// the token that separates documents, if there is one; gpt-2 emits it when it thinks
    /// the text is over
    pub fn end_of_text(&self) -> Option<usize> {
        match self {
            Self::Char(_) => None,
            Self::Bpe(t) => t.end_of_text(),
        }
    }
}

/// turns token bytes into text one token at a time. gpt-2 often spells a multi-byte
/// character (an emoji, say) with several tokens, so bytes that don't finish a character
/// wait for the next token instead of printing as garbage
#[derive(Clone, Debug, Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// the text that `bytes` completes
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(s) => {
                    out.push_str(s);
                    self.pending.clear();
                    return out;
                }
                Err(e) => {
                    let good = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.pending[..good]).unwrap());
                    match e.error_len() {
                        // an unfinished character at the end: keep it for later
                        None => {
                            self.pending.drain(..good);
                            return out;
                        }
                        // bytes that can never be valid
                        Some(bad) => {
                            out.push(char::REPLACEMENT_CHARACTER);
                            self.pending.drain(..good + bad);
                        }
                    }
                }
            }
        }
    }

    /// whatever is left when generation stops
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }
}
