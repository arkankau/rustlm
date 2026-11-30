//! chat on top of `infer`. the models only continue text, so every message becomes a
//! speech in a play script: you speak as `name`, the model answers as whoever it picks

use infer::{tokenizer::UnknownChar, Generator, Gpt, Sampler, StreamDecoder, Tokenizer};
use rand::{rngs::StdRng, SeedableRng};

/// replies stop after this many chars if the model never ends its speech
pub const MAX_REPLY: usize = 300;

/// borrows the model, so it lives on whichever thread owns the model
pub struct Chat<'a> {
    tokenizer: Tokenizer,
    name: String,
    /// the whole script so far, one growing prompt with a kv cache
    script: Generator<'a, StdRng>,
    /// newlines at the end of the script, the next speech needs two before it
    newlines: usize,
}

impl<'a> Chat<'a> {
    pub fn new(
        model: &'a Gpt,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        sampler: Sampler,
        seed: u64,
    ) -> Result<Self, UnknownChar> {
        let (start, newlines) = match tokenizer.end_of_text() {
            // gpt-2 saw <|endoftext|> before every document
            Some(eot) => (vec![eot], 2),
            None => (tokenizer.encode("\n")?, 1),
        };
        Ok(Self {
            script: Generator::new(model, &start, sampler, StdRng::seed_from_u64(seed)),
            tokenizer,
            name: name.into(),
            newlines,
        })
    }

    /// adds your speech to the script, the reply comes out a token at a time
    pub fn reply(&mut self, msg: &str) -> Reply<'_, 'a> {
        // a reply that got cut off still needs its blank line before the next speaker
        let gap = "\n".repeat(2usize.saturating_sub(self.newlines));
        let turn = format!("{gap}{}:\n{}\n\n", self.name, msg.trim());
        let ids = self.encode_lossy(&turn);
        self.script.push(&ids);
        self.newlines = 2;
        Reply {
            chat: self,
            decoder: StreamDecoder::new(),
            newlines: 0,
            len: 0,
        }
    }

    // only the char tokenizer fails, on characters it never saw. those get dropped
    fn encode_lossy(&self, text: &str) -> Vec<usize> {
        let mut text = text.to_string();
        loop {
            match self.tokenizer.encode(&text) {
                Ok(ids) => return ids,
                Err(UnknownChar(c)) => text.retain(|x| x != c),
            }
        }
    }
}

/// the model's speech, piece by piece. ends at the blank line after it, at gpt-2's
/// end of text, or after MAX_REPLY chars
pub struct Reply<'c, 'a> {
    chat: &'c mut Chat<'a>,
    decoder: StreamDecoder,
    newlines: usize,
    len: usize,
}

impl Iterator for Reply<'_, '_> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        if self.newlines >= 2 || self.len >= MAX_REPLY {
            return None;
        }
        let chat = &mut *self.chat;
        let id = chat.script.next()?;
        if Some(id) == chat.tokenizer.end_of_text() {
            // a new document starts, which needs no blank line
            self.newlines = 2;
            chat.newlines = 2;
            return None;
        }
        // a multi-byte char split over tokens comes out once it's complete
        let text = self.decoder.push(&chat.tokenizer.decode_bytes(&[id]));
        let trailing = text.len() - text.trim_end_matches('\n').len();
        self.newlines = if trailing == text.len() {
            self.newlines + trailing
        } else {
            trailing
        };
        chat.newlines = self.newlines;
        self.len += text.chars().count();
        Some(text)
    }
}
