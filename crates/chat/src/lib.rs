//! chat on top of a trained checkpoint. the model only knows play scripts, so every
//! message becomes a line in one: you speak as `name`, it answers as whoever it picks

use rand::{rngs::StdRng, SeedableRng};
use train::{
    data::{CharTokenizer, UnknownChar},
    Gpt,
};

/// replies stop here if the model never ends its speech
pub const MAX_REPLY: usize = 300;

pub struct Chat {
    model: Gpt,
    tokenizer: CharTokenizer,
    name: String,
    newline: usize,
    history: Vec<usize>,
    rng: StdRng,
    pub temperature: f32,
    pub top_k: Option<usize>,
}

impl Chat {
    pub fn new(
        model: Gpt,
        tokenizer: CharTokenizer,
        name: impl Into<String>,
        seed: u64,
    ) -> Result<Self, UnknownChar> {
        let newline = tokenizer.encode("\n")?[0];
        Ok(Self {
            model,
            tokenizer,
            name: name.into(),
            newline,
            history: Vec::new(),
            rng: StdRng::seed_from_u64(seed),
            temperature: 0.8,
            top_k: Some(40),
        })
    }

    /// adds your line to the script, the reply comes out one char at a time
    pub fn reply(&mut self, msg: &str) -> Reply<'_> {
        // a reply that got cut off still needs its blank line before the next speaker
        while !self.history.ends_with(&[self.newline, self.newline]) {
            self.history.push(self.newline);
        }
        let turn = format!("{}:\n{}\n\n", self.name, msg.trim());
        self.history.extend(self.tokenizer.encode_lossy(&turn));

        // the model only sees its last n_positions chars anyway
        let context = self.model.config.n_positions;
        if self.history.len() > context {
            self.history.drain(..self.history.len() - context);
        }
        Reply {
            chat: self,
            len: 0,
            tail: ['\0'; 2],
        }
    }
}

/// ends at the blank line after the model's speech, or after MAX_REPLY chars
pub struct Reply<'a> {
    chat: &'a mut Chat,
    len: usize,
    tail: [char; 2],
}

impl Iterator for Reply<'_> {
    type Item = char;

    fn next(&mut self) -> Option<char> {
        if self.len == MAX_REPLY || self.tail == ['\n'; 2] {
            return None;
        }
        let chat = &mut *self.chat;
        let tokens = chat.model.generate(
            &chat.history,
            1,
            chat.temperature,
            chat.top_k,
            &mut chat.rng,
        );
        let id = tokens[tokens.len() - 1];
        chat.history.push(id);
        let c = chat.tokenizer.decode(&[id]).chars().next()?;
        self.len += 1;
        self.tail = [self.tail[1], c];
        Some(c)
    }
}
