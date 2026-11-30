//! gpt-2 splits text into words before bpe, with this regex:
//!
//! ```text
//! 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//! ```
//!
//! rust's `regex` crate has no lookahead `(?!\S)`, so this is a hand-written scanner that
//! tries the same alternatives in the same order. merges never cross these pieces, which
//! is why " the" and "the" are different tokens.
//!
//! character classes come from std: letters are `is_alphabetic() && !is_numeric()`,
//! numbers `is_numeric()` (exactly `\p{N}`), whitespace `is_whitespace()` (the same set
//! tiktoken's `\s` uses). `is_alphabetic` also covers some combining marks that `\p{L}`
//! doesn't (e.g. devanagari vowel signs), the one known difference.

/// the regex's contractions (none is a prefix of another, so order doesn't matter)
const CONTRACTIONS: [&str; 7] = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Space,
    /// anything else: punctuation, symbols, emoji
    Other,
}

fn class(c: char) -> Class {
    if c.is_whitespace() {
        Class::Space
    } else if c.is_numeric() {
        Class::Number
    } else if c.is_alphabetic() {
        Class::Letter
    } else {
        Class::Other
    }
}

/// iterator over the pieces of `text`, which concatenate back to exactly `text`
pub fn pretokenize(text: &str) -> Pieces<'_> {
    Pieces { rest: text }
}

#[derive(Clone, Debug)]
pub struct Pieces<'a> {
    rest: &'a str,
}

impl<'a> Iterator for Pieces<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let (piece, rest) = self.rest.split_at(match_len(self.rest));
        self.rest = rest;
        Some(piece)
    }
}

/// byte length of the regex's match at the start of `s` (never 0 for non-empty `s`)
fn match_len(s: &str) -> usize {
    // 's|'t|'re|'ve|'m|'ll|'d
    if s.starts_with('\'') {
        if let Some(c) = CONTRACTIONS.iter().find(|c| s.starts_with(*c)) {
            return c.len();
        }
    }

    //  ?\p{L}+ |  ?\p{N}+ |  ?[^\s\p{L}\p{N}]+
    // one optional leading space, then a run of a single class
    let mut chars = s.chars();
    let first = chars.next().expect("match_len on empty string");
    let (skip, head) = match chars.next() {
        Some(next) if first == ' ' && class(next) != Class::Space => (1, next),
        _ => (0, first),
    };
    let head_class = class(head);
    if head_class != Class::Space {
        let run = run_len(&s[skip..], head_class);
        return skip + run;
    }

    // \s+(?!\S) | \s+
    let spaces = run_len(s, Class::Space);
    if spaces == s.len() {
        // whitespace to the end of the text
        return spaces;
    }
    // followed by a non-space: the lookahead makes \s+ give back its last char, so that
    // char can start the next piece (" word"). if that leaves nothing, \s+ takes one char
    let last = s[..spaces].chars().next_back().unwrap();
    let without_last = spaces - last.len_utf8();
    if without_last > 0 {
        without_last
    } else {
        spaces
    }
}

/// byte length of the run of `class` characters at the start of `s`
fn run_len(s: &str, c: Class) -> usize {
    s.char_indices()
        .find(|&(_, ch)| class(ch) != c)
        .map_or(s.len(), |(i, _)| i)
}
