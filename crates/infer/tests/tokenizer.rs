mod common;

use std::collections::HashMap;

use infer::{
    checkpoint,
    tokenizer::{byte_chars, pretokenize, Bpe, CharTokenizer, UnknownChar},
    StreamDecoder, Tokenizer,
};

// expected splits worked out by hand from gpt-2's regex
#[test]
fn test_pretokenize() {
    let cases: &[(&str, &[&str])] = &[
        ("Hello world", &["Hello", " world"]),
        ("Hello, world!", &["Hello", ",", " world", "!"]),
        // contractions split off, lowercase only
        ("don't", &["don", "'t"]),
        (
            "I'll we've they're she'd",
            &["I", "'ll", " we", "'ve", " they", "'re", " she", "'d"],
        ),
        ("DON'T", &["DON", "'", "T"]),
        (" 'quoted'", &[" '", "quoted", "'"]),
        // a run of spaces gives its last one to the next word
        ("  two spaces", &[" ", " two", " spaces"]),
        (" \n x", &[" \n", " x"]),
        // a newline is never a word's leading space, so blank lines split up
        ("a\n\nb", &["a", "\n", "\n", "b"]),
        ("\tindent", &["\t", "indent"]),
        // whitespace at the very end stays together
        ("end   ", &["end", "   "]),
        ("end\n\n", &["end", "\n\n"]),
        // numbers and punctuation runs
        ("x = 42;", &["x", " =", " 42", ";"]),
        ("3.14", &["3", ".", "14"]),
        ("1234567", &["1234567"]),
        ("...!!!", &["...!!!"]),
        ("$5", &["$", "5"]),
        // beyond ascii
        ("héllo wörld", &["héllo", " wörld"]),
        ("日本語 テキスト", &["日本語", " テキスト"]),
        ("hi 👋🏽 there", &["hi", " 👋🏽", " there"]),
        ("Ⅻ", &["Ⅻ"]),
        ("", &[]),
    ];
    for &(text, want) in cases {
        let got: Vec<&str> = pretokenize(text).collect();
        assert_eq!(got, want, "pretokenize({text:?})");
        assert_eq!(got.concat(), text);
    }
}

#[test]
fn test_byte_chars() {
    let table = byte_chars();
    assert_eq!(table[b'a' as usize], 'a');
    assert_eq!(table[b' ' as usize], 'Ġ');
    assert_eq!(table[b'\n' as usize], 'Ċ');
    assert_eq!(table[0], '\u{100}');
    let mut sorted = table.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 256, "every byte gets its own char");
}

/// all 256 bytes (id = byte value), then the tokens these merges make
fn tiny_bpe() -> Bpe {
    let merges = "#version: 0.2\nh e\nl l\nhe ll\nĠ w\no r\nĠw or\na a\n";
    let mut vocab: HashMap<String, usize> = byte_chars()
        .iter()
        .enumerate()
        .map(|(b, c)| (c.to_string(), b))
        .collect();
    for (i, token) in [
        "he",
        "ll",
        "hell",
        "Ġw",
        "or",
        "Ġwor",
        "aa",
        "<|endoftext|>",
    ]
    .iter()
    .enumerate()
    {
        vocab.insert(token.to_string(), 256 + i);
    }
    Bpe::new(&vocab, merges).unwrap()
}

#[test]
fn test_bpe_merges() {
    let bpe = tiny_bpe();
    assert_eq!(bpe.vocab_size(), 264);
    // "hello": he, ll, then he+ll; " world": Ġw (rank 3) before or (rank 4), then Ġw+or
    let (hell, wor) = (258, 261);
    assert_eq!(
        bpe.encode("hello world"),
        [hell, b'o' as usize, wor, b'l' as usize, b'd' as usize]
    );
    // merges never cross words: "he" + "llo" are separate words here, so no "hell"
    assert_eq!(bpe.encode("he-llo")[0], 256);
    assert_eq!(
        bpe.encode_word("aaa"),
        [262, b'a' as usize],
        "left to right"
    );
    assert_eq!(bpe.encode_word("aaaa"), [262, 262], "every occurrence");
    // the special token, written as text
    assert_eq!(bpe.end_of_text(), Some(263));
    assert_eq!(bpe.encode("hi<|endoftext|>he"), [104, 105, 263, 256]);
    // multi-byte chars become several byte tokens
    assert_eq!(bpe.encode("é"), [0xC3, 0xA9]);

    for text in [
        "hello world",
        "  héllo\n\n wörld 👋 <|endoftext|> again",
        "",
    ] {
        let ids = bpe.encode(text);
        assert_eq!(String::from_utf8(bpe.decode_bytes(&ids)).unwrap(), text);
    }
}

#[test]
fn test_bpe_bad_files() {
    let mut vocab: HashMap<String, usize> = byte_chars()
        .iter()
        .enumerate()
        .map(|(b, c)| (c.to_string(), b))
        .collect();
    let err = Bpe::new(&vocab, "h e\n").unwrap_err();
    assert!(err.contains("\"he\""), "{err}");
    vocab.remove("a");
    let err = Bpe::new(&vocab, "").unwrap_err();
    assert!(
        err.contains("past the vocab size") || err.contains("not in"),
        "{err}"
    );
}

#[test]
fn test_stream_decoder() {
    let wave = "👋".as_bytes(); // 4 bytes
    let mut d = StreamDecoder::new();
    assert_eq!(d.push(b"hi "), "hi ");
    assert_eq!(d.push(&wave[..2]), "", "half an emoji waits");
    assert_eq!(d.push(&wave[2..3]), "");
    assert_eq!(d.push(&[wave[3], b'!']), "👋!");
    // bytes that can never be utf-8
    assert_eq!(d.push(&[0xFF, b'a']), "\u{FFFD}a");
    // an unfinished char at the end
    assert_eq!(d.push(&wave[..1]), "");
    assert_eq!(d.finish(), "\u{FFFD}");
}

#[test]
fn test_char_tokenizer() {
    let t =
        CharTokenizer::from_json(r#"{"type": "char", "vocab": ["\n", " ", "a", "b"]}"#).unwrap();
    assert_eq!(t.encode("ab a\n"), Ok(vec![2, 3, 1, 2, 0]));
    assert_eq!(t.decode(&[3, 2]), "ba");
    assert_eq!(t.encode("abc"), Err(UnknownChar('c')));
    assert!(CharTokenizer::from_json(r#"{"type": "bpe", "vocab": []}"#).is_err());
    assert!(CharTokenizer::from_json(r#"{"type": "char", "vocab": ["ab"]}"#).is_err());
}

#[test]
fn test_checkpoint_tokenizer_matches_training() {
    let (dir, _, train_tok) = common::saved_checkpoint(20);
    let (_, tok) = checkpoint::load(dir.path()).unwrap();
    let text = "To be, or not to be";
    assert_eq!(tok.encode(text).unwrap(), train_tok.encode(text).unwrap());
    assert_eq!(tok.end_of_text(), None);
}

// openai's real vocabulary, if downloaded. the full comparison against tiktoken on tricky
// strings is in gpt2_reference.rs
#[test]
fn test_gpt2_known_ids() {
    let Some(dir) = common::downloaded_model("gpt2") else {
        return;
    };
    let config = checkpoint::load_config(&dir).unwrap();
    let tok = checkpoint::load_tokenizer(&dir, &config).unwrap();
    assert!(matches!(tok, Tokenizer::Bpe(_)));
    assert_eq!(tok.vocab_size(), 50257);
    assert_eq!(tok.end_of_text(), Some(50256));
    let ids = |s: &str| tok.encode(s).unwrap();
    assert_eq!(ids("Hello world"), [15496, 995]);
    assert_eq!(ids("Hello, world!"), [15496, 11, 995, 0]);
    assert_eq!(ids("a\n\nb"), [64, 198, 198, 65]);
    assert_eq!(ids("\n\n"), [628]);
    assert_eq!(ids("<|endoftext|>"), [50256]);
    let text = "Héllo  wörld 👋🏽\n\n\tdon't 1234!";
    assert_eq!(tok.decode(&ids(text)), text);
}
