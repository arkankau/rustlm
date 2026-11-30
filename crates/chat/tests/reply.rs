use std::{env, fs, process};

use chat::{Chat, MAX_REPLY};
use infer::{checkpoint, Gpt, Sampler, Tokenizer};
use rand::{rngs::StdRng, SeedableRng};
use train::{data::CharTokenizer, GptConfig};

// an untrained model saved by `train` and loaded by `infer`, so replies are random chars
fn tiny_model(vocab_text: &str, name: &str) -> (Gpt, Tokenizer) {
    let tok = CharTokenizer::from_text(vocab_text);
    let cfg = GptConfig {
        vocab_size: tok.vocab_size(),
        n_positions: 32,
        n_embd: 16,
        n_layer: 1,
        n_head: 2,
        layer_norm_epsilon: 1e-5,
    };
    let model = train::Gpt::new(cfg, &mut StdRng::seed_from_u64(0));
    let dir = env::temp_dir().join(format!("rustlm-chat-{name}-{}", process::id()));
    train::checkpoint::save(&dir, &model, &tok).unwrap();
    let loaded = checkpoint::load(&dir).unwrap();
    fs::remove_dir_all(&dir).unwrap();
    loaded
}

const VOCAB: &str = "ROMEO:\nhello there, sir!\n\nYOU:\nhi\n";

#[test]
fn test_reply_stops() {
    let (model, tok) = tiny_model(VOCAB, "stops");
    let mut chat = Chat::new(&model, tok, "YOU", Sampler::default(), 1).unwrap();
    // 32 positions, so these also run past the context
    for msg in ["hello", "hi there", "and again"] {
        let reply: String = chat.reply(msg).collect();
        // either the speech ended with a blank line or it hit the cap
        assert!(reply.ends_with("\n\n") || reply.chars().count() >= MAX_REPLY);
    }
}

#[test]
fn test_unknown_chars_and_cut_off_replies() {
    let (model, tok) = tiny_model(VOCAB, "unknown");
    let mut chat = Chat::new(&model, tok, "YOU", Sampler::default(), 2).unwrap();
    // digits and emoji aren't in the vocab, they just get skipped
    let first: Vec<String> = chat.reply("hi 42 😀").take(3).collect();
    assert_eq!(first.len(), 3);

    // stopping early doesn't break the next turn
    let reply: String = chat.reply("hello").collect();
    assert!(!reply.is_empty());
}

#[test]
fn test_no_newline_in_vocab() {
    let (model, tok) = tiny_model("abc", "newline");
    assert!(Chat::new(&model, tok, "YOU", Sampler::default(), 0).is_err());
}
