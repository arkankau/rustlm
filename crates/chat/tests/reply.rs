use chat::{Chat, MAX_REPLY};
use rand::{rngs::StdRng, SeedableRng};
use train::{data::CharTokenizer, Gpt, GptConfig};

// untrained model, so replies are random chars from the vocab
fn tiny_chat() -> Chat {
    let tok = CharTokenizer::from_text("ROMEO:\nhello there, sir!\n\nYOU:\nhi\n");
    let cfg = GptConfig {
        vocab_size: tok.vocab_size(),
        n_positions: 32,
        n_embd: 16,
        n_layer: 1,
        n_head: 2,
        layer_norm_epsilon: 1e-5,
    };
    let model = Gpt::new(cfg, &mut StdRng::seed_from_u64(0));
    Chat::new(model, tok, "YOU", 1).unwrap()
}

#[test]
fn test_reply_stops() {
    let mut chat = tiny_chat();
    for msg in ["hello", "hi there", "and again"] {
        let reply: String = chat.reply(msg).collect();
        // either the speech ended with a blank line or it hit the cap
        assert!(reply.ends_with("\n\n") || reply.chars().count() == MAX_REPLY);
    }
}

#[test]
fn test_unknown_chars_and_cut_off_replies() {
    let mut chat = tiny_chat();
    // digits and emoji aren't in the vocab, they just get skipped
    let first: Vec<char> = chat.reply("hi 42 😀").take(3).collect();
    assert_eq!(first.len(), 3);

    // stopping early doesn't break the next turn
    let reply: String = chat.reply("hello").collect();
    assert!(!reply.is_empty());
}

#[test]
fn test_no_newline_in_vocab() {
    let tok = CharTokenizer::from_text("abc");
    let cfg = GptConfig {
        vocab_size: 3,
        n_positions: 8,
        n_embd: 8,
        n_layer: 1,
        n_head: 2,
        layer_norm_epsilon: 1e-5,
    };
    let model = Gpt::new(cfg, &mut StdRng::seed_from_u64(0));
    assert!(Chat::new(model, tok, "YOU", 0).is_err());
}
