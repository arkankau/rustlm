use std::{env, fs, process};

use rand::{rngs::StdRng, SeedableRng};
use train::{checkpoint, data::CharTokenizer, Gpt, GptConfig};

#[test]
fn test_save_load() {
    let dir = env::temp_dir().join(format!("rustlm-ckpt-test-{}", process::id()));
    let tok = CharTokenizer::from_text("abcde \n");
    let cfg = GptConfig {
        vocab_size: tok.vocab_size(),
        n_positions: 8,
        n_embd: 8,
        n_layer: 1,
        n_head: 2,
        layer_norm_epsilon: 1e-5,
    };
    let model = Gpt::new(cfg.clone(), &mut StdRng::seed_from_u64(7));
    checkpoint::save(&dir, &model, &tok).unwrap();

    let (loaded, tok2) = checkpoint::load(&dir).unwrap();
    assert_eq!(loaded.config, cfg);
    assert_eq!(tok2, tok);
    let ids = [0, 1, 2, 3];
    assert_eq!(
        model.forward(&ids, 1, 4).value().data(),
        loaded.forward(&ids, 1, 4).value().data()
    );
    fs::remove_dir_all(&dir).unwrap();
}
