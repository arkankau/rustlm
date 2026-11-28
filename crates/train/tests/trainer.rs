use std::{env, fs, process};

use rand::{rngs::StdRng, SeedableRng};
use train::{
    checkpoint,
    trainer::{train, TrainConfig},
};

#[test]
fn test_short_run() {
    let text = "to be or not to be, that is the question.\n".repeat(60);
    let dir = env::temp_dir().join(format!("rustlm-train-test-{}", process::id()));
    let cfg = TrainConfig {
        n_layer: 1,
        n_head: 2,
        n_embd: 16,
        block_size: 16,
        batch_size: 8,
        max_steps: 150,
        lr: 1e-2,
        min_lr: 1e-3,
        warmup_steps: 10,
        eval_interval: 50,
        eval_iters: 4,
        log_interval: 1000,
        ..TrainConfig::default()
    };
    let summary = train(&text, &dir, &cfg, None).unwrap();
    assert!(
        summary.best_val_loss < 0.6 * summary.initial_val_loss,
        "val loss {} -> {}",
        summary.initial_val_loss,
        summary.best_val_loss
    );
    for file in [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "train_log.csv",
        "eval_log.csv",
    ] {
        assert!(dir.join(file).exists(), "{file} missing");
    }

    // the saved checkpoint loads and can generate
    let (model, tok) = checkpoint::load(&dir).unwrap();
    let prompt = tok.encode("to be").unwrap();
    let out = model.generate(&prompt, 10, 0.0, None, &mut StdRng::seed_from_u64(0));
    assert_eq!(out.len(), 15);
    fs::remove_dir_all(&dir).unwrap();
}
