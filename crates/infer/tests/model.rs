mod common;

use std::fs;

use common::{assert_close, random_ids, saved_checkpoint};
use infer::{checkpoint, Gpt, LoadError, Logits, Tokenizer};
use rand::{rngs::StdRng, SeedableRng};

// inference reimplements the forward pass without autograd; it must agree with training's
#[test]
fn test_matches_training_forward() {
    let (dir, train_model, _) = saved_checkpoint(1);
    let (model, tokenizer) = checkpoint::load(dir.path()).unwrap();
    assert!(matches!(tokenizer, Tokenizer::Char(_)));
    assert_eq!(model.num_params(), train_model.num_params());

    let mut rng = StdRng::seed_from_u64(2);
    let ids = random_ids(16, model.config.vocab_size, &mut rng);
    let want = train_model.forward(&ids, 1, ids.len());
    let mut cache = model.new_cache();
    let got = model.forward(&ids, &mut cache, Logits::All);
    assert_eq!(got.shape(), &[16, model.config.vocab_size]);
    assert_close(
        got.data(),
        want.value().data(),
        1e-5,
        "full forward vs train",
    );
    assert_eq!(cache.len(), 16);
}

#[test]
fn test_cached_decoding_matches_full_forward() {
    let (dir, _, _) = saved_checkpoint(3);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let v = model.config.vocab_size;
    let ids = random_ids(12, v, &mut StdRng::seed_from_u64(4));
    let full = model.forward(&ids, &mut model.new_cache(), Logits::All);
    let row = |i: usize| &full.data()[i * v..(i + 1) * v];

    // prefill a 5 token prompt, then one token at a time
    let mut cache = model.new_cache();
    let last = model.forward(&ids[..5], &mut cache, Logits::Last);
    assert_eq!(last.shape(), &[1, v]);
    assert_close(last.data(), row(4), 1e-5, "prefill");
    for i in 5..ids.len() {
        let step = model.forward(&ids[i..=i], &mut cache, Logits::Last);
        assert_close(step.data(), row(i), 1e-5, &format!("decode step {i}"));
    }

    // a prompt fed in uneven chunks
    let mut cache = model.new_cache();
    let mut got = Vec::new();
    for chunk in [&ids[..3], &ids[3..4], &ids[4..11], &ids[11..]] {
        got.extend(model.forward(chunk, &mut cache, Logits::All).into_data());
    }
    assert_close(&got, full.data(), 1e-5, "chunked prefill");
}

#[test]
#[should_panic(expected = "don't fit")]
fn test_forward_past_context_panics() {
    let (dir, _, _) = saved_checkpoint(5);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let mut cache = model.new_cache();
    let _ = model.forward(&[0; 10], &mut cache, Logits::Last);
    let _ = model.forward(&[0; 7], &mut cache, Logits::Last); // 17 > 16 positions
}

#[test]
fn test_model_is_shareable_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Gpt>();
    assert_send_sync::<Tokenizer>();
}

#[test]
fn test_load_errors_name_the_file() {
    let (dir, _, _) = saved_checkpoint(6);
    let config_path = dir.path().join(checkpoint::CONFIG_FILE);
    let config = fs::read_to_string(&config_path).unwrap();

    // a weight with the wrong shape
    fs::write(
        &config_path,
        config.replace("\"n_embd\": 16", "\"n_embd\": 8"),
    )
    .unwrap();
    let err = checkpoint::load(dir.path()).unwrap_err();
    assert!(matches!(err, LoadError::Invalid { .. }), "{err}");
    let msg = err.to_string();
    assert!(
        msg.contains("model.safetensors") && msg.contains("wte.weight"),
        "{msg}"
    );

    // the vocab doesn't match the tokenizer
    fs::write(
        &config_path,
        config.replace("\"vocab_size\": ", "\"vocab_size\": 1"),
    )
    .unwrap();
    let msg = checkpoint::load(dir.path()).unwrap_err().to_string();
    assert!(msg.contains("tokenizer has"), "{msg}");

    // gpt-2 style config but no vocab.json
    fs::write(
        &config_path,
        config.replace("\"tokenizer\": \"char\"", "\"x\": 0"),
    )
    .unwrap();
    let err = checkpoint::load(dir.path()).unwrap_err();
    assert!(matches!(err, LoadError::Io { .. }));
    assert!(err.to_string().contains("vocab.json"), "{err}");

    // unsupported activation
    let swapped = config.replace("gelu_new", "relu");
    fs::write(&config_path, swapped).unwrap();
    let msg = checkpoint::load(dir.path()).unwrap_err().to_string();
    assert!(msg.contains("relu"), "{msg}");

    fs::remove_file(&config_path).unwrap();
    assert!(matches!(
        checkpoint::load(dir.path()).unwrap_err(),
        LoadError::Io { .. }
    ));
}
