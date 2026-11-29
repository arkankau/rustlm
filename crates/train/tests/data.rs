use rand::{rngs::StdRng, SeedableRng};
use train::data::{CharTokenizer, Dataset, Split, UnknownChar};

#[test]
fn test_tokenizer() {
    let tok = CharTokenizer::from_text("hello world\n");
    assert_eq!(tok.vocab_size(), 9);
    let ids = tok.encode("hold").unwrap();
    assert_eq!(tok.decode(&ids), "hold");
    assert_eq!(tok.encode("hz"), Err(UnknownChar('z')));
    assert_eq!(tok.decode(&tok.encode_lossy("hz!o")), "ho");

    let json = serde_json::to_string(&tok).unwrap();
    assert!(json.contains(r#""type":"char""#));
    let back: CharTokenizer = serde_json::from_str(&json).unwrap();
    assert_eq!(back, tok);
}

#[test]
fn test_batches_shifted() {
    let ds = Dataset::new((0..100).collect(), 0.1);
    assert_eq!(ds.train.len(), 90);
    assert_eq!(ds.val, (90..100).collect::<Vec<_>>());

    let (x, y) = ds.batch(Split::Train, 4, 8, &mut StdRng::seed_from_u64(0));
    assert_eq!(x.len(), 32);
    // each target is the next token
    for (xi, yi) in x.iter().zip(&y) {
        assert_eq!(xi + 1, *yi);
    }
    // train batches never reach into val
    assert!(x.iter().all(|&t| t < 90));
}

#[test]
fn test_batch_iterator() {
    let ds = Dataset::new((0..200).collect(), 0.1);
    let mut rng_a = StdRng::seed_from_u64(1);
    let mut rng_b = StdRng::seed_from_u64(1);

    // same rng seed, same batches as calling batch() by hand
    let from_iter: Vec<_> = ds.batches(Split::Val, 2, 4, &mut rng_a).take(3).collect();
    let from_calls: Vec<_> = (0..3)
        .map(|_| ds.batch(Split::Val, 2, 4, &mut rng_b))
        .collect();
    assert_eq!(from_iter, from_calls);

    assert!(from_iter.iter().all(|(x, _)| x.iter().all(|&t| t >= 180)));
    assert_eq!(
        format!("{ds:?}"),
        "Dataset { train_tokens: 180, val_tokens: 20 }"
    );
}
