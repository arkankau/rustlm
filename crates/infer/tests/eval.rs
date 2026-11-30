mod common;

use common::{saved_checkpoint, TEXT};
use infer::{checkpoint, eval};
use train::data::{CharTokenizer, Dataset};

#[test]
fn test_validation_split_matches_training() {
    let text = "abcdéfghij"; // a multi-byte char before the split point
    let tok = CharTokenizer::from_text(text);
    for fraction in [0.1, 0.25, 0.5] {
        let data = Dataset::new(tok.encode(text).unwrap(), fraction);
        let val = eval::validation_split(text, fraction);
        assert_eq!(tok.encode(val).unwrap(), data.val, "fraction {fraction}");
    }
}

// for a char model, eval's loss must equal the training crate's loss on the same windows
#[test]
fn test_score_matches_training_loss() {
    let (dir, train_model, train_tok) = saved_checkpoint(30);
    let (model, tok) = checkpoint::load(dir.path()).unwrap();
    let mut windows = 0;
    let score = eval::evaluate(&model, &tok, TEXT, None, |_, total| windows = total).unwrap();

    let ids = train_tok.encode(TEXT).unwrap();
    let t = model.config.n_positions;
    let mut nats = 0.0;
    let mut count = 0;
    for start in (0..ids.len() - 1).step_by(t) {
        let end = (start + t).min(ids.len() - 1);
        let loss = train_model.loss(&ids[start..end], &ids[start + 1..=end], 1, end - start);
        nats += loss.item() as f64 * (end - start) as f64;
        count += end - start;
    }
    assert_eq!(windows, (ids.len() - 1).div_ceil(t));
    assert_eq!(score.tokens, count);
    // one char per token, and every char but the first is predicted
    assert_eq!(score.chars, TEXT.chars().count() - 1);
    assert!(
        (score.nats - nats).abs() < 1e-3 * nats,
        "{} vs {nats}",
        score.nats
    );
    let bpc = score.nats / std::f64::consts::LN_2 / score.chars as f64;
    assert!((score.bits_per_char() - bpc).abs() < 1e-12);
}
