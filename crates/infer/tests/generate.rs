mod common;

use common::saved_checkpoint;
use infer::{checkpoint, sampling::argmax, Generator, Sampler};
use rand::{rngs::StdRng, SeedableRng};

fn rng(seed: u64) -> StdRng {
    StdRng::seed_from_u64(seed)
}

#[test]
fn test_cache_gives_same_tokens_as_rerunning() {
    let (dir, _, _) = saved_checkpoint(10);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let prompt = [1, 2, 3];
    // fills the 16 position context exactly, so neither mode has to drop anything
    let n = model.config.n_positions - prompt.len();
    for sampler in [Sampler::greedy(), Sampler::default()] {
        let cached: Vec<usize> = Generator::new(&model, &prompt, sampler, rng(0))
            .take(n)
            .collect();
        let rerun: Vec<usize> = Generator::new(&model, &prompt, sampler, rng(0))
            .without_cache()
            .take(n)
            .collect();
        assert_eq!(cached, rerun, "{sampler:?}");
    }
}

#[test]
fn test_greedy_matches_training_generate() {
    let (dir, train_model, _) = saved_checkpoint(11);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let prompt = [4, 0, 7];
    let want = train_model.generate(&prompt, 13, 0.0, None, &mut rng(0));
    let mut gen = Generator::new(&model, &prompt, Sampler::greedy(), rng(0));
    gen.by_ref().take(13).for_each(drop);
    assert_eq!(gen.tokens(), &want[..]);
}

#[test]
fn test_push_mid_generation() {
    let (dir, _, _) = saved_checkpoint(14);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let mut gen = Generator::new(&model, &[1, 2], Sampler::greedy(), rng(0));
    gen.by_ref().take(3).for_each(drop);
    // like a chat: someone else's tokens go in between the model's
    gen.push(&[5, 6, 7]);
    gen.by_ref().take(4).for_each(drop);

    // same as a fresh generator with everything before the last 4 as its prompt
    let prompt = &gen.tokens()[..gen.tokens().len() - 4];
    let want: Vec<usize> = Generator::new(&model, prompt, Sampler::greedy(), rng(0))
        .take(4)
        .collect();
    assert_eq!(gen.tokens()[prompt.len()..], want);
}

#[test]
fn test_runs_past_the_context_length() {
    let (dir, _, _) = saved_checkpoint(12);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let n_pos = model.config.n_positions;
    let mut gen = Generator::new(&model, &[0], Sampler::default(), rng(1));
    for _ in 0..3 * n_pos {
        assert!(gen.next().is_some());
        assert!(gen.context_len() <= n_pos);
    }
    assert_eq!(gen.tokens().len(), 1 + 3 * n_pos);

    // a prompt longer than the context is cut to its most recent tokens
    let long: Vec<usize> = (0..40).map(|i| i % model.config.vocab_size).collect();
    let mut gen = Generator::new(&model, &long, Sampler::greedy(), rng(1));
    gen.next();
    assert!(gen.context_len() <= n_pos);
}

#[test]
fn test_same_seed_same_text() {
    let (dir, _, _) = saved_checkpoint(13);
    let (model, _) = checkpoint::load(dir.path()).unwrap();
    let run = |seed| -> Vec<usize> {
        Generator::new(&model, &[2], Sampler::default(), rng(seed))
            .take(30)
            .collect()
    };
    assert_eq!(run(5), run(5));
    assert_ne!(run(5), run(6));
}

#[test]
fn test_sampler() {
    let logits = [1.0, 3.0, 2.0, 3.0, -1.0];
    assert_eq!(argmax(&logits), 1, "ties go to the first");
    let mut r = rng(0);
    assert_eq!(Sampler::greedy().sample(&logits, &mut r), 1);

    // top-k 2 only ever picks one of the two 3.0s
    let top2 = Sampler {
        temperature: 1.0,
        top_k: Some(2),
        top_p: None,
    };
    let mut counts = [0; 5];
    for _ in 0..2000 {
        counts[top2.sample(&logits, &mut r)] += 1;
    }
    assert_eq!(counts[0] + counts[2] + counts[4], 0, "{counts:?}");
    assert!(counts[1] > 800 && counts[3] > 800, "{counts:?}");

    // a tiny top-p keeps only the most likely token
    let nucleus = Sampler {
        temperature: 1.0,
        top_k: None,
        top_p: Some(0.01),
    };
    let probs = [0.0, 5.0, 1.0];
    assert!((0..100).all(|_| nucleus.sample(&probs, &mut r) == 1));

    // no limits: every token shows up, roughly in proportion to its probability
    let free = Sampler {
        temperature: 1.0,
        top_k: None,
        top_p: None,
    };
    let mut counts = [0; 3];
    for _ in 0..3000 {
        counts[free.sample(&[0.0, 0.0, 2.0f32.ln()], &mut r)] += 1;
    }
    // expected 750, 750, 1500
    assert!(counts.iter().all(|&c| c > 600), "{counts:?}");
    assert!(counts[2] > 1300 && counts[2] < 1700, "{counts:?}");
}
