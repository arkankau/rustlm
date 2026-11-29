use std::collections::BTreeMap;

use rand::{rngs::StdRng, Rng, SeedableRng};
use tensor::Tensor;
use train::{model::sample_logits, Gpt, GptConfig};

fn tiny_config() -> GptConfig {
    GptConfig {
        vocab_size: 11,
        n_positions: 8,
        n_embd: 16,
        n_layer: 2,
        n_head: 4,
        layer_norm_epsilon: 1e-5,
    }
}

#[test]
fn test_param_names_match_gpt2() {
    let model = Gpt::new(tiny_config(), &mut StdRng::seed_from_u64(0));
    let names: Vec<String> = model.named_params().into_iter().map(|(n, _)| n).collect();
    assert_eq!(names.len(), 2 + 2 * 12 + 2);
    for expected in [
        "wte.weight",
        "wpe.weight",
        "h.0.ln_1.weight",
        "h.0.attn.c_attn.weight",
        "h.0.attn.c_attn.bias",
        "h.0.attn.c_proj.weight",
        "h.1.mlp.c_fc.weight",
        "h.1.mlp.c_proj.bias",
        "h.1.ln_2.bias",
        "ln_f.weight",
    ] {
        assert!(names.iter().any(|n| n == expected), "missing {expected}");
    }

    // weights are [in, out] like gpt-2's Conv1D
    let shapes: BTreeMap<_, _> = model
        .named_params()
        .into_iter()
        .map(|(n, p)| (n, p.shape()))
        .collect();
    assert_eq!(shapes["h.0.attn.c_attn.weight"], vec![16, 48]);
    assert_eq!(shapes["h.0.mlp.c_proj.weight"], vec![64, 16]);
}

#[test]
fn test_initial_loss() {
    let cfg = tiny_config();
    let model = Gpt::new(cfg.clone(), &mut StdRng::seed_from_u64(1));
    let mut rng = StdRng::seed_from_u64(2);
    let ids: Vec<usize> = (0..2 * 8)
        .map(|_| rng.gen_range(0..cfg.vocab_size))
        .collect();
    let targets: Vec<usize> = (0..2 * 8)
        .map(|_| rng.gen_range(0..cfg.vocab_size))
        .collect();

    // an untrained model should be close to uniform
    let loss = model.loss(&ids, &targets, 2, 8).item();
    let uniform = (cfg.vocab_size as f32).ln();
    assert!(
        (loss - uniform).abs() < 0.1,
        "loss {loss} vs ln(V) {uniform}"
    );
}

#[test]
fn test_causal() {
    let model = Gpt::new(tiny_config(), &mut StdRng::seed_from_u64(3));
    let a = model.forward(&[1, 2, 3, 4, 5], 1, 5).value().clone();
    let b = model.forward(&[1, 2, 3, 9, 9], 1, 5).value().clone();
    let v = 11;

    // later tokens can't change earlier logits
    assert_eq!(&a.data()[..3 * v], &b.data()[..3 * v]);
    assert_ne!(&a.data()[3 * v..], &b.data()[3 * v..]);
}

#[test]
fn test_next_logits() {
    let model = Gpt::new(tiny_config(), &mut StdRng::seed_from_u64(5));
    let ids = [1, 2, 3, 4, 5];
    let all = model.forward(&ids, 1, 5).value().clone();
    let next = model.next_logits(&ids);
    // same as the last row of the full forward
    let last = Tensor::new(all.data()[4 * 11..].to_vec(), &[11]);
    assert!(next.allclose(&last, 1e-5, 1e-6));
}

#[test]
fn test_sampling() {
    let mut rng = StdRng::seed_from_u64(4);
    let logits = [0.0, 5.0, 4.9, -3.0];
    assert_eq!(sample_logits(&logits, 0.0, None, &mut rng), 1);
    for _ in 0..200 {
        let t = sample_logits(&logits, 1.0, Some(2), &mut rng);
        assert!(t == 1 || t == 2);
    }
}
