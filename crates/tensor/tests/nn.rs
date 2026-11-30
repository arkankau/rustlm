use rand::{rngs::StdRng, SeedableRng};
use tensor::{nn::*, Tensor};

// central differences of sum(f(x) * upstream), done in f64
fn check_grad(x: &Tensor, upstream: &Tensor, analytic: &Tensor, f: impl Fn(&Tensor) -> Tensor) {
    let loss = |t: &Tensor| -> f64 {
        f(t).data()
            .iter()
            .zip(upstream.data())
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum()
    };
    let eps = 1e-2;
    for i in 0..x.numel() {
        let mut xp = x.clone();
        xp.data_mut()[i] += eps;
        let mut xm = x.clone();
        xm.data_mut()[i] -= eps;
        let numeric = ((loss(&xp) - loss(&xm)) / (2.0 * eps as f64)) as f32;
        let got = analytic.data()[i];
        assert!(
            (numeric - got).abs() <= 2e-3 + 1e-2 * numeric.abs(),
            "grad at {i}: analytic {got} vs numeric {numeric}"
        );
    }
}

fn naive_attention(qkv: &Tensor, n_head: usize) -> Tensor {
    let (b, t, c3) = (qkv.shape()[0], qkv.shape()[1], qkv.shape()[2]);
    let c = c3 / 3;
    let hs = c / n_head;
    let mut out = Tensor::zeros(&[b, t, c]);
    for bi in 0..b {
        for h in 0..n_head {
            for i in 0..t {
                let mut p: Vec<f32> = (0..=i)
                    .map(|j| {
                        let qk: f32 = (0..hs)
                            .map(|d| {
                                qkv.at(&[bi, i, h * hs + d]) * qkv.at(&[bi, j, c + h * hs + d])
                            })
                            .sum();
                        qk / (hs as f32).sqrt()
                    })
                    .collect();
                softmax_inplace(&mut p);
                for d in 0..hs {
                    let val: f32 = (0..=i)
                        .map(|j| p[j] * qkv.at(&[bi, j, 2 * c + h * hs + d]))
                        .sum();
                    let idx = out.flat_index(&[bi, i, h * hs + d]);
                    out.data_mut()[idx] = val;
                }
            }
        }
    }
    out
}

#[test]
fn test_layer_norm_forward() {
    let mut rng = StdRng::seed_from_u64(0);
    let x = Tensor::randn(&[5, 16], 3.0, &mut rng);
    let (y, _) = layer_norm(&x, &Tensor::ones(&[16]), &Tensor::zeros(&[16]), 1e-5);
    for row in y.data().chunks(16) {
        let mean: f32 = row.iter().sum::<f32>() / 16.0;
        let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 16.0;
        assert!(mean.abs() < 1e-5 && (var - 1.0).abs() < 1e-3);
    }
}

#[test]
fn test_layer_norm_grads() {
    let mut rng = StdRng::seed_from_u64(1);
    let x = Tensor::randn(&[3, 8], 1.0, &mut rng);
    let w = Tensor::randn(&[8], 1.0, &mut rng);
    let b = Tensor::randn(&[8], 1.0, &mut rng);
    let g = Tensor::randn(&[3, 8], 1.0, &mut rng);
    let (_, cache) = layer_norm(&x, &w, &b, 1e-5);
    let (dx, dw, db) = layer_norm_backward(&g, &x, &w, &cache);
    check_grad(&x, &g, &dx, |x| layer_norm(x, &w, &b, 1e-5).0);
    check_grad(&w, &g, &dw, |w| layer_norm(&x, w, &b, 1e-5).0);
    check_grad(&b, &g, &db, |b| layer_norm(&x, &w, b, 1e-5).0);
}

#[test]
fn test_gelu() {
    let x = Tensor::new(vec![-3.0, -1.0, 0.0, 0.5, 2.0], &[5]);
    let y = gelu(&x);
    // from torch.nn.functional.gelu(x, approximate="tanh")
    let expected = [-0.0036374, -0.158_808, 0.0, 0.345_714, 1.9545977];
    for (a, b) in y.data().iter().zip(expected) {
        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
    }
    let g = Tensor::new(vec![1.0, -2.0, 0.5, 1.5, 1.0], &[5]);
    check_grad(&x, &g, &gelu_backward(&g, &x), gelu);
}

#[test]
fn test_softmax() {
    let x = Tensor::new(vec![1.0, 2.0, 3.0, 1000.0, 1000.0, 1000.0], &[2, 3]);
    let p = softmax(&x);
    assert!((p.data()[..3].iter().sum::<f32>() - 1.0).abs() < 1e-6);
    // big logits shouldn't overflow
    assert!((p.data()[3] - 1.0 / 3.0).abs() < 1e-6);
}

#[test]
fn test_attention_forward() {
    let mut rng = StdRng::seed_from_u64(2);
    let qkv = Tensor::randn(&[2, 5, 3 * 8], 1.0, &mut rng);
    let (out, att) = causal_attention(&qkv, 2);
    assert!(out.allclose(&naive_attention(&qkv, 2), 1e-5, 1e-5));
    assert_eq!(att.at(&[1, 1, 2, 3]), 0.0);
    let row: f32 = (0..5).map(|j| att.at(&[0, 1, 4, j])).sum();
    assert!((row - 1.0).abs() < 1e-6);

    // changing the last token shouldn't change earlier outputs
    let mut qkv2 = qkv.clone();
    let idx = qkv2.flat_index(&[0, 4, 3]);
    qkv2.data_mut()[idx] += 1.0;
    let (out2, _) = causal_attention(&qkv2, 2);
    for i in 0..4 {
        for d in 0..8 {
            assert_eq!(out.at(&[0, i, d]), out2.at(&[0, i, d]));
        }
    }
}

// splits one batch row of qkv [T, 3C] into q, k, v each [T, C]
fn split_qkv(qkv: &[f32], t: usize, c: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let part = |which: usize| -> Vec<f32> {
        (0..t)
            .flat_map(|i| qkv[i * 3 * c + which * c..][..c].iter().copied())
            .collect()
    };
    (part(0), part(1), part(2))
}

#[test]
fn test_attention_cached_matches_causal() {
    let mut rng = StdRng::seed_from_u64(4);
    let (t, c, nh) = (7, 12, 3);
    let qkv = Tensor::randn(&[1, t, 3 * c], 1.0, &mut rng);
    let (expected, _) = causal_attention(&qkv, nh);
    let (q, k, v) = split_qkv(qkv.data(), t, c);

    // all queries at once (prefill)
    let all = attention_cached(&Tensor::new(q.clone(), &[t, c]), &k, &v, nh, 0);
    assert!(all.allclose(&expected.clone().reshape(&[t, c]), 1e-5, 1e-6));

    // one query at a time, seeing only the keys cached so far (decode)
    for i in 0..t {
        let qi = Tensor::new(q[i * c..(i + 1) * c].to_vec(), &[1, c]);
        let row = attention_cached(&qi, &k[..(i + 1) * c], &v[..(i + 1) * c], nh, i);
        let want = &expected.data()[i * c..(i + 1) * c];
        for (a, b) in row.data().iter().zip(want) {
            assert!((a - b).abs() < 1e-5, "position {i}: {a} vs {b}");
        }
    }

    // a prompt prefilled in two chunks: positions 4..7 at offset 4
    let tail = Tensor::new(q[4 * c..].to_vec(), &[3, c]);
    let rows = attention_cached(&tail, &k, &v, nh, 4);
    assert!(rows.allclose(
        &Tensor::new(expected.data()[4 * c..].to_vec(), &[3, c]),
        1e-5,
        1e-6
    ));
}

#[test]
#[should_panic(expected = "cached keys")]
fn test_attention_cached_too_few_keys() {
    let q = Tensor::zeros(&[2, 4]);
    let _ = attention_cached(&q, &[0.0; 8], &[0.0; 8], 2, 1);
}

#[test]
fn test_attention_grads() {
    let mut rng = StdRng::seed_from_u64(3);
    let qkv = Tensor::randn(&[2, 4, 3 * 6], 1.0, &mut rng);
    let g = Tensor::randn(&[2, 4, 6], 1.0, &mut rng);
    let (_, att) = causal_attention(&qkv, 3);
    let dqkv = causal_attention_backward(&g, &qkv, &att, 3);
    check_grad(&qkv, &g, &dqkv, |x| causal_attention(x, 3).0);
}

#[test]
fn test_cross_entropy() {
    // uniform logits give ln(vocab)
    let (loss, _) = cross_entropy(&Tensor::zeros(&[3, 4]), &[0, 1, 3]);
    assert!((loss - 4f32.ln()).abs() < 1e-6);

    let mut rng = StdRng::seed_from_u64(4);
    let logits = Tensor::randn(&[3, 5], 2.0, &mut rng);
    let targets = [4, 0, 2];
    let (_, probs) = cross_entropy(&logits, &targets);
    let dlogits = cross_entropy_backward(&probs, &targets, 1.0);
    let one = Tensor::scalar(1.0);
    check_grad(&logits, &one, &dlogits, |l| {
        Tensor::scalar(cross_entropy(l, &targets).0)
    });
}

#[test]
fn test_embedding() {
    let table = Tensor::new((0..6).map(|x| x as f32).collect(), &[3, 2]);
    let out = embedding(&table, &[2, 0, 2]);
    assert_eq!(out.data(), &[4., 5., 0., 1., 4., 5.]);
    let d = embedding_backward(&Tensor::ones(&[3, 2]), &[2, 0, 2], 3);
    assert_eq!(d.data(), &[1., 1., 0., 0., 2., 2.]);
}
